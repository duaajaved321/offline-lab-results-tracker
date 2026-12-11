"""
Patient Entity Resolution / Matching (`src/matcher.py`)
=======================================================
Compares an incoming parsed lab report's patient header (`patient_id`, `full_name`,
`dob`, `sex`) against existing patients in SQLite using 5 simple pairwise features:
- `exact_id_match`: 1 if both external IDs exist and match, 0 otherwise
- `id_conflict`: 1 if both external IDs exist and differ, 0 otherwise
- `dob_match`: 1 if normalized DOB strings match, 0 otherwise
- `name_similarity`: pure-Python token-sort ratio (`difflib.SequenceMatcher`) in [0.0, 1.0]
- `sex_match`: 1 if sex strings match, 0 otherwise

Provides two interchangeable matchers with the same 3-way decision output
(`"auto_match"`, `"review"`, `"new_patient"`):
1. `RuleBasedMatcher` — transparent clinical safety rules
2. `MLMatcher` — `LogisticRegression` trained on patient-split labeled pairs
   (zero patient overlap between train and test splits) with dual probability
   thresholds (`high_thresh`, `low_thresh`) to keep wrong merges near zero.
"""

from difflib import SequenceMatcher
import json
from pathlib import Path
import pickle
import random
import re
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "ml_matcher.pkl"

FEATURE_NAMES = [
    "exact_id_match",
    "id_conflict",
    "dob_match",
    "name_similarity",
    "sex_match",
]


# ---------------------------------------------------------------------------
# Pairwise Feature Extraction
# ---------------------------------------------------------------------------


def normalize_external_id(pid: str | None) -> str | None:
    """
    Normalize a hospital/MRN patient ID.
    Local placeholder IDs (`AUTO-*`) created when a report had no ID are treated
    as having no external hospital ID so they do not trigger false ID conflicts.
    """
    if not pid:
        return None
    cleaned = pid.strip().upper()
    if not cleaned or cleaned.startswith("AUTO-"):
        return None
    return cleaned


def token_sort_ratio(name_a: str, name_b: str) -> float:
    """
    Pure-Python token-sort similarity in [0.0, 1.0] using built-in `difflib.SequenceMatcher`.
    Strips punctuation, lowercases, sorts words alphabetically, and computes SequenceMatcher ratio.
    """
    tokens_a = sorted(re.findall(r"[a-z0-9]+", name_a.lower()))
    tokens_b = sorted(re.findall(r"[a-z0-9]+", name_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    s1 = " ".join(tokens_a)
    s2 = " ".join(tokens_b)
    return SequenceMatcher(None, s1, s2).ratio()


def compute_pair_features(
    incoming: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    """Compute the 5 interpretable pairwise features between an incoming header and a patient."""
    inc_id = normalize_external_id(incoming.get("patient_id"))
    cand_id = normalize_external_id(candidate.get("patient_id"))

    exact_id_match = 1.0 if (inc_id and cand_id and inc_id == cand_id) else 0.0
    id_conflict = 1.0 if (inc_id and cand_id and inc_id != cand_id) else 0.0

    inc_dob = (incoming.get("dob") or "").strip()
    cand_dob = (candidate.get("dob") or "").strip()
    dob_match = 1.0 if (inc_dob and cand_dob and inc_dob == cand_dob) else 0.0

    inc_name = (incoming.get("full_name") or "").strip()
    cand_name = (candidate.get("full_name") or "").strip()
    name_sim = token_sort_ratio(inc_name, cand_name) if (inc_name and cand_name) else 0.0

    inc_sex = (incoming.get("sex") or "").strip().lower()
    cand_sex = (candidate.get("sex") or "").strip().lower()
    sex_match = 1.0 if (inc_sex and cand_sex and inc_sex == cand_sex) else 0.0

    return {
        "exact_id_match": exact_id_match,
        "id_conflict": id_conflict,
        "dob_match": dob_match,
        "name_similarity": round(float(name_sim), 4),
        "sex_match": sex_match,
    }


def features_to_vector(feat: dict[str, float]) -> list[float]:
    """Convert a feature dict into a fixed-order numeric vector for scikit-learn."""
    return [float(feat[name]) for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Matcher 1: Rule-Based Matcher
# ---------------------------------------------------------------------------


def _score_candidate_rules(feat: dict[str, float]) -> tuple[str, float]:
    """
    Apply transparent clinical matching rules to a single (incoming, candidate) pair.
    Returns `(decision, score)`.
    """
    exact_id = feat["exact_id_match"] == 1.0
    conflict_id = feat["id_conflict"] == 1.0
    dob_ok = feat["dob_match"] == 1.0
    sex_ok = feat["sex_match"] == 1.0
    name_sim = feat["name_similarity"]

    # Hard safety guardrail: two different external hospital IDs
    if conflict_id:
        # If demographics are nearly identical despite different IDs, flag for human review
        if dob_ok and sex_ok and name_sim >= 0.90:
            return "review", round(0.55 * name_sim, 4)
        return "new_patient", 0.0

    # Strong match 1: Exact ID match backed by either DOB or reasonable name similarity
    if exact_id:
        if dob_ok or name_sim >= 0.75:
            score = 0.70 + 0.15 * feat["dob_match"] + 0.15 * name_sim
            return "auto_match", round(score, 4)
        # Exact ID matched, but both DOB and name look inconsistent -> human review
        return "review", round(0.50 + 0.30 * name_sim, 4)

    # Missing ID on one or both sides: rely on Name + DOB + Sex
    if dob_ok and sex_ok and name_sim >= 0.85:
        score = 0.45 + 0.55 * name_sim
        return "auto_match", round(score, 4)

    # Borderline / partial match (e.g. missing ID + dropped middle name or DOB typo)
    if (dob_ok and name_sim >= 0.60) or (name_sim >= 0.85 and sex_ok):
        score = 0.35 * feat["dob_match"] + 0.55 * name_sim + 0.10 * feat["sex_match"]
        return "review", round(score, 4)

    # Low similarity across the board
    score = 0.25 * feat["dob_match"] + 0.65 * name_sim + 0.10 * feat["sex_match"]
    return "new_patient", round(score, 4)


class RuleBasedMatcher:
    """Deterministic, transparent rule-based patient matcher."""

    def match(
        self,
        incoming_report: dict[str, Any],
        existing_patients: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compare `incoming_report` against all `existing_patients` and pick the best match."""
        if not existing_patients:
            return {
                "decision": "new_patient",
                "matched_patient_id": None,
                "score": 0.0,
                "features": None,
            }

        priority = {"auto_match": 2, "review": 1, "new_patient": 0}
        best_result: dict[str, Any] | None = None
        best_rank = (-1, -1.0)

        for patient in existing_patients:
            feat = compute_pair_features(incoming_report, patient)
            decision, score = _score_candidate_rules(feat)
            rank = (priority[decision], score)
            if rank > best_rank:
                best_rank = rank
                best_result = {
                    "decision": decision,
                    "matched_patient_id": patient["patient_id"] if decision != "new_patient" else None,
                    "best_candidate_id": patient["patient_id"],
                    "score": score,
                    "features": feat,
                }

        assert best_result is not None
        return best_result


# ---------------------------------------------------------------------------
# Matcher 2: ML Matcher (LogisticRegression with Patient-Level Split)
# ---------------------------------------------------------------------------


def split_patients_train_test(
    patient_ids: list[str],
    train_ratio: float = 0.60,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """
    Split unique `patient_ids` into disjoint train and test patient sets.
    Guarantees zero patient leakage between training and evaluation.
    """
    ordered = sorted(set(patient_ids))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_train = int(round(len(ordered) * train_ratio))
    train_ids = set(ordered[:n_train])
    test_ids = set(ordered[n_train:])
    return train_ids, test_ids


def build_pairwise_dataset(
    reports: list[dict[str, Any]],
    true_patient_map: dict[str, str],
    canonical_patients: dict[str, dict[str, Any]],
    allowed_patient_ids: set[str],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Build labeled `(incoming_report, candidate_patient)` feature pairs strictly
    from `allowed_patient_ids` (either train-only or test-only patients).

    Includes:
    - Positive pairs (`y = 1`): report compared to its true patient profile
      AND compared to earlier reports of the same patient (capturing missing-ID / typo cases).
    - Negative pairs (`y = 0`): report compared to all other patients in `allowed_patient_ids`.
    """
    rng = random.Random(seed)
    filtered_reports = [
        r for r in reports if true_patient_map.get(r["file_name"]) in allowed_patient_ids
    ]
    allowed_list = sorted(allowed_patient_ids)

    # Group reports by true patient so we can also form report-to-report pairs for same patient
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for rep in filtered_reports:
        pid = true_patient_map[rep["file_name"]]
        by_patient.setdefault(pid, []).append(rep)

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    meta_rows: list[dict[str, Any]] = []

    for rep in filtered_reports:
        true_pid = true_patient_map[rep["file_name"]]

        # 1. Positive pair against canonical patient profile
        true_profile = canonical_patients[true_pid]
        pos_feat = compute_pair_features(rep, true_profile)
        X_rows.append(features_to_vector(pos_feat))
        y_rows.append(1)
        meta_rows.append(
            {
                "file_name": rep["file_name"],
                "true_patient_id": true_pid,
                "candidate_patient_id": true_pid,
                "incoming_name": rep.get("full_name"),
                "candidate_name": true_profile.get("full_name"),
                "incoming_id": rep.get("patient_id"),
                "candidate_id": true_profile.get("patient_id"),
                "features": pos_feat,
                "label": 1,
            }
        )

        # 2. Additional positive pair against another report of the same patient (if noisy/varied)
        siblings = [s for s in by_patient[true_pid] if s["file_name"] != rep["file_name"]]
        if siblings:
            sib = rng.choice(siblings)
            sib_as_patient = {
                "patient_id": sib.get("patient_id"),
                "full_name": sib.get("full_name"),
                "dob": sib.get("dob"),
                "sex": sib.get("sex"),
            }
            sib_feat = compute_pair_features(rep, sib_as_patient)
            X_rows.append(features_to_vector(sib_feat))
            y_rows.append(1)
            meta_rows.append(
                {
                    "file_name": rep["file_name"],
                    "true_patient_id": true_pid,
                    "candidate_patient_id": true_pid,
                    "incoming_name": rep.get("full_name"),
                    "candidate_name": sib_as_patient.get("full_name"),
                    "incoming_id": rep.get("patient_id"),
                    "candidate_id": sib_as_patient.get("patient_id"),
                    "features": sib_feat,
                    "label": 1,
                }
            )

        # 3. Negative pairs against other patients strictly within `allowed_patient_ids`
        for other_pid in allowed_list:
            if other_pid == true_pid:
                continue
            other_profile = canonical_patients[other_pid]
            neg_feat = compute_pair_features(rep, other_profile)
            X_rows.append(features_to_vector(neg_feat))
            y_rows.append(0)
            meta_rows.append(
                {
                    "file_name": rep["file_name"],
                    "true_patient_id": true_pid,
                    "candidate_patient_id": other_pid,
                    "incoming_name": rep.get("full_name"),
                    "candidate_name": other_profile.get("full_name"),
                    "incoming_id": rep.get("patient_id"),
                    "candidate_id": other_profile.get("patient_id"),
                    "features": neg_feat,
                    "label": 0,
                }
            )

    return np.array(X_rows, dtype=float), np.array(y_rows, dtype=int), meta_rows


class MLMatcher:
    """
    LogisticRegression-based patient matcher using two probability thresholds:
    - `prob >= high_thresh` -> `'auto_match'`
    - `low_thresh <= prob < high_thresh` -> `'review'`
    - `prob < low_thresh` -> `'new_patient'`
    """

    def __init__(
        self,
        high_thresh: float = 0.85,
        low_thresh: float = 0.35,
        random_state: int = 42,
    ) -> None:
        from sklearn.linear_model import LogisticRegression

        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.random_state = random_state
        self.model = LogisticRegression(
            class_weight="balanced",
            random_state=random_state,
            max_iter=500,
        )
        self.is_trained = False
        self.train_patient_ids: set[str] = set()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_patient_ids: set[str] | None = None,
    ) -> "MLMatcher":
        """Fit the LogisticRegression classifier on labeled pairwise features."""
        self.model.fit(X_train, y_train)
        self.is_trained = True
        if train_patient_ids is not None:
            self.train_patient_ids = set(train_patient_ids)
        return self

    def predict_pair_proba(self, feat: dict[str, float]) -> float:
        """Predict match probability P(same_patient=1) for a single pairwise feature dict."""
        if not self.is_trained:
            raise RuntimeError("MLMatcher must be trained or loaded before calling predict.")
        vec = np.array([features_to_vector(feat)], dtype=float)
        return float(self.model.predict_proba(vec)[0, 1])

    def classify_probability(self, prob: float) -> str:
        """Apply dual thresholds (`high_thresh`, `low_thresh`) to a match probability."""
        if prob >= self.high_thresh:
            return "auto_match"
        if prob >= self.low_thresh:
            return "review"
        return "new_patient"

    def match(
        self,
        incoming_report: dict[str, Any],
        existing_patients: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Score `incoming_report` against all `existing_patients` and apply dual thresholds."""
        if not existing_patients:
            return {
                "decision": "new_patient",
                "matched_patient_id": None,
                "score": 0.0,
                "features": None,
            }

        best_prob = -1.0
        best_patient_id: str | None = None
        best_feat: dict[str, float] | None = None

        for patient in existing_patients:
            feat = compute_pair_features(incoming_report, patient)
            prob = self.predict_pair_proba(feat)
            if prob > best_prob:
                best_prob = prob
                best_patient_id = patient["patient_id"]
                best_feat = feat

        decision = self.classify_probability(best_prob)
        return {
            "decision": decision,
            "matched_patient_id": best_patient_id if decision != "new_patient" else None,
            "best_candidate_id": best_patient_id,
            "score": round(best_prob, 4),
            "features": best_feat,
        }

    def get_coefficients(self) -> dict[str, float]:
        """Return learned feature weights and intercept for model interpretability."""
        if not self.is_trained:
            return {}
        coefs = {
            name: round(float(w), 4)
            for name, w in zip(FEATURE_NAMES, self.model.coef_[0])
        }
        coefs["intercept"] = round(float(self.model.intercept_[0]), 4)
        return coefs

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> None:
        """Persist the trained MLMatcher to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path | str = DEFAULT_MODEL_PATH) -> "MLMatcher":
        """Load a previously saved MLMatcher from disk."""
        with open(Path(path), "rb") as f:
            obj = pickle.load(f)
        return obj


def train_default_ml_matcher(
    parsed_reports: list[dict[str, Any]] | None = None,
    ground_truth_path: Path | str = PROJECT_ROOT / "data" / "ground_truth.json",
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
    train_ratio: float = 0.60,
    high_thresh: float = 0.85,
    low_thresh: float = 0.35,
    seed: int = 42,
) -> tuple[MLMatcher, set[str], set[str]]:
    """
    Train an `MLMatcher` strictly on the training patient split (`train_ratio` of patients)
    with zero leakage into `test_patient_ids`. Optionally saves the trained model.
    """
    import parser as pdf_parser  # local import to avoid circular dependency

    gt = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    canonical_patients = {p["patient_id"]: p for p in gt["patients"]}
    true_patient_map = {
        r["filename"]: r["patient_id"] for r in gt["reports"] if not r["is_duplicate"]
    }

    if parsed_reports is None:
        pdf_dir = PROJECT_ROOT / "data" / "synthetic_pdfs"
        all_parsed = pdf_parser.parse_folder(pdf_dir)
        parsed_reports = [r for r in all_parsed if r["file_name"] in true_patient_map]
    else:
        parsed_reports = [r for r in parsed_reports if r["file_name"] in true_patient_map]

    train_ids, test_ids = split_patients_train_test(
        list(canonical_patients.keys()),
        train_ratio=train_ratio,
        seed=seed,
    )

    X_train, y_train, _ = build_pairwise_dataset(
        reports=parsed_reports,
        true_patient_map=true_patient_map,
        canonical_patients=canonical_patients,
        allowed_patient_ids=train_ids,
        seed=seed,
    )

    ml_matcher = MLMatcher(high_thresh=high_thresh, low_thresh=low_thresh, random_state=seed)
    ml_matcher.fit(X_train, y_train, train_patient_ids=train_ids)

    if save_path is not None:
        ml_matcher.save(save_path)

    return ml_matcher, train_ids, test_ids
