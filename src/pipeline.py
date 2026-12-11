"""
End-to-End Lab Report Ingestion Pipeline (`src/pipeline.py`)
============================================================
Connects SHA-256 duplicate hashing, 3-layer PDF parsing (`rules`, `universal`,
`local_qwen`), test/unit standardization, patient matching (Rule-Based or ML),
and SQLite persistence into two clean entry points:
- `ingest_pdf(pdf_path, matcher_mode="rules", ...)`
- `ingest_folder(folder_path, matcher_mode="rules", ...)`
"""

from pathlib import Path
from typing import Any

import db
import matcher
import parser
import standardizer


def _get_matcher_instance(
    matcher_mode: str = "rules",
    ml_matcher: matcher.MLMatcher | None = None,
) -> matcher.RuleBasedMatcher | matcher.MLMatcher:
    """Return the requested patient matcher (`'rules'` or `'ml'`)."""
    mode = matcher_mode.strip().lower()
    if mode == "rules":
        return matcher.RuleBasedMatcher()
    if mode == "ml":
        if ml_matcher is not None:
            return ml_matcher
        if matcher.DEFAULT_MODEL_PATH.exists():
            return matcher.MLMatcher.load(matcher.DEFAULT_MODEL_PATH)
        trained_ml, _, _ = matcher.train_default_ml_matcher()
        return trained_ml
    raise ValueError(f"Unknown matcher_mode {matcher_mode!r}. Expected 'rules' or 'ml'.")


def _generate_next_auto_patient_id(existing_patients: list[dict[str, Any]]) -> str:
    """Generate a clean placeholder ID (`AUTO-0001`, ...) when a new patient lacks an MRN/ID."""
    existing_ids = {p["patient_id"] for p in existing_patients}
    idx = 1
    while f"AUTO-{idx:04d}" in existing_ids:
        idx += 1
    return f"AUTO-{idx:04d}"


def ingest_pdf(
    pdf_path: Path | str,
    matcher_mode: str = "rules",
    db_path: Path | str = db.DEFAULT_DB_PATH,
    ml_matcher: matcher.MLMatcher | None = None,
) -> dict[str, Any]:
    """
    Ingest a single PDF lab report into SQLite:
    1. Check SHA-256 hash against `reports` (and pending `review_queue`) to skip exact duplicates.
    2. Parse raw PDF headers/rows via 3-layer smart parser and standardize test rows.
    3. Match against existing patients (`'auto_match'`, `'new_patient'`, or `'review'`).
    """
    path = Path(pdf_path)
    db.init_db(db_path)

    try:
        # Step 1: Duplicate check via SHA-256 file hash
        file_hash = parser.get_file_hash(path)
        if db.file_hash_exists(file_hash, include_review_queue=True, db_path=db_path):
            return {
                "file_name": path.name,
                "status": "skipped_duplicate",
                "decision": "duplicate",
                "parser_layer": None,
                "patient_id": None,
                "score": None,
                "ingested": 0,
                "skipped_duplicates": 1,
                "sent_to_review": 0,
                "errors": 0,
            }

        # Step 2: Parse PDF (3-layer parser) and standardize test rows
        parsed = parser.parse_pdf(path)
        standardized = standardizer.standardize_report(parsed)
        parser_layer = standardized.get("parser_layer", "rules")

        # Step 3: Run chosen patient matcher against existing SQLite patients
        existing_patients = db.get_all_patients(db_path)
        active_matcher = _get_matcher_instance(matcher_mode, ml_matcher=ml_matcher)
        match_res = active_matcher.match(standardized, existing_patients)

        decision = match_res["decision"]
        score = match_res["score"]

        # Route incomplete parses (missing patient name or 0 test rows) to human review
        if standardized.get("low_confidence") and decision != "review":
            decision = "review"

        if decision == "auto_match":
            target_pid = match_res["matched_patient_id"]
            db.insert_report(
                patient_id=target_pid,
                report_date=standardized["report_date"],
                lab_name=standardized["lab_name"],
                file_name=standardized["file_name"],
                file_hash=file_hash,
                layout_type=standardized["layout_type"],
                results=standardized["results"],
                db_path=db_path,
            )
            return {
                "file_name": path.name,
                "status": "ingested",
                "decision": "auto_match",
                "parser_layer": parser_layer,
                "patient_id": target_pid,
                "score": score,
                "ingested": 1,
                "skipped_duplicates": 0,
                "sent_to_review": 0,
                "errors": 0,
            }

        if decision == "new_patient":
            existing_ids = {p["patient_id"] for p in existing_patients}
            extracted_pid = standardized.get("patient_id")
            if extracted_pid and extracted_pid not in existing_ids:
                new_pid = extracted_pid
            else:
                new_pid = _generate_next_auto_patient_id(existing_patients)

            db.insert_patient(
                patient_id=new_pid,
                full_name=standardized.get("full_name") or "Unknown Patient",
                dob=standardized.get("dob"),
                sex=standardized.get("sex"),
                db_path=db_path,
            )
            db.insert_report(
                patient_id=new_pid,
                report_date=standardized["report_date"],
                lab_name=standardized["lab_name"],
                file_name=standardized["file_name"],
                file_hash=file_hash,
                layout_type=standardized["layout_type"],
                results=standardized["results"],
                db_path=db_path,
            )
            return {
                "file_name": path.name,
                "status": "ingested",
                "decision": "new_patient",
                "parser_layer": parser_layer,
                "patient_id": new_pid,
                "score": score,
                "ingested": 1,
                "skipped_duplicates": 0,
                "sent_to_review": 0,
                "errors": 0,
            }

        # Otherwise: decision == "review" -> store in review_queue without auto-merging
        candidate_pid = match_res.get("matched_patient_id") or match_res.get("best_candidate_id")
        db.enqueue_review_item(
            file_name=standardized["file_name"],
            file_hash=file_hash,
            candidate_patient_id=candidate_pid,
            match_score=score,
            extracted_data=standardized,
            status="pending",
            db_path=db_path,
        )
        return {
            "file_name": path.name,
            "status": "sent_to_review",
            "decision": "review",
            "parser_layer": parser_layer,
            "patient_id": candidate_pid,
            "score": score,
            "ingested": 0,
            "skipped_duplicates": 0,
            "sent_to_review": 1,
            "errors": 0,
        }

    except Exception as exc:
        return {
            "file_name": path.name,
            "status": "error",
            "decision": "error",
            "parser_layer": None,
            "patient_id": None,
            "score": None,
            "error_message": str(exc),
            "ingested": 0,
            "skipped_duplicates": 0,
            "sent_to_review": 0,
            "errors": 1,
        }


def ingest_folder(
    folder_path: Path | str,
    matcher_mode: str = "rules",
    db_path: Path | str = db.DEFAULT_DB_PATH,
    ml_matcher: matcher.MLMatcher | None = None,
) -> dict[str, Any]:
    """
    Ingest all PDFs in `folder_path` sequentially and return an aggregate summary dict,
    including counts per parser layer (`rules`, `universal`, `local_qwen`).
    """
    folder = Path(folder_path)
    db.init_db(db_path)

    pdf_files = sorted(folder.glob("*.pdf"))
    shared_ml = None
    if matcher_mode.strip().lower() == "ml":
        shared_ml = _get_matcher_instance("ml", ml_matcher=ml_matcher)

    summary: dict[str, Any] = {
        "matcher_mode": matcher_mode,
        "total_files": len(pdf_files),
        "ingested": 0,
        "auto_matched": 0,
        "new_patients_created": 0,
        "skipped_duplicates": 0,
        "sent_to_review": 0,
        "errors": 0,
        "parser_layers": {"rules": 0, "universal": 0, "local_qwen": 0},
        "details": [],
    }

    for pdf_file in pdf_files:
        res = ingest_pdf(
            pdf_file,
            matcher_mode=matcher_mode,
            db_path=db_path,
            ml_matcher=shared_ml,
        )
        summary["ingested"] += res["ingested"]
        summary["skipped_duplicates"] += res["skipped_duplicates"]
        summary["sent_to_review"] += res["sent_to_review"]
        summary["errors"] += res["errors"]

        layer = res.get("parser_layer")
        if layer in summary["parser_layers"]:
            summary["parser_layers"][layer] += 1

        if res["decision"] == "auto_match":
            summary["auto_matched"] += 1
        elif res["decision"] == "new_patient":
            summary["new_patients_created"] += 1

        summary["details"].append(res)

    return summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    pdf_dir = project_root / "data" / "synthetic_pdfs"
    db_file = project_root / "data" / "lab_tracker.db"

    if db_file.exists():
        with db.get_connection(db_file) as conn:
            conn.executescript(
                "DELETE FROM results; DELETE FROM reports; DELETE FROM review_queue; DELETE FROM patients;"
            )

    result = ingest_folder(pdf_dir, matcher_mode="rules", db_path=db_file)
    print("=== Ingestion Pipeline Summary (matcher_mode='rules') ===")
    print(f"Total PDF files processed : {result['total_files']}")
    print(
        f"Ingested into DB          : {result['ingested']} "
        f"(new patients: {result['new_patients_created']}, auto-matched: {result['auto_matched']})"
    )
    print(f"Skipped exact duplicates  : {result['skipped_duplicates']}")
    print(f"Sent to review queue      : {result['sent_to_review']}")
    print(f"Parser layers used        : {result['parser_layers']}")
    print(f"Errors                    : {result['errors']}")
