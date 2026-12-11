"""
Step 2 Verification Script (`tests/test_step2.py`)
==================================================
1. Initializes `data/lab_tracker.db` and verifies all 4 SQLite tables & DB helpers.
2. Parses and standardizes ALL 102 PDFs in `data/synthetic_pdfs/`.
3. Compares extracted header fields, standardized test names, converted numeric values,
   canonical units, and duplicate SHA-256 hashes against `data/ground_truth.json`.
4. Prints per-layout extraction accuracy and lists any failed rows.
"""

from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys

# Allow importing from `src/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import db  # noqa: E402
import parser  # noqa: E402
import standardizer  # noqa: E402

PDF_DIR = PROJECT_ROOT / "data" / "synthetic_pdfs"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "ground_truth.json"
DB_PATH = PROJECT_ROOT / "data" / "lab_tracker.db"


def verify_database_init() -> None:
    """Initialize `data/lab_tracker.db`, test DB helpers, and leave a clean initialized DB."""
    if DB_PATH.exists():
        DB_PATH.unlink()

    db.init_db(DB_PATH)

    with db.get_connection(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
        tables = sorted(r[0] for r in rows)

    expected = ["patients", "reports", "results", "review_queue"]
    assert tables == expected, f"Expected tables {expected}, found {tables}"

    # Quick round-trip smoke test of insert, query, hash duplicate check, and review_queue
    db.insert_patient("PAT-TEST", "Test Patient", "1990-01-01", "Female", DB_PATH)
    assert db.get_patient("PAT-TEST", DB_PATH)["full_name"] == "Test Patient"
    assert not db.file_hash_exists("hash_abc123", db_path=DB_PATH)

    rep_id = db.insert_report(
        patient_id="PAT-TEST",
        report_date="2025-01-15",
        lab_name="Test Lab",
        file_name="sample.pdf",
        file_hash="hash_abc123",
        layout_type="Layout_A",
        results=[
            {
                "raw_test_name": "A1C",
                "standard_name": "HbA1c",
                "value": 5.4,
                "unit": "%",
                "ref_low": 4.0,
                "ref_high": 5.6,
                "flag": "Normal",
            }
        ],
        db_path=DB_PATH,
    )
    assert db.file_hash_exists("hash_abc123", db_path=DB_PATH)
    assert len(db.get_results_by_report(rep_id, DB_PATH)) == 1

    q_id = db.enqueue_review_item(
        "ambiguous.pdf", "hash_queue_1", "PAT-TEST", 0.78, {"note": "check"}, db_path=DB_PATH
    )
    assert len(db.get_review_queue("pending", DB_PATH)) == 1
    db.update_review_status(q_id, "approved", DB_PATH)
    assert len(db.get_review_queue("pending", DB_PATH)) == 0

    # Reset DB tables to a clean initialized state ready for Step 3 ingestion
    with db.get_connection(DB_PATH) as conn:
        conn.executescript(
            "DELETE FROM results; DELETE FROM reports; DELETE FROM review_queue; DELETE FROM patients;"
        )

    print(f"[DB Check] Initialized & verified CRUD + hash helpers on {DB_PATH}")
    print(f"[DB Check] Verified tables: {', '.join(tables)}\n")


def pct(correct: int, total: int) -> str:
    """Format accuracy as 'correct/total (XX.X%)'."""
    if total == 0:
        return "0/0 (N/A)"
    return f"{correct}/{total} ({100.0 * correct / total:.1f}%)"


def main() -> None:
    # 1. Initialize SQLite database
    verify_database_init()

    # 2. Load ground truth
    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    patients_by_id = {p["patient_id"]: p for p in gt["patients"]}
    reports_by_file = {r["filename"]: r for r in gt["reports"]}

    records_by_file: dict[str, dict[str, dict]] = defaultdict(dict)
    for rec in gt["records"]:
        records_by_file[rec["filename"]][rec["test_name"]] = rec

    # 3. Parse and standardize all PDFs in data/synthetic_pdfs/
    raw_parsed_list = parser.parse_folder(PDF_DIR)
    standardized_list = [standardizer.standardize_report(rep) for rep in raw_parsed_list]
    print(f"[Parser] Parsed and standardized {len(standardized_list)} PDFs from {PDF_DIR}\n")

    # Track per-layout accuracy metrics
    stats = defaultdict(lambda: defaultdict(int))
    failures: list[str] = []

    # Track SHA-256 hashes across original vs duplicate files
    original_hashes: set[str] = set()
    for std_rep in standardized_list:
        gt_rep = reports_by_file[std_rep["file_name"]]
        if not gt_rep["is_duplicate"]:
            original_hashes.add(std_rep["file_hash"])

    dup_detected = 0
    dup_total = 0

    for std_rep in standardized_list:
        fname = std_rep["file_name"]
        gt_rep = reports_by_file[fname]
        true_layout = gt_rep["layout_type"]
        true_patient = patients_by_id[gt_rep["patient_id"]]
        noise_types = set(gt_rep["noise_types"])

        if gt_rep["is_duplicate"]:
            dup_total += 1
            if std_rep["file_hash"] in original_hashes:
                dup_detected += 1
            else:
                failures.append(f"{fname}: duplicate SHA-256 hash did not match original")

        s = stats[true_layout]
        s["reports_total"] += 1

        # Layout detection check
        if std_rep["layout_type"] == true_layout:
            s["layout_ok"] += 1
        else:
            failures.append(
                f"{fname} [{true_layout}]: layout_type={std_rep['layout_type']} (expected {true_layout})"
            )

        # Header 1: Report Date (must pick Report Date, never Sample Collected Date)
        if std_rep["report_date"] == gt_rep["report_date"]:
            s["date_ok"] += 1
        else:
            failures.append(
                f"{fname} [{true_layout}]: report_date={std_rep['report_date']} "
                f"(expected {gt_rep['report_date']})"
            )

        # Header 2: DOB
        if std_rep["dob"] == true_patient["dob"]:
            s["dob_ok"] += 1
        else:
            failures.append(
                f"{fname} [{true_layout}]: dob={std_rep['dob']} (expected {true_patient['dob']})"
            )

        # Header 3: Sex
        if std_rep["sex"] == true_patient["sex"]:
            s["sex_ok"] += 1
        else:
            failures.append(
                f"{fname} [{true_layout}]: sex={std_rep['sex']} (expected {true_patient['sex']})"
            )

        # Header 4: Patient ID (None when missing_patient_id noise was injected, exact ID otherwise)
        expected_pid = None if "missing_patient_id" in noise_types else true_patient["patient_id"]
        if std_rep["patient_id"] == expected_pid:
            s["pid_ok"] += 1
        else:
            failures.append(
                f"{fname} [{true_layout}]: patient_id={std_rep['patient_id']!r} "
                f"(expected {expected_pid!r})"
            )

        # Header 5: Full Name (exact match on non-name-noisy PDFs; clean non-bleeding string on noisy PDFs)
        has_name_noise = any(nt.startswith("name_") for nt in noise_types)
        extracted_name = std_rep["full_name"] or ""
        bleed_tokens = ("lab no", "lab requisition", "lab accession", "referring")
        has_bleed = any(tok in extracted_name.lower() for tok in bleed_tokens)

        if not has_name_noise:
            if extracted_name == true_patient["full_name"]:
                s["name_ok"] += 1
            else:
                failures.append(
                    f"{fname} [{true_layout}]: full_name={extracted_name!r} "
                    f"(expected {true_patient['full_name']!r})"
                )
        else:
            if extracted_name and not has_bleed:
                s["name_ok"] += 1
            else:
                failures.append(
                    f"{fname} [{true_layout}]: noisy full_name malformed/bleeding: {extracted_name!r}"
                )

        # Test Results Comparison (12 tests per report)
        gt_tests = records_by_file[fname]
        extracted_rows = std_rep["results"]
        s["expected_rows"] += len(gt_tests)

        if len(extracted_rows) != len(gt_tests):
            failures.append(
                f"{fname} [{true_layout}]: extracted {len(extracted_rows)} rows (expected {len(gt_tests)})"
            )

        seen_std_names: set[str] = set()
        for row in extracted_rows:
            std_name = row["standard_name"]
            if std_name in gt_tests and std_name not in seen_std_names:
                seen_std_names.add(std_name)
                s["test_name_ok"] += 1
                gt_row = gt_tests[std_name]

                # Numeric value check
                if abs(float(row["value"]) - float(gt_row["value"])) <= 1e-6:
                    s["value_ok"] += 1
                else:
                    failures.append(
                        f"{fname} [{true_layout}] {std_name}: value={row['value']} "
                        f"(expected {gt_row['value']}, raw={row['raw_test_name']!r})"
                    )

                # Canonical unit check
                if row["unit"] == gt_row["unit"]:
                    s["unit_ok"] += 1
                else:
                    failures.append(
                        f"{fname} [{true_layout}] {std_name}: unit={row['unit']!r} "
                        f"(expected {gt_row['unit']!r})"
                    )
            else:
                failures.append(
                    f"{fname} [{true_layout}]: unexpected/unmapped test name {std_name!r} "
                    f"(raw={row['raw_test_name']!r})"
                )

        missing_tests = set(gt_tests.keys()) - seen_std_names
        for m_test in sorted(missing_tests):
            failures.append(f"{fname} [{true_layout}]: missing expected test {m_test!r}")

    # 4. Print Per-Layout Extraction Accuracy Table
    print("=== Extraction & Standardization Accuracy Per Layout ===")
    for layout in ["Layout_A", "Layout_B", "Layout_C"]:
        s = stats[layout]
        rt = s["reports_total"]
        er = s["expected_rows"]
        print(f"\n--- {layout} ({rt} PDFs, {er} test rows) ---")
        print(f"  Layout Detection : {pct(s['layout_ok'], rt)}")
        print(f"  Patient ID / MRN : {pct(s['pid_ok'], rt)}")
        print(f"  Patient Name     : {pct(s['name_ok'], rt)}")
        print(f"  Date of Birth    : {pct(s['dob_ok'], rt)}")
        print(f"  Sex              : {pct(s['sex_ok'], rt)}")
        print(f"  Report Date      : {pct(s['date_ok'], rt)}")
        print(f"  Test Names       : {pct(s['test_name_ok'], er)}")
        print(f"  Numeric Values   : {pct(s['value_ok'], er)}")
        print(f"  Canonical Units  : {pct(s['unit_ok'], er)}")

    total_reports = sum(stats[L]["reports_total"] for L in stats)
    total_rows = sum(stats[L]["expected_rows"] for L in stats)
    total_names_ok = sum(stats[L]["test_name_ok"] for L in stats)
    total_vals_ok = sum(stats[L]["value_ok"] for L in stats)
    total_units_ok = sum(stats[L]["unit_ok"] for L in stats)

    print("\n=== Overall Summary ===")
    print(f"  Total PDFs evaluated      : {total_reports}")
    print(f"  Duplicate hashes matched  : {pct(dup_detected, dup_total)}")
    print(f"  Overall Test Names        : {pct(total_names_ok, total_rows)}")
    print(f"  Overall Numeric Values    : {pct(total_vals_ok, total_rows)}")
    print(f"  Overall Canonical Units   : {pct(total_units_ok, total_rows)}")
    print(f"  Total Failed Checks       : {len(failures)}")

    if failures:
        print("\n=== Failed Rows / Checks ===")
        for item in failures[:30]:
            print(f"  - {item}")
        if len(failures) > 30:
            print(f"  ... and {len(failures) - 30} more")
        sys.exit(1)
    else:
        print("\nALL HEADER, TEST NAME, VALUE, UNIT, AND DUPLICATE HASH CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
