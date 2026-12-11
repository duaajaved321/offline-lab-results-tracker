"""
SQLite Database Layer (`data/lab_tracker.db`)
=============================================
Manages persistent storage for the offline medical lab report tracker:
- `patients`: canonical patient records
- `reports`: metadata and SHA-256 file hash for each ingested PDF report
- `results`: standardized lab test values, units, reference ranges, and flags
- `review_queue`: ambiguous or low-confidence reports awaiting manual review
"""

from collections.abc import Generator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "lab_tracker.db"


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """
    Context-managed SQLite connection with dictionary-style row access and foreign keys enabled.
    Automatically commits on success, rolls back on error, and closes the file handle on Windows.
    """
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the 4 required tables if they do not already exist."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY,
        full_name TEXT,
        dob TEXT,
        sex TEXT
    );

    CREATE TABLE IF NOT EXISTS reports (
        report_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT,
        report_date TEXT,
        lab_name TEXT,
        file_name TEXT,
        file_hash TEXT UNIQUE,
        layout_type TEXT,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
    );

    CREATE TABLE IF NOT EXISTS results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        report_id INTEGER,
        raw_test_name TEXT,
        standard_name TEXT,
        value REAL,
        unit TEXT,
        ref_low REAL,
        ref_high REAL,
        flag TEXT,
        FOREIGN KEY (report_id) REFERENCES reports(report_id)
    );

    CREATE TABLE IF NOT EXISTS review_queue (
        queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_name TEXT,
        file_hash TEXT,
        candidate_patient_id TEXT,
        match_score REAL,
        extracted_json TEXT,
        status TEXT DEFAULT 'pending'
    );
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def file_hash_exists(
    file_hash: str,
    include_review_queue: bool = False,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Return True if a PDF with `file_hash` has already been stored."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM reports WHERE file_hash = ? LIMIT 1;",
            (file_hash,),
        ).fetchone()
        if row is not None:
            return True

        if include_review_queue:
            q_row = conn.execute(
                "SELECT 1 FROM review_queue WHERE file_hash = ? AND status = 'pending' LIMIT 1;",
                (file_hash,),
            ).fetchone()
            return q_row is not None

    return False


# ---------------------------------------------------------------------------
# Patient Helpers
# ---------------------------------------------------------------------------


def insert_patient(
    patient_id: str,
    full_name: str,
    dob: str | None,
    sex: str | None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Insert a patient record (or ignore if `patient_id` already exists)."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO patients (patient_id, full_name, dob, sex)
            VALUES (?, ?, ?, ?);
            """,
            (patient_id, full_name, dob, sex),
        )


def get_patient(patient_id: str, db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch a single patient by `patient_id`, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?;",
            (patient_id,),
        ).fetchone()
        return dict(row) if row else None


def get_all_patients(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all patients ordered by `patient_id`."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM patients ORDER BY patient_id;").fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Report & Result Helpers
# ---------------------------------------------------------------------------


def insert_report(
    patient_id: str | None,
    report_date: str | None,
    lab_name: str | None,
    file_name: str,
    file_hash: str,
    layout_type: str,
    results: list[dict[str, Any]] | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """
    Insert a report row and optionally bulk-insert its standardized `results`.
    Returns the newly created `report_id`.
    """
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO reports (patient_id, report_date, lab_name, file_name, file_hash, layout_type)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (patient_id, report_date, lab_name, file_name, file_hash, layout_type),
        )
        report_id = int(cursor.lastrowid)

        if results:
            _insert_results_in_tx(conn, report_id, results)

        return report_id


def insert_results(
    report_id: int,
    results: list[dict[str, Any]],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Insert multiple standardized test result rows for an existing `report_id`."""
    with get_connection(db_path) as conn:
        _insert_results_in_tx(conn, report_id, results)


def _insert_results_in_tx(
    conn: sqlite3.Connection,
    report_id: int,
    results: list[dict[str, Any]],
) -> None:
    """Internal helper to insert result rows inside an active transaction."""
    conn.executemany(
        """
        INSERT INTO results (
            report_id, raw_test_name, standard_name, value, unit, ref_low, ref_high, flag
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        [
            (
                report_id,
                r.get("raw_test_name"),
                r.get("standard_name"),
                r.get("value"),
                r.get("unit"),
                r.get("ref_low"),
                r.get("ref_high"),
                r.get("flag"),
            )
            for r in results
        ],
    )


def get_reports_by_patient(
    patient_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all reports for a given patient ordered chronologically."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM reports WHERE patient_id = ? ORDER BY report_date ASC, report_id ASC;",
            (patient_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_reports(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all stored reports."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM reports ORDER BY report_id ASC;").fetchall()
        return [dict(r) for r in rows]


def get_results_by_report(
    report_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all test result rows belonging to `report_id`."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM results WHERE report_id = ? ORDER BY result_id ASC;",
            (report_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_patient_results(
    patient_id: str,
    standard_name: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Query longitudinal test results for a patient (optionally filtered by test)."""
    query = """
        SELECT
            rep.report_id,
            rep.report_date,
            rep.lab_name,
            rep.file_name,
            res.result_id,
            res.raw_test_name,
            res.standard_name,
            res.value,
            res.unit,
            res.ref_low,
            res.ref_high,
            res.flag
        FROM results res
        JOIN reports rep ON rep.report_id = res.report_id
        WHERE rep.patient_id = ?
    """
    params: list[Any] = [patient_id]
    if standard_name is not None:
        query += " AND res.standard_name = ?"
        params.append(standard_name)
    query += " ORDER BY rep.report_date ASC, res.result_id ASC;"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Review Queue Helpers
# ---------------------------------------------------------------------------


def enqueue_review_item(
    file_name: str,
    file_hash: str,
    candidate_patient_id: str | None,
    match_score: float | None,
    extracted_data: dict[str, Any] | str,
    status: str = "pending",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Add an ambiguous or unverified report to `review_queue`."""
    payload = (
        extracted_data
        if isinstance(extracted_data, str)
        else json.dumps(extracted_data, ensure_ascii=False)
    )
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO review_queue (
                file_name, file_hash, candidate_patient_id, match_score, extracted_json, status
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (file_name, file_hash, candidate_patient_id, match_score, payload, status),
        )
        return int(cursor.lastrowid)


def get_review_queue(
    status: str | None = "pending",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch items from `review_queue` (filtered by status if provided)."""
    with get_connection(db_path) as conn:
        if status is None:
            rows = conn.execute("SELECT * FROM review_queue ORDER BY queue_id ASC;").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM review_queue WHERE status = ? ORDER BY queue_id ASC;",
                (status,),
            ).fetchall()
        return [dict(r) for r in rows]


def update_review_status(
    queue_id: int,
    status: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update the status (e.g., 'approved', 'rejected') of a review queue entry."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE review_queue SET status = ? WHERE queue_id = ?;",
            (status, queue_id),
        )
