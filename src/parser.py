"""
Offline 3-Layer Smart Medical Lab Report PDF Parser (`src/parser.py`)
=====================================================================
Extracts structured patient metadata and raw test result rows from clinical
lab PDFs completely offline using a 3-layer architecture:

- Layer 1 (`parser_layer = "rules"`):
  Fast, exact parsers for known synthetic hospital formats (Layouts A, B, and C).
- Layer 2 (`parser_layer = "universal"`):
  Universal layout-agnostic reader for any unseen clinical lab PDF:
  1. Flexible Page-1 header reader (`extract_text(layout=True)`) supporting
     varied clinical labels (`Patient Name`/`Name`, `UHID`/`MR No.`/`Lab Id`,
     `Age / Sex` such as `29 Y / F` or `Male / 41 Y 01-Feb-1982`, and
     `Report Date`/`Approved On`/`Printed On`).
  2. Dynamic multi-page table reader (`page.extract_tables()`) that detects
     column indices from header keywords and skips non-result guideline tables.
  3. Multi-page borderless fallback (`page.extract_text(layout=True)`) that
     stops before `Interpretation:`/`Limitations:`/`Explanation:-`/`Reference:`
     blocks, strips leading `H`/`L` flags, and matches clinical units.
- Layer 3 (`parser_layer = "local_llm"`):
  Optional local Ollama backup (`http://localhost:11434/api/generate`,
  `model="qwen2.5:1.5b"`, `timeout=25`). Invoked ONLY when Layer 2 leaves
  `full_name` missing OR extracts `0` test rows; degrades gracefully if offline.
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

import pdfplumber

# Canonical hospital/lab names per known Layer-1 layout
LAB_NAMES = {
    "Layout_A": "City General Hospital Diagnostics",
    "Layout_B": "Metro Clinical Laboratories",
    "Layout_C": "Apex Medical Center Pathology",
}

# Placeholder tokens treated as missing Patient ID / MRN
MISSING_ID_TOKENS = {"", "n/a", "na", "none", "not provided", "-", "--", "unknown", "nil"}

# Known section headings and noise prefixes ignored during line scanning
IGNORED_LINE_PREFIXES = (
    "city general hospital",
    "metro clinical laboratories",
    "apex medical center",
    "clinical disclaimer",
    "pathology disclaimer",
    "note:",
    "notes:",
    "comments:",
    "comment:",
    "verified by",
    "reviewed by",
    "pathologist",
    "electronically verified",
    "page ",
    "test name",
    "investigation",
    "parameter",
    "observation",
    "**end of report**",
    "end of report",
    "method :",
    "method:",
    "specimen :",
    "specimen:",
    "sample type",
)

SECTION_HEADERS = {
    "hematology",
    "haematology",
    "diabetes & glucose",
    "biochemistry - glucose",
    "biochemistry / glycemic panel",
    "biochemistry",
    "clinical biochemistry",
    "lipid profile",
    "renal & liver function",
    "liver function test",
    "renal function test",
    "kidney function test",
    "complete blood count",
    "cbc",
    "differential leucocyte count",
    "differential leukocyte count",
    "biochemistry - renal & liver",
    "hepatic & renal function",
}

# Commentary block markers where borderless scanning on the current page should stop
COMMENTARY_STOP_PREFIXES = (
    "interpretation:",
    "interpretation :",
    "interpretation-",
    "limitations:",
    "limitations :",
    "limitation:",
    "explanation:-",
    "explanation:",
    "explanation :",
    "reference:",
    "references:",
    "clinical significance:",
    "clinical decision limits",
    "decision limits",
    "clinical disclaimer",
    "pathology disclaimer",
    "disclaimer:",
    "**end of report**",
    "end of report",
)

# Keywords identifying non-result reference/guideline tables to skip in Layer 2
NON_RESULT_TABLE_KEYWORDS = (
    "clinical decision",
    "decision limit",
    "risk category",
    "desirable",
    "borderline high",
    "very high",
    "trimester",
    "guideline",
    "american diabetes association",
    "atp iii",
)

# Lookahead stop pattern for Layer-1 two-column PDF text lines
NEXT_FIELD_STOP = (
    r"(?=[ \t]*(?:Lab\s+(?:No\.?|Requisition|Accession(?:\s+No\.?)?)|"
    r"Referring\s+Physician|Sample\s+Collected|Report(?:ed)?\s+(?:Date|Status)|"
    r"Specimen\s+Type)[ \t]*:|\r?$)"
)

# Layer-1 row regexes
ROW_VAL_UNIT_RANGE_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ,()/.-]*?)\s+"
    r"(?P<val>-?\d+(?:\.\d+)?)\s+"
    r"(?P<unit>[A-Za-z0-9%^/._-]+)\s+"
    r"(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)"
    r"(?:\s+(?P<flag>[LH]))?\s*$"
)

ROW_VAL_RANGE_UNIT_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ,()/.-]*?)\s+"
    r"(?P<val>-?\d+(?:\.\d+)?)\s+"
    r"(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)\s+"
    r"(?P<unit>[A-Za-z0-9%^/._-]+)\s*$"
)

# Comprehensive clinical unit pattern for Layer-2 borderless line parsing
CLINICAL_UNIT_PATTERN = (
    r"(?:"
    r"gm?/dL|gm%|g/L|mg/dL|mg/L|mcg/dL|ug/dL|[µμ]g/dL|ng/mL|ng/dL|pg/mL|pg|"
    r"mmol/L|umol/L|[µμ]mol/L|nmol/L|pmol/L|mEq/L|"
    r"(?:[xX]\s*)?10(?:\^?\d|[²³⁶⁹])\s*/\s*(?:[µμu]L|L|cmm|cu\.?mm|mm3)|"
    r"(?:mill(?:ion)?|thou(?:sand)?|lakhs?)\s*/\s*(?:cmm|cu\.?mm|[µμu]L|mm3)|"
    r"cells/cmm|cells/[µμu]L|/cmm|/cu\.?mm|/[µμu]L|"
    r"mm/1?(?:st)?\s*hr|fL|%|"
    r"microIU/mL|[µμu]IU/mL|mIU/mL|mIU/L|IU/L|IU/mL|U/L|"
    r"mL/min(?:/1\.73\s*m2)?|mg/g|sec(?:onds)?"
    r")"
)

# Layer-2 borderless line regex A: <Test Name>  [H|L] <Value>  <Unit>  [Ref Range]
UNIVERSAL_BORDERLESS_UNIT_FIRST_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ,()/&'.%-]{1,55}?)\s{2,}"
    r"(?:(?P<lead_flag>High|Low|[HL])(?:\s+|\b))?\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*(?:\*|[HL])?\s+"
    r"(?P<unit>" + CLINICAL_UNIT_PATTERN + r")"
    r"(?:\s+(?P<ref>(?:<\s*\d+(?:\.\d+)?|>\s*\d+(?:\.\d+)?|up\s*to\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:-|to)\s*\d+(?:\.\d+)?)))?"
    r"(?:\s+[HL*]+)?\s*$",
    flags=re.IGNORECASE,
)

# Layer-2 borderless line regex B: <Test Name>  [H|L] <Value>  <Ref Range>  <Unit>
UNIVERSAL_BORDERLESS_RANGE_FIRST_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ,()/&'.%-]{1,55}?)\s{2,}"
    r"(?:(?P<lead_flag>High|Low|[HL])(?:\s+|\b))?\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*(?:\*|[HL])?\s+"
    r"(?P<ref>(?:<\s*\d+(?:\.\d+)?|>\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:-|to)\s*\d+(?:\.\d+)?))\s+"
    r"(?P<unit>" + CLINICAL_UNIT_PATTERN + r")"
    r"(?:\s+[HL*]+)?\s*$",
    flags=re.IGNORECASE,
)

# Supported date token regex used across universal headers
DATE_TOKEN_PATTERN = (
    r"(?:"
    r"\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|"
    r"\d{1,2}[-\s][A-Za-z]{3,9}[-\s]\d{2,4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4}"
    r")"
)


# ---------------------------------------------------------------------------
# File Hashing, Layout Detection & Date Normalization
# ---------------------------------------------------------------------------


def get_file_hash(pdf_path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a PDF's raw bytes for duplicate detection."""
    return hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()


def detect_layout(text: str) -> str:
    """
    Identify known Layer-1 hospital layouts or return `'universal'` for unseen PDFs:
    - `'Layout_A'` -> City General Hospital Diagnostics
    - `'Layout_B'` -> Metro Clinical Laboratories
    - `'Layout_C'` -> Apex Medical Center Pathology
    - `'universal'` -> Any unseen external hospital/pathology report
    """
    lowered = text.lower()
    if "city general" in lowered:
        return "Layout_A"
    if "metro clinical" in lowered:
        return "Layout_B"
    if "apex medical" in lowered:
        return "Layout_C"
    return "universal"


def normalize_date(raw_date: str | None) -> str | None:
    """
    Parse common clinical date formats into ISO `'YYYY-MM-DD'`.
    Supports: YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, DD/MM/YY, DD-Mon-YY,
    DD-Mon-YYYY, DD Mon YYYY, and Mon DD, YYYY.
    """
    if not raw_date:
        return None

    # Extract just the date portion if a timestamp trails behind it
    token_match = re.search(DATE_TOKEN_PATTERN, raw_date.strip())
    cleaned = re.sub(r"\s+", " ", (token_match.group(0) if token_match else raw_date).strip())
    cleaned_norm = cleaned.replace(".", "/")

    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d-%b-%Y",
        "%d-%b-%y",
        "%d %b %Y",
        "%d %b %y",
        "%d-%B-%Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]
    for candidate in (cleaned, cleaned_norm):
        for fmt in formats:
            try:
                return datetime.strptime(candidate, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
    return None


def _clean_patient_id(raw_id: str | None) -> str | None:
    """Return stripped patient ID, or None if missing/placeholder."""
    if raw_id is None:
        return None
    cleaned = raw_id.strip().strip(":").strip()
    if cleaned.lower() in MISSING_ID_TOKENS:
        return None
    return cleaned


# ---------------------------------------------------------------------------
# Layer 1: Fast Exact Parsers for Synthetic Layouts A, B, and C
# ---------------------------------------------------------------------------


def extract_header_fields(text: str, layout_type: str) -> dict[str, str | None]:
    """Layer-1 header extractor for known Layouts A, B, and C."""
    lab_name = LAB_NAMES.get(layout_type, "Unknown Lab")

    name_match = re.search(
        r"Patient[ \t]+Name[ \t]*:[ \t]*(.*?)" + NEXT_FIELD_STOP,
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    full_name = name_match.group(1).strip() if name_match else None

    id_match = re.search(
        r"(?:Patient[ \t]+ID(?:[ \t]*/[ \t]*MRN)?|MR[ \t]+No\.?|MRN)[ \t]*:[ \t]*(.*?)"
        + NEXT_FIELD_STOP,
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    patient_id = _clean_patient_id(id_match.group(1) if id_match else None)

    dob: str | None = None
    sex: str | None = None

    combined_dob_sex = re.search(
        r"DOB\s*/\s*Sex\s*:\s*([0-9]{2}/[0-9]{2}/[0-9]{4}|[0-9]{4}-[0-9]{2}-[0-9]{2})\s*/\s*(Male|Female)\b",
        text,
        flags=re.IGNORECASE,
    )
    if combined_dob_sex:
        dob = normalize_date(combined_dob_sex.group(1))
        sex = combined_dob_sex.group(2).capitalize()
    else:
        dob_match = re.search(
            r"(?:Date\s+of\s+Birth|DOB)\s*:\s*(" + DATE_TOKEN_PATTERN + r")",
            text,
            flags=re.IGNORECASE,
        )
        if dob_match:
            dob = normalize_date(dob_match.group(1))

        sex_match = re.search(r"\bSex\s*:\s*(Male|Female)\b", text, flags=re.IGNORECASE)
        if sex_match:
            sex = sex_match.group(1).capitalize()

    rep_date_match = re.search(
        r"\bReport(?:ed)?\s+Date\s*:\s*(" + DATE_TOKEN_PATTERN + r")",
        text,
        flags=re.IGNORECASE,
    )
    report_date = normalize_date(rep_date_match.group(1)) if rep_date_match else None

    return {
        "lab_name": lab_name,
        "patient_id": patient_id,
        "full_name": full_name,
        "dob": dob,
        "sex": sex,
        "report_date": report_date,
    }


def _is_noise_or_section_line(line: str) -> bool:
    """Return True if a text line is a section header, divider, banner, or footer."""
    stripped = line.strip()
    if not stripped:
        return True
    if set(stripped) <= {"-", "=", "*", "_"}:
        return True
    if stripped.startswith("[") and stripped.endswith("]"):
        return True
    if stripped.startswith("(") and stripped.endswith(")"):
        return True

    lowered = stripped.lower().rstrip(":")
    if lowered in SECTION_HEADERS:
        return True
    if any(stripped.lower().startswith(prefix) for prefix in IGNORED_LINE_PREFIXES):
        return True
    return False


def _parse_range_str(range_str: str | None) -> tuple[float | None, float | None]:
    """
    Parse reference interval strings into `(ref_low, ref_high)`:
    - `'12.0 - 17.0'` or `'12.0 to 17.0'` -> `(12.0, 17.0)`
    - `'< 200'` or `'Up to 200'` -> `(0.0, 200.0)`
    - `'> 40'` -> `(40.0, None)`
    """
    if not range_str:
        return None, None
    cleaned = range_str.strip()

    m_interval = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(-?\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if m_interval:
        return float(m_interval.group(1)), float(m_interval.group(2))

    m_upper = re.search(r"(?:<|<=|up\s*to)\s*(\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if m_upper:
        return 0.0, float(m_upper.group(1))

    m_lower = re.search(r"(?:>|>=)\s*(\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if m_lower:
        return float(m_lower.group(1)), None

    return None, None


def _parse_layout_a_results(pages: list[Any], full_text: str) -> list[dict[str, Any]]:
    """Layer-1 parser for Layout A bordered grid tables."""
    results: list[dict[str, Any]] = []
    for page in pages:
        for table in page.extract_tables() or []:
            for row in table:
                cells = [(c or "").strip() for c in row]
                if len(cells) < 4:
                    continue
                raw_name, val_str, unit_str, range_str = cells[0], cells[1], cells[2], cells[3]
                if not raw_name or raw_name.lower() == "test name":
                    continue
                if raw_name.lower() in SECTION_HEADERS or not val_str:
                    continue
                try:
                    value = float(val_str)
                except ValueError:
                    continue
                ref_low, ref_high = _parse_range_str(range_str)
                results.append(
                    {
                        "raw_test_name": raw_name,
                        "value": value,
                        "unit": unit_str,
                        "ref_low": ref_low,
                        "ref_high": ref_high,
                    }
                )
    if results:
        return results

    return _parse_lines_with_regex(
        full_text,
        start_marker="reference range",
        stop_markers=("clinical disclaimer", "verified by:"),
        pattern=ROW_VAL_UNIT_RANGE_RE,
    )


def _parse_layout_b_results(full_text: str) -> list[dict[str, Any]]:
    """Layer-1 parser for Layout B monospace columns."""
    return _parse_lines_with_regex(
        full_text,
        start_marker="observed value",
        stop_markers=("note:", "pathologist:"),
        pattern=ROW_VAL_RANGE_UNIT_RE,
    )


def _parse_layout_c_results(full_text: str) -> list[dict[str, Any]]:
    """Layer-1 parser for Layout C pathology lines."""
    return _parse_lines_with_regex(
        full_text,
        start_marker="normal range",
        stop_markers=("pathology disclaimer", "reviewed by:"),
        pattern=ROW_VAL_UNIT_RANGE_RE,
    )


def _parse_lines_with_regex(
    full_text: str,
    start_marker: str | None,
    stop_markers: tuple[str, ...],
    pattern: re.Pattern[str],
) -> list[dict[str, Any]]:
    """Scan lines between header and footer markers and extract matching test rows."""
    results: list[dict[str, Any]] = []
    in_results_zone = start_marker is None

    for line in full_text.splitlines():
        lowered = line.strip().lower()
        if not in_results_zone:
            if start_marker and start_marker in lowered:
                in_results_zone = True
            continue
        if any(lowered.startswith(stop) for stop in stop_markers):
            break
        if _is_noise_or_section_line(line):
            continue
        match = pattern.match(line)
        if match:
            results.append(
                {
                    "raw_test_name": match.group("name").strip(),
                    "value": float(match.group("val")),
                    "unit": match.group("unit").strip(),
                    "ref_low": float(match.group("low")),
                    "ref_high": float(match.group("high")),
                }
            )
    return results


# ---------------------------------------------------------------------------
# Layer 2: Universal Layout-Agnostic Reader (Headers, Dynamic Tables, Borderless)
# ---------------------------------------------------------------------------

UNIVERSAL_RIGHT_COL_STOP = (
    r"(?=\s{2,}|\s+(?:Lab\s*(?:Id|No\.?|Ref)|UHID|MR\s*No\.?|MRN|Patient\s*ID|Reg(?:istered|istration)?|"
    r"Sample|Collected|Received|Report(?:ed)?|Approved|Printed|Ref\.?\s*By|Referring|"
    r"Age\s*/\s*(?:Sex|Gender)|(?:Sex|Gender)\s*/\s*Age|Barcode|SIN\s*No|Visit)\b|\r?$)"
)


def _infer_lab_name_universal(page1_text: str) -> str:
    """Pick a clean laboratory/hospital name from the top banner of Page 1."""
    skip_words = (
        "patient",
        "name",
        "uhid",
        "lab id",
        "mr no",
        "age",
        "sex",
        "gender",
        "collected",
        "reported",
        "approved",
        "printed",
        "page ",
        "www.",
        "http",
    )
    for raw_line in page1_text.splitlines()[:10]:
        cleaned = re.sub(r"\s+", " ", raw_line).strip()
        if len(cleaned) < 4:
            continue
        low = cleaned.lower()
        if any(low.startswith(w) for w in skip_words) or ":" in cleaned[:18]:
            continue
        return cleaned[:80]
    return "External Clinical Lab"


def _parse_sex_token(text_fragment: str) -> str | None:
    """Extract `'Male'` or `'Female'` from full words or `29 Y / F` / `M / 41 Y` shorthands."""
    m_full = re.search(r"\b(Male|Female)\b", text_fragment, flags=re.IGNORECASE)
    if m_full:
        return m_full.group(1).capitalize()

    m_short = re.search(
        r"(?:/\s*([MF])\b|\b([MF])\s*/|^\s*([MF])\s*$)",
        text_fragment.strip(),
        flags=re.IGNORECASE,
    )
    if m_short:
        letter = (m_short.group(1) or m_short.group(2) or m_short.group(3)).upper()
        return "Male" if letter == "M" else "Female"
    return None


def extract_universal_headers(page1_layout_text: str) -> dict[str, str | None]:
    """
    Layer-2 universal header reader on Page 1 (`extract_text(layout=True)`).
    Handles varied real-world labels including `Name`, `UHID`/`Lab Id`,
    `Sex/Age: 29 Y / F`, `Age / Sex: Male / 41 Y 01-Feb-1982`, and
    `Report Date`/`Approved On`/`Printed On`.
    """
    text = page1_layout_text
    lab_name = _infer_lab_name_universal(text)

    # 1. Patient Name (`Patient Name`, `Pt. Name`, or standalone `Name`)
    full_name: str | None = None
    for name_pat in (
        r"(?:^|\s{2,})(?:Patient(?:'s)?\s*Name|Pt\.?\s*Name)[ \t]*[:\-][ \t]*(.*?)" + UNIVERSAL_RIGHT_COL_STOP,
        r"(?:^|\s{2,})Name[ \t]*[:\-][ \t]*(.*?)" + UNIVERSAL_RIGHT_COL_STOP,
    ):
        m = re.search(name_pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            candidate_name = re.sub(r"\s+", " ", m.group(1)).strip()
            # Clean common courtesy titles while keeping actual name intact
            candidate_name = re.sub(
                r"^(?:Mr\.?|Mrs\.?|Ms\.?|Miss|Master|Dr\.?|Shri|Smt\.?)\s+",
                "",
                candidate_name,
                flags=re.IGNORECASE,
            ).strip()
            if candidate_name and not any(k in candidate_name.lower() for k in ("lab", "hospital", "clinic")):
                full_name = candidate_name
                break

    # 2. Patient ID / UHID / MR No. / Lab Id (supports dots & hyphens like UHID.DEMO.001)
    patient_id: str | None = None
    id_patterns = [
        r"\b(?:Patient\s*ID(?:\s*/\s*MRN)?|UHID(?:\s*No\.?)?|MR\s*No\.?|MRN|PID)[ \t]*[:\-][ \t]*([A-Za-z0-9._/-]+)",
        r"\b(?:Lab\s*(?:Id|No\.?)|Reg(?:istration)?\s*(?:No\.?|ID))[ \t]*[:\-][ \t]*([A-Za-z0-9._/-]+)",
    ]
    for id_pat in id_patterns:
        m = re.search(id_pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            cleaned_id = _clean_patient_id(m.group(1))
            if cleaned_id:
                patient_id = cleaned_id
                break

    # 3. DOB and Sex (supports separate fields AND combined `Sex/Age` or `Age / Sex` blocks)
    dob: str | None = None
    sex: str | None = None

    dob_match = re.search(
        r"\b(?:Date\s*of\s*Birth|DOB|Birth\s*Date)[ \t]*[:\-][ \t]*(" + DATE_TOKEN_PATTERN + r")",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if dob_match:
        dob = normalize_date(dob_match.group(1))

    age_sex_match = re.search(
        r"\b(?:Age\s*/\s*(?:Sex|Gender)|(?:Sex|Gender)\s*/\s*Age|Sex|Gender)[ \t]*[:\-][ \t]*(.*?)"
        + UNIVERSAL_RIGHT_COL_STOP,
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if age_sex_match:
        fragment = age_sex_match.group(1).strip()
        sex = _parse_sex_token(fragment)
        if dob is None:
            inline_dob = re.search(DATE_TOKEN_PATTERN, fragment)
            if inline_dob:
                dob = normalize_date(inline_dob.group(0))

    if sex is None:
        # Fallback scan on lines mentioning Age or Gender without a colon
        fallback_sex = re.search(r"\b(\d{1,3}\s*(?:Y|Yr|Yrs|Years)\s*/\s*(?:Male|Female|[MF]))\b", text, re.IGNORECASE)
        if fallback_sex:
            sex = _parse_sex_token(fallback_sex.group(1))

    # 4. Report Date (prioritizes Report Date / Reported On -> Approved On -> Printed On)
    report_date: str | None = None
    date_label_patterns = [
        r"\bReport(?:ed)?\s*(?:Date|On)?[ \t]*[:\-][ \t]*(" + DATE_TOKEN_PATTERN + r")",
        r"\bApproved\s*(?:On|Date)?[ \t]*[:\-][ \t]*(" + DATE_TOKEN_PATTERN + r")",
        r"\b(?:Authorized|Released)\s*(?:On|Date)?[ \t]*[:\-][ \t]*(" + DATE_TOKEN_PATTERN + r")",
        r"\bPrinted\s*(?:On|Date)?[ \t]*[:\-][ \t]*(" + DATE_TOKEN_PATTERN + r")",
    ]
    for d_pat in date_label_patterns:
        m = re.search(d_pat, text, flags=re.IGNORECASE)
        if m:
            parsed_dt = normalize_date(m.group(1))
            if parsed_dt:
                report_date = parsed_dt
                break

    return {
        "lab_name": lab_name,
        "patient_id": patient_id,
        "full_name": full_name,
        "dob": dob,
        "sex": sex,
        "report_date": report_date,
    }


def _clean_cell_test_name(raw_cell: str) -> str:
    """
    Clean a table test-name cell by keeping the primary analyte title and
    stripping secondary `Method: ...` or `(Photometry)` sub-lines.
    """
    lines = [ln.strip() for ln in (raw_cell or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    kept: list[str] = []
    for idx, ln in enumerate(lines):
        low = ln.lower()
        if idx > 0 and (
            low.startswith("method")
            or low.startswith("specimen")
            or (ln.startswith("(") and ln.endswith(")"))
        ):
            continue
        kept.append(ln)
    name = re.sub(r"\s+", " ", " ".join(kept)).strip(" *:-")
    # Strip trailing inline "Method : ..." if merged on the same line
    name = re.sub(r"\s+Method\s*[:\-].*$", "", name, flags=re.IGNORECASE).strip()
    return name


def _extract_numeric_value(raw_val: str) -> float | None:
    """Strip leading/trailing H/L/* flags and extract a clean float result."""
    if not raw_val:
        return None
    cleaned = re.sub(r"\s+", " ", raw_val).strip()
    cleaned = re.sub(r"^(?:High|Low|[HL*])\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*(?:High|Low|[HL*])$", "", cleaned, flags=re.IGNORECASE)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return float(cleaned)
    return None


def _detect_table_columns(table: list[list[str | None]]) -> tuple[int, dict[str, int]] | None:
    """
    Inspect the top rows of a PDF table to locate column indices for
    `name`, `value`, `unit`, and `ref`. Returns `(header_row_idx, col_map)` or None.
    """
    flat_preview = " ".join(
        " ".join((c or "") for c in row) for row in table[:6]
    ).lower()
    if any(kw in flat_preview for kw in NON_RESULT_TABLE_KEYWORDS):
        return None

    for r_idx, row in enumerate(table[:5]):
        cells = [re.sub(r"\s+", " ", (c or "")).strip().lower() for c in row]
        col_map: dict[str, int] = {}

        for c_idx, cell_text in enumerate(cells):
            if not cell_text:
                continue
            # Check reference interval BEFORE value so "Biological Reference Value" maps to `ref`
            if "ref" not in col_map and re.search(
                r"\b(?:ref|reference|interval|range|normal|biological)\b", cell_text
            ):
                col_map["ref"] = c_idx
            elif "unit" not in col_map and re.search(r"\bunit", cell_text):
                col_map["unit"] = c_idx
            elif "name" not in col_map and re.search(
                r"\b(?:observation|test|investigation|parameter|analyte|particular)", cell_text
            ):
                col_map["name"] = c_idx
            elif "value" not in col_map and re.search(
                r"\b(?:result|observed|value|reading|finding)s?\b", cell_text
            ):
                col_map["value"] = c_idx

        if "name" in col_map and "value" in col_map:
            return r_idx, col_map

    return None


def _parse_universal_page_tables(page: Any) -> list[dict[str, Any]]:
    """Extract test rows from valid result tables on a single PDF page."""
    rows_out: list[dict[str, Any]] = []

    for table in page.extract_tables() or []:
        if not table or len(table) < 2:
            continue
        detected = _detect_table_columns(table)
        if detected is None:
            continue

        header_idx, col_map = detected
        for raw_row in table[header_idx + 1 :]:
            if not raw_row:
                continue

            def get_col(key: str) -> str:
                idx = col_map.get(key)
                if idx is None or idx >= len(raw_row) or raw_row[idx] is None:
                    return ""
                return str(raw_row[idx]).strip()

            test_name = _clean_cell_test_name(get_col("name"))
            if not test_name or _is_noise_or_section_line(test_name):
                continue
            if any(kw in test_name.lower() for kw in NON_RESULT_TABLE_KEYWORDS):
                continue

            num_val = _extract_numeric_value(get_col("value"))
            if num_val is None:
                continue

            unit_str = re.sub(r"\s+", " ", get_col("unit")).strip()
            ref_low, ref_high = _parse_range_str(get_col("ref"))

            rows_out.append(
                {
                    "raw_test_name": test_name,
                    "value": num_val,
                    "unit": unit_str,
                    "ref_low": ref_low,
                    "ref_high": ref_high,
                }
            )

    return rows_out


def _parse_universal_page_borderless(page_layout_text: str) -> list[dict[str, Any]]:
    """
    Extract test rows from borderless `extract_text(layout=True)` text on a page,
    stopping before `Interpretation:` / `Limitations:` / `Explanation:-` / `Reference:` blocks.
    """
    rows_out: list[dict[str, Any]] = []

    for line in page_layout_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        lowered = stripped.lower()
        if any(lowered.startswith(stop) for stop in COMMENTARY_STOP_PREFIXES):
            break

        if _is_noise_or_section_line(stripped):
            continue

        # Skip obvious metadata lines containing key-value colons near start of line
        if ":" in stripped[:28]:
            continue

        match = UNIVERSAL_BORDERLESS_UNIT_FIRST_RE.match(line) or UNIVERSAL_BORDERLESS_RANGE_FIRST_RE.match(line)
        if not match:
            continue

        raw_name = re.sub(r"\s+", " ", match.group("name")).strip(" *:-")
        if len(raw_name) < 2 or _is_noise_or_section_line(raw_name):
            continue

        val = float(match.group("val"))
        unit_str = re.sub(r"\s+", " ", match.group("unit")).strip()
        ref_low, ref_high = _parse_range_str(match.group("ref"))

        rows_out.append(
            {
                "raw_test_name": raw_name,
                "value": val,
                "unit": unit_str,
                "ref_low": ref_low,
                "ref_high": ref_high,
            }
        )

    return rows_out


def parse_universal_layer2(pages: list[Any]) -> tuple[dict[str, str | None], list[dict[str, Any]], str]:
    """
    Run Layer-2 Universal Reader across all pages of an unseen PDF.
    Returns `(headers, results, combined_layout_text)`.
    """
    layout_texts = [p.extract_text(layout=True) or p.extract_text() or "" for p in pages]
    page1_text = layout_texts[0] if layout_texts else ""
    headers = extract_universal_headers(page1_text)

    results: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, float]] = set()

    for page, page_ltext in zip(pages, layout_texts):
        page_rows = _parse_universal_page_tables(page)
        if not page_rows:
            page_rows = _parse_universal_page_borderless(page_ltext)

        for r in page_rows:
            dedup_key = (r["raw_test_name"].lower(), float(r["value"]))
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                results.append(r)

    return headers, results, "\n".join(layout_texts)


# ---------------------------------------------------------------------------
# Layer 3: Local Ollama AI Backup (`qwen2.5:1.5b`, 100% Localhost)
# ---------------------------------------------------------------------------


def _query_local_ollama_backup(
    layout_text: str,
    model: str = "qwen2.5:1.5b",
    timeout: int = 25,
) -> dict[str, Any] | None:
    """
    Call local Ollama (`http://localhost:11434/api/generate`) with trimmed
    `layout=True` text to extract missing fields as JSON.
    Returns parsed dict on success, or None if Ollama is not running / times out.
    """
    trimmed_text = layout_text.strip()[:3500]
    if not trimmed_text:
        return None

    prompt = (
        "Extract patient details and numeric lab test results from the medical lab report text below. "
        "Return ONLY valid JSON matching this schema:\n"
        '{"full_name": "string or null", "patient_id": "string or null", '
        '"dob": "YYYY-MM-DD or null", "sex": "Male or Female or null", '
        '"report_date": "YYYY-MM-DD or null", '
        '"results": [{"raw_test_name": "string", "value": 0.0, "unit": "string", '
        '"ref_low": null, "ref_high": null}]}\n\n'
        f"REPORT TEXT:\n{trimmed_text}"
    )

    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            raw_json_str = body.get("response", "")
            parsed = json.loads(raw_json_str)
            return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _merge_ollama_backup(
    headers: dict[str, str | None],
    results: list[dict[str, Any]],
    llm_data: dict[str, Any],
) -> tuple[dict[str, str | None], list[dict[str, Any]], bool]:
    """Fill missing header fields or empty test results from Layer-3 Ollama JSON."""
    used_llm = False
    updated_headers = dict(headers)

    for key in ("full_name", "patient_id", "sex"):
        if not updated_headers.get(key) and isinstance(llm_data.get(key), str):
            val = llm_data[key].strip()
            if val and val.lower() not in MISSING_ID_TOKENS:
                updated_headers[key] = val
                used_llm = True

    for date_key in ("dob", "report_date"):
        if not updated_headers.get(date_key) and isinstance(llm_data.get(date_key), str):
            norm_dt = normalize_date(llm_data[date_key])
            if norm_dt:
                updated_headers[date_key] = norm_dt
                used_llm = True

    updated_results = list(results)
    if not updated_results and isinstance(llm_data.get("results"), list):
        for item in llm_data["results"]:
            if not isinstance(item, dict):
                continue
            r_name = str(item.get("raw_test_name") or "").strip()
            try:
                r_val = float(item["value"])
            except (KeyError, TypeError, ValueError):
                continue
            if not r_name:
                continue

            r_low = item.get("ref_low")
            r_high = item.get("ref_high")
            updated_results.append(
                {
                    "raw_test_name": r_name,
                    "value": r_val,
                    "unit": str(item.get("unit") or "").strip(),
                    "ref_low": float(r_low) if isinstance(r_low, (int, float)) else None,
                    "ref_high": float(r_high) if isinstance(r_high, (int, float)) else None,
                }
            )
        if updated_results:
            used_llm = True

    return updated_headers, updated_results, used_llm


# ---------------------------------------------------------------------------
# Public Entry Points (Single PDF & Folder Batch Parsing)
# ---------------------------------------------------------------------------


def parse_pdf(pdf_path: Path | str) -> dict[str, Any]:
    """
    Parse a single lab report PDF (or a folder of PDFs if a directory is passed)
    through the 3-layer smart parser:
    - Layer 1 (`rules`): Exact parsers for known synthetic Layouts A, B, and C
    - Layer 2 (`universal`): Layout-agnostic header, dynamic table, and borderless reader
    - Layer 3 (`local_llm`): Local Ollama `qwen2.5:1.5b` backup if `full_name` or `results` missing
    """
    path = Path(pdf_path)
    if path.is_dir():
        return {"reports": parse_folder(path)}

    file_hash = get_file_hash(path)

    with pdfplumber.open(str(path)) as pdf:
        page_texts = [page.extract_text() or "" for page in pdf.pages]
        full_text = "\n".join(page_texts)
        layout_type = detect_layout(full_text)

        # Layer 1: Fast rule parsers for known hospital layouts A, B, and C
        if layout_type in ("Layout_A", "Layout_B", "Layout_C"):
            parser_layer = "rules"
            headers = extract_header_fields(full_text, layout_type)
            if layout_type == "Layout_A":
                results = _parse_layout_a_results(pdf.pages, full_text)
            elif layout_type == "Layout_B":
                results = _parse_layout_b_results(full_text)
            else:
                results = _parse_layout_c_results(full_text)

            # If a known banner had an altered body with 0 rows, escalate to Layer 2
            if not results:
                u_headers, results, layout_text = parse_universal_layer2(pdf.pages)
                parser_layer = "universal"
                for k, v in u_headers.items():
                    if not headers.get(k) and v:
                        headers[k] = v
            else:
                layout_text = full_text
        else:
            # Layer 2: Universal Layout-Agnostic Reader
            parser_layer = "universal"
            headers, results, layout_text = parse_universal_layer2(pdf.pages)

        # Layer 3: Local Ollama AI Backup ONLY if full_name is missing OR 0 tests found
        if not headers.get("full_name") or len(results) == 0:
            llm_json = _query_local_ollama_backup(layout_text)
            if llm_json is not None:
                headers, results, used_llm = _merge_ollama_backup(headers, results, llm_json)
                if used_llm:
                    parser_layer = "local_llm"

        low_confidence = (not bool(headers.get("full_name"))) or (len(results) == 0)

    return {
        "file_name": path.name,
        "file_path": str(path),
        "file_hash": file_hash,
        "layout_type": layout_type,
        "parser_layer": parser_layer,
        "low_confidence": low_confidence,
        "lab_name": headers["lab_name"],
        "patient_id": headers["patient_id"],
        "full_name": headers["full_name"],
        "dob": headers["dob"],
        "sex": headers["sex"],
        "report_date": headers["report_date"],
        "results": results,
    }


def parse_folder(folder_path: Path | str) -> list[dict[str, Any]]:
    """Parse all `*.pdf` files in `folder_path` sorted by filename."""
    folder = Path(folder_path)
    return [parse_pdf(pdf_file) for pdf_file in sorted(folder.glob("*.pdf"))]
