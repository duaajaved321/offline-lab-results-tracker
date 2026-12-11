"""
Synthetic Medical Lab Report & PDF Generator
============================================
Generates:
1. 25 synthetic patients with reproducible health trends (stable, improving, worsening)
2. 3 to 5 lab reports per patient spanning 1-2 years (12 common clinical tests each)
3. Clean ground-truth records saved to `data/ground_truth.json`
4. Realistic text-based PDFs in `data/synthetic_pdfs/` across 3 distinct hospital/lab layouts,
   with ~28% noisy reports (name typos/variations, missing IDs, test aliases, mixed units)
   and 5 exact duplicate PDF files under different filenames.
"""

from datetime import date, timedelta
import json
from pathlib import Path
import random
import shutil
from faker import Faker
from fpdf import FPDF

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
NUM_PATIENTS = 25
NOISY_REPORT_RATIO = 0.28  # ~28% of original reports receive realistic messiness
NUM_DUPLICATES = 5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_ROOT / "data" / "synthetic_pdfs"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "ground_truth.json"

LAYOUT_CHOICES = ["Layout_A", "Layout_B", "Layout_C"]

# 12 standardized clinical lab tests grouped into 4 realistic sections.
# `abnormal_dir` indicates whether clinically worsening values typically go "high" or "low".
TESTS_CATALOG = [
    # Hematology
    {
        "name": "Hemoglobin",
        "section": "Hematology",
        "unit": "g/dL",
        "low": 12.0,
        "high": 17.0,
        "decimals": 1,
        "abnormal_dir": "low",
        "min_possible": 7.5,
        "max_possible": 19.5,
    },
    {
        "name": "WBC",
        "section": "Hematology",
        "unit": "x10^3/uL",
        "low": 4.0,
        "high": 11.0,
        "decimals": 1,
        "abnormal_dir": "high",
        "min_possible": 2.2,
        "max_possible": 18.5,
    },
    {
        "name": "Platelets",
        "section": "Hematology",
        "unit": "x10^3/uL",
        "low": 150,
        "high": 400,
        "decimals": 0,
        "abnormal_dir": "low",
        "min_possible": 85,
        "max_possible": 520,
    },
    # Diabetes & Glucose
    {
        "name": "HbA1c",
        "section": "Diabetes & Glucose",
        "unit": "%",
        "low": 4.0,
        "high": 5.6,
        "decimals": 1,
        "abnormal_dir": "high",
        "min_possible": 4.1,
        "max_possible": 10.8,
    },
    {
        "name": "Fasting Glucose",
        "section": "Diabetes & Glucose",
        "unit": "mg/dL",
        "low": 70,
        "high": 99,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 60,
        "max_possible": 240,
    },
    # Lipid Profile
    {
        "name": "Total Cholesterol",
        "section": "Lipid Profile",
        "unit": "mg/dL",
        "low": 125,
        "high": 199,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 110,
        "max_possible": 310,
    },
    {
        "name": "LDL Cholesterol",
        "section": "Lipid Profile",
        "unit": "mg/dL",
        "low": 0,
        "high": 99,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 45,
        "max_possible": 220,
    },
    {
        "name": "HDL Cholesterol",
        "section": "Lipid Profile",
        "unit": "mg/dL",
        "low": 40,
        "high": 80,
        "decimals": 0,
        "abnormal_dir": "low",
        "min_possible": 24,
        "max_possible": 95,
    },
    {
        "name": "Triglycerides",
        "section": "Lipid Profile",
        "unit": "mg/dL",
        "low": 0,
        "high": 149,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 50,
        "max_possible": 360,
    },
    # Renal & Liver Function
    {
        "name": "Creatinine",
        "section": "Renal & Liver Function",
        "unit": "mg/dL",
        "low": 0.60,
        "high": 1.20,
        "decimals": 2,
        "abnormal_dir": "high",
        "min_possible": 0.45,
        "max_possible": 2.60,
    },
    {
        "name": "ALT",
        "section": "Renal & Liver Function",
        "unit": "U/L",
        "low": 7,
        "high": 56,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 8,
        "max_possible": 165,
    },
    {
        "name": "AST",
        "section": "Renal & Liver Function",
        "unit": "U/L",
        "low": 10,
        "high": 40,
        "decimals": 0,
        "abnormal_dir": "high",
        "min_possible": 9,
        "max_possible": 140,
    },
]

# Layout-specific category subheading names (realistic hospital nomenclature)
SECTION_HEADINGS = {
    "Layout_A": {
        "Hematology": "HEMATOLOGY",
        "Diabetes & Glucose": "DIABETES & GLUCOSE",
        "Lipid Profile": "LIPID PROFILE",
        "Renal & Liver Function": "RENAL & LIVER FUNCTION",
    },
    "Layout_B": {
        "Hematology": "HEMATOLOGY",
        "Diabetes & Glucose": "BIOCHEMISTRY - GLUCOSE",
        "Lipid Profile": "LIPID PROFILE",
        "Renal & Liver Function": "BIOCHEMISTRY - RENAL & LIVER",
    },
    "Layout_C": {
        "Hematology": "HEMATOLOGY",
        "Diabetes & Glucose": "BIOCHEMISTRY / GLYCEMIC PANEL",
        "Lipid Profile": "LIPID PROFILE",
        "Renal & Liver Function": "HEPATIC & RENAL FUNCTION",
    },
}

# Realistic test aliases injected into noisy PDFs
TEST_ALIASES = {
    "Hemoglobin": ["Hgb", "Hb"],
    "WBC": ["White Blood Cell Count", "Total WBC"],
    "Platelets": ["Platelet Count", "PLT"],
    "HbA1c": ["A1C", "Glycated Hemoglobin"],
    "Fasting Glucose": ["FBS", "Glucose, Fasting"],
    "Total Cholesterol": ["Cholesterol, Total"],
    "LDL Cholesterol": ["LDL-C"],
    "HDL Cholesterol": ["HDL-C"],
    "Triglycerides": ["TG"],
    "Creatinine": ["Serum Creatinine"],
    "ALT": ["SGPT", "Alanine Aminotransferase"],
    "AST": ["SGOT", "Aspartate Aminotransferase"],
}

# Alternative SI unit conversions (mg/dL -> mmol/L) for mixed-unit noise injection
UNIT_CONVERSIONS = {
    "Fasting Glucose": {"unit": "mmol/L", "factor": 1 / 18.018, "decimals": 2},
    "Total Cholesterol": {"unit": "mmol/L", "factor": 1 / 38.67, "decimals": 2},
    "LDL Cholesterol": {"unit": "mmol/L", "factor": 1 / 38.67, "decimals": 2},
    "HDL Cholesterol": {"unit": "mmol/L", "factor": 1 / 38.67, "decimals": 2},
    "Triglycerides": {"unit": "mmol/L", "factor": 1 / 88.57, "decimals": 2},
}


# ---------------------------------------------------------------------------
# Step 1: Patient & Clinical Trend Generation
# ---------------------------------------------------------------------------


def generate_patients(fake: Faker, rng: random.Random) -> list[dict]:
    """Generate 25 reproducible patients with first, middle, and last names."""
    trends = ["stable", "improving", "worsening"]
    patients = []

    for idx in range(1, NUM_PATIENTS + 1):
        sex = rng.choice(["Male", "Female"])
        if sex == "Male":
            first = fake.first_name_male()
            middle = fake.first_name_male()
        else:
            first = fake.first_name_female()
            middle = fake.first_name_female()
        last = fake.last_name()

        # Ensure middle name differs from first name
        while middle == first:
            middle = fake.first_name_male() if sex == "Male" else fake.first_name_female()

        dob = fake.date_of_birth(minimum_age=22, maximum_age=78).strftime("%Y-%m-%d")
        trend = trends[(idx - 1) % len(trends)]

        patients.append(
            {
                "patient_id": f"PAT-{1000 + idx}",
                "first_name": first,
                "middle_name": middle,
                "last_name": last,
                "full_name": f"{first} {middle} {last}",
                "dob": dob,
                "sex": sex,
                "trend": trend,
            }
        )
    return patients


def format_value(val: float, decimals: int) -> int | float:
    """Round a numeric lab result cleanly to integer or fixed decimals."""
    return int(round(val)) if decimals == 0 else round(val, decimals)


def generate_patient_reports(
    patient: dict, fake: Faker, rng: random.Random, start_counter: int
) -> list[dict]:
    """
    Generate 3 to 5 chronological lab reports over 1-2 years for a single patient.
    Simulates stable, improving, or worsening trajectories on a subset of tests.
    """
    num_reports = rng.randint(3, 5)

    # Pick a first report date in 2024 and space subsequent visits every 90-170 days
    first_date = date(2024, 1, 10) + timedelta(days=rng.randint(0, 180))
    report_dates = [first_date]
    for _ in range(num_reports - 1):
        next_date = report_dates[-1] + timedelta(days=rng.randint(95, 165))
        report_dates.append(next_date)

    # Choose which tests actively follow the improving/worsening trajectory for this patient
    panel_groups = [
        {"HbA1c", "Fasting Glucose", "Total Cholesterol", "LDL Cholesterol", "Triglycerides", "HDL Cholesterol"},
        {"Hemoglobin", "Creatinine", "ALT", "AST", "Fasting Glucose"},
        {"HbA1c", "Fasting Glucose", "ALT", "AST", "Total Cholesterol", "LDL Cholesterol"},
    ]
    active_trend_tests = rng.choice(panel_groups)

    # Establish per-test starting baseline for this patient
    test_baselines = {}
    for test in TESTS_CATALOG:
        span = test["high"] - test["low"]
        # Safe normal baseline comfortably inside normal reference limits
        normal_min = test["low"] + 0.20 * span
        normal_max = test["high"] - 0.20 * span
        normal_val = rng.uniform(normal_min, normal_max)

        # Abnormal baseline significantly outside normal limits
        if test["abnormal_dir"] == "high":
            abnormal_val = test["high"] + rng.uniform(0.25, 0.75) * span
        else:
            abnormal_val = test["low"] - rng.uniform(0.20, 0.45) * span

        abnormal_val = max(test["min_possible"], min(test["max_possible"], abnormal_val))
        test_baselines[test["name"]] = (normal_val, abnormal_val)

    reports = []
    for visit_idx, rep_date in enumerate(report_dates):
        # Progress goes from 0.0 on first visit to 1.0 on final visit
        progress = visit_idx / max(1, num_reports - 1)
        layout_type = rng.choice(LAYOUT_CHOICES)

        # Sample collected 0 or 1 day prior to report date (mostly 1 day prior)
        collected_offset = rng.choices([0, 1], weights=[0.25, 0.75])[0]
        collected_date = rep_date - timedelta(days=collected_offset)

        results = []
        for test in TESTS_CATALOG:
            t_name = test["name"]
            normal_val, abnormal_val = test_baselines[t_name]
            span = test["high"] - test["low"]
            jitter = rng.uniform(-0.04, 0.04) * span

            if patient["trend"] == "stable" or t_name not in active_trend_tests:
                raw_val = normal_val + jitter
            elif patient["trend"] == "improving":
                # Starts abnormal at visit 0 and moves steadily toward normal
                raw_val = abnormal_val + (normal_val - abnormal_val) * (0.85 * progress) + jitter
            else:  # worsening
                # Starts normal at visit 0 and drifts steadily into abnormal range
                raw_val = normal_val + (abnormal_val - normal_val) * (0.95 * progress) + jitter

            clamped = max(test["min_possible"], min(test["max_possible"], raw_val))
            clean_val = format_value(clamped, test["decimals"])

            results.append(
                {
                    "test_name": t_name,
                    "section": test["section"],
                    "value": clean_val,
                    "unit": test["unit"],
                    "ref_low": test["low"],
                    "ref_high": test["high"],
                    "decimals": test["decimals"],
                }
            )

        report_num = start_counter + visit_idx
        filename = f"lab_report_{report_num:03d}.pdf"

        reports.append(
            {
                "report_index": report_num,
                "filename": filename,
                "layout_type": layout_type,
                "patient": patient,
                "report_date": rep_date,
                "collected_date": collected_date,
                "lab_no": f"LAB-{rep_date.year}-{10000 + report_num}",
                "referring_physician": f"Dr. {fake.first_name()} {fake.last_name()}",
                "specimen_type": rng.choice(["Whole Blood / Serum", "Whole Blood, Serum", "Serum & Whole Blood"]),
                "pathologist": f"Dr. {fake.first_name()} {fake.last_name()}, MD (Pathology)",
                "clean_results": results,
                "is_noisy": False,
                "noise_types": [],
                "is_duplicate": False,
                "duplicate_of": None,
            }
        )

    return reports


# ---------------------------------------------------------------------------
# Step 2: Realistic Messiness Injection (PDF View Only)
# ---------------------------------------------------------------------------


def make_name_variation(patient: dict, rng: random.Random) -> tuple[str, str]:
    """Create a realistic patient name typo or format variation."""
    first = patient["first_name"]
    middle = patient["middle_name"]
    last = patient["last_name"]
    mode = rng.choice(["missing_middle", "swapped_order", "typo"])

    if mode == "missing_middle":
        return f"{first} {last}", "name_missing_middle"
    if mode == "swapped_order":
        variant = rng.choice([f"{last}, {first}", f"{last} {first} {middle[0]}."])
        return variant, "name_swapped_order"

    # Slight spelling typo: swap two adjacent inner letters in first or last name
    target = last if len(last) >= 4 else first
    if len(target) >= 4:
        pos = rng.randint(1, len(target) - 2)
        chars = list(target)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        typo_word = "".join(chars)
    else:
        typo_word = target + "e"

    if target == last:
        return f"{first} {middle} {typo_word}", "name_typo"
    return f"{typo_word} {middle} {last}", "name_typo"


def build_pdf_display_data(report: dict, inject_noise: bool, rng: random.Random) -> dict:
    """
    Build the display dictionary used exclusively for rendering the PDF.
    Ground truth remains completely clean and standardized.
    """
    patient = report["patient"]
    display_name = patient["full_name"]
    display_patient_id = patient["patient_id"]
    noise_types = []

    # Deep-copy result rows for PDF rendering
    pdf_rows = [dict(r) for r in report["clean_results"]]

    if inject_noise:
        # Pick 2 distinct noise categories per noisy report so all messiness types are well-represented
        chosen_categories = rng.sample(
            ["name_variation", "missing_id", "test_aliases", "mixed_units"],
            k=rng.randint(2, 3),
        )

        if "name_variation" in chosen_categories:
            display_name, name_tag = make_name_variation(patient, rng)
            noise_types.append(name_tag)

        if "missing_id" in chosen_categories:
            display_patient_id = rng.choice(["", "N/A", "Not Provided"])
            noise_types.append("missing_patient_id")

        if "test_aliases" in chosen_categories:
            alias_candidates = [r for r in pdf_rows if r["test_name"] in TEST_ALIASES]
            for row in rng.sample(alias_candidates, k=rng.randint(2, 4)):
                row["display_test_name"] = rng.choice(TEST_ALIASES[row["test_name"]])
            noise_types.append("test_name_aliases")

        if "mixed_units" in chosen_categories:
            unit_candidates = [r for r in pdf_rows if r["test_name"] in UNIT_CONVERSIONS]
            for row in rng.sample(unit_candidates, k=rng.randint(2, 3)):
                conv = UNIT_CONVERSIONS[row["test_name"]]
                row["value"] = round(row["value"] * conv["factor"], conv["decimals"])
                row["ref_low"] = round(row["ref_low"] * conv["factor"], 1)
                row["ref_high"] = round(row["ref_high"] * conv["factor"], 1)
                row["unit"] = conv["unit"]
                row["decimals"] = conv["decimals"]
            noise_types.append("mixed_units_mmol_L")

    for row in pdf_rows:
        row.setdefault("display_test_name", row["test_name"])

    report["is_noisy"] = inject_noise
    report["noise_types"] = noise_types

    return {
        "display_name": display_name,
        "display_patient_id": display_patient_id,
        "dob": patient["dob"],
        "sex": patient["sex"],
        "lab_no": report["lab_no"],
        "referring_physician": report["referring_physician"],
        "specimen_type": report["specimen_type"],
        "collected_date": report["collected_date"],
        "report_date": report["report_date"],
        "pathologist": report["pathologist"],
        "rows": pdf_rows,
    }


# ---------------------------------------------------------------------------
# Step 3: Three Distinct Hospital/Lab PDF Renderers (fpdf2)
# ---------------------------------------------------------------------------


def format_number_str(val: int | float, decimals: int) -> str:
    """Format numbers consistently for PDF display."""
    if decimals == 0:
        return f"{int(round(val))}"
    return f"{val:.{decimals}f}"


def compute_flag(val: float, low: float, high: float) -> str:
    """Return L (low), H (high), or empty string for normal results."""
    if val < low:
        return "L"
    if val > high:
        return "H"
    return ""


def group_rows_by_section(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    """Preserve clinical section order when rendering rows."""
    section_order = [
        "Hematology",
        "Diabetes & Glucose",
        "Lipid Profile",
        "Renal & Liver Function",
    ]
    grouped = []
    for sec in section_order:
        sec_rows = [r for r in rows if r["section"] == sec]
        if sec_rows:
            grouped.append((sec, sec_rows))
    return grouped


def render_layout_a(pdf_data: dict, output_path: Path) -> None:
    """
    Layout A: "City General Hospital Diagnostics"
    - Top navy hospital banner
    - Boxed patient & specimen metadata header
    - Date format: YYYY-MM-DD
    - Bordered table: Test Name | Result | Unit | Reference Range
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(14, 12, 14)
    pdf.add_page()

    # Top Hospital Banner
    pdf.set_fill_color(22, 58, 95)
    pdf.rect(14, 12, 182, 22, style="F")
    pdf.set_xy(14, 14)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(182, 7, "CITY GENERAL HOSPITAL DIAGNOSTICS", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(
        182,
        5,
        "450 Healthcare Blvd, Suite 200, Springfield | Tel: (555) 234-8910",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        182,
        5,
        "Web: www.citygeneraldiagnostics.org | Email: labservices@citygeneraldiagnostics.org",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # Boxed Patient & Report Metadata Header
    pdf.set_text_color(20, 20, 20)
    pdf.set_draw_color(120, 130, 140)
    pdf.set_fill_color(246, 248, 250)
    pdf.rect(14, 38, 182, 28, style="DF")

    collected_str = pdf_data["collected_date"].strftime("%Y-%m-%d")
    report_str = pdf_data["report_date"].strftime("%Y-%m-%d")
    dob_str = pdf_data["dob"]  # Already YYYY-MM-DD

    left_fields = [
        ("Patient Name:", pdf_data["display_name"]),
        ("Patient ID:", pdf_data["display_patient_id"]),
        ("Date of Birth:", dob_str),
        ("Sex:", pdf_data["sex"]),
        ("Specimen Type:", pdf_data["specimen_type"]),
    ]
    right_fields = [
        ("Lab No.:", pdf_data["lab_no"]),
        ("Referring Physician:", pdf_data["referring_physician"]),
        ("Sample Collected:", collected_str),
        ("Report Date:", report_str),
        ("Report Status:", "Final"),
    ]

    y_pos = 40
    for idx in range(5):
        l_label, l_val = left_fields[idx]
        r_label, r_val = right_fields[idx]

        pdf.set_xy(17, y_pos)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(28, 5, l_label)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(60, 5, l_val)

        pdf.set_xy(108, y_pos)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(34, 5, r_label)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(50, 5, r_val)
        y_pos += 5

    # Results Table Header
    pdf.set_xy(14, 71)
    pdf.set_fill_color(22, 58, 95)
    pdf.set_text_color(255, 255, 255)
    pdf.set_draw_color(160, 170, 180)
    pdf.set_font("Helvetica", "B", 9)

    col_w = [72, 32, 34, 44]  # Sum = 182 mm
    headers = ["Test Name", "Result", "Unit", "Reference Range"]
    for w, h_text in zip(col_w, headers):
        pdf.cell(w, 7, f"  {h_text}", border=1, fill=True)
    pdf.ln(7)

    # Bordered Section Subheadings & Rows
    pdf.set_text_color(20, 20, 20)
    for sec_key, sec_rows in group_rows_by_section(pdf_data["rows"]):
        heading = SECTION_HEADINGS["Layout_A"][sec_key]
        pdf.set_fill_color(230, 236, 242)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(sum(col_w), 6, f"  {heading}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 8.5)
        for row in sec_rows:
            val_str = format_number_str(row["value"], row["decimals"])
            ref_str = f"{format_number_str(row['ref_low'], row['decimals'])} - {format_number_str(row['ref_high'], row['decimals'])}"

            pdf.cell(col_w[0], 6.2, f"  {row['display_test_name']}", border=1)
            pdf.cell(col_w[1], 6.2, f"  {val_str}", border=1)
            pdf.cell(col_w[2], 6.2, f"  {row['unit']}", border=1)
            pdf.cell(col_w[3], 6.2, f"  {ref_str}", border=1, new_x="LMARGIN", new_y="NEXT")

    # Bottom Footer
    pdf.set_draw_color(180, 180, 180)
    pdf.line(14, 258, 196, 258)
    pdf.set_xy(14, 260)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(
        182,
        4,
        "Clinical Disclaimer: Laboratory values must be correlated with clinical presentation by the "
        "attending physician. Reference intervals reflect standard adult population norms.",
    )
    pdf.set_xy(14, 271)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(120, 4.5, f"Verified by: {pdf_data['pathologist']}")
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(62, 4.5, "Page 1 of 1", align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.cell(182, 4.5, "Electronically verified -- no signature required")

    pdf.output(str(output_path))


def render_layout_b(pdf_data: dict, output_path: Path) -> None:
    """
    Layout B: "Metro Clinical Laboratories"
    - Classic monospace lab printout style (Courier)
    - Left-aligned header with MR No. and Collected / Reported dates in DD/MM/YYYY
    - Borderless space-aligned columns:
      Investigation | Observed Value | Reference Interval | Units
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    # Top Banner (Left-aligned clinical lab style)
    pdf.set_text_color(15, 15, 15)
    pdf.set_font("Courier", "B", 14)
    pdf.cell(0, 6, "METRO CLINICAL LABORATORIES", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Courier", "", 8.5)
    pdf.cell(
        0,
        4.5,
        "882 Westside Medical Plaza, Metro City | Phone: (555) 890-4412",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        0,
        4.5,
        "Website: www.metroclinlabs.com | Email: reports@metroclinlabs.com",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(0, 4.5, "=" * 86, new_x="LMARGIN", new_y="NEXT")

    # Convert dates to DD/MM/YYYY
    dob_obj = date.fromisoformat(pdf_data["dob"])
    dob_str = dob_obj.strftime("%d/%m/%Y")
    collected_str = pdf_data["collected_date"].strftime("%d/%m/%Y")
    reported_str = pdf_data["report_date"].strftime("%d/%m/%Y")

    # Left-aligned Metadata Block
    pdf.ln(1)
    pdf.set_font("Courier", "", 9)
    header_lines = [
        f"Patient Name       : {pdf_data['display_name']}",
        f"MR No.             : {pdf_data['display_patient_id']}",
        f"Lab Accession No.  : {pdf_data['lab_no']}",
        f"DOB / Sex          : {dob_str}  /  {pdf_data['sex']}",
        f"Referring Physician: {pdf_data['referring_physician']}",
        f"Specimen Type      : {pdf_data['specimen_type']}",
        f"Sample Collected   : {collected_str}        Reported Date : {reported_str}",
    ]
    for line in header_lines:
        pdf.cell(0, 4.8, line, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(1.5)
    pdf.set_font("Courier", "B", 9)
    pdf.cell(0, 4.5, "-" * 86, new_x="LMARGIN", new_y="NEXT")
    col_header = f"{'Investigation':<30} {'Observed Value':<16} {'Reference Interval':<22} {'Units':<14}"
    pdf.cell(0, 5, col_header, new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 4.5, "-" * 86, new_x="LMARGIN", new_y="NEXT")

    # Borderless Space-Aligned Result Rows
    for sec_key, sec_rows in group_rows_by_section(pdf_data["rows"]):
        heading = SECTION_HEADINGS["Layout_B"][sec_key]
        pdf.ln(1.5)
        pdf.set_font("Courier", "B", 9)
        pdf.cell(0, 5, f"[ {heading} ]", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Courier", "", 9)
        for row in sec_rows:
            val_str = format_number_str(row["value"], row["decimals"])
            ref_str = (
                f"{format_number_str(row['ref_low'], row['decimals'])} - "
                f"{format_number_str(row['ref_high'], row['decimals'])}"
            )
            line = f"{row['display_test_name']:<30} {val_str:<16} {ref_str:<22} {row['unit']:<14}"
            pdf.cell(0, 5.2, line, new_x="LMARGIN", new_y="NEXT")

    # Bottom Footer
    pdf.set_xy(12, 256)
    pdf.set_font("Courier", "", 8)
    pdf.cell(0, 4, "-" * 86, new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(
        186,
        3.8,
        "Note: Please correlate test results clinically. Unexpected findings should be confirmed "
        "with repeat testing. Assay methods calibrated to international reference standards.",
    )
    pdf.set_xy(12, 270)
    pdf.set_font("Courier", "B", 8.5)
    pdf.cell(135, 4.5, f"Pathologist: {pdf_data['pathologist']}")
    pdf.set_font("Courier", "", 8.5)
    pdf.cell(51, 4.5, "Page 1 of 1", align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(12)
    pdf.cell(0, 4.5, "Electronically verified -- no signature required")

    pdf.output(str(output_path))


def render_layout_c(pdf_data: dict, output_path: Path) -> None:
    """
    Layout C: "Apex Medical Center Pathology"
    - Serif pathology header with accent bar
    - Two-column patient info block
    - Date format: Mon DD, YYYY (e.g., Apr 12, 2025)
    - Section dividers and columns:
      Parameter | Result | Units | Normal Range | Flag (L/H)
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(14, 12, 14)
    pdf.add_page()

    # Top Centered Pathology Banner
    pdf.set_text_color(115, 28, 36)
    pdf.set_font("Times", "B", 16)
    pdf.cell(182, 7, "APEX MEDICAL CENTER PATHOLOGY", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(55, 55, 55)
    pdf.set_font("Times", "", 9)
    pdf.cell(
        182,
        4.5,
        "1200 Apex Parkway, Department of Clinical Pathology, Oakridge | Tel: (555) 771-3000",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        182,
        4.5,
        "Portal: www.apexmedpathology.org | Inquiries: pathology@apexmedpathology.org",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_draw_color(115, 28, 36)
    pdf.set_line_width(0.6)
    pdf.line(14, 30, 196, 30)
    pdf.set_line_width(0.2)

    # Convert dates to Mon DD, YYYY
    dob_str = date.fromisoformat(pdf_data["dob"]).strftime("%b %d, %Y")
    collected_str = pdf_data["collected_date"].strftime("%b %d, %Y")
    report_str = pdf_data["report_date"].strftime("%b %d, %Y")

    # Two-Column Patient Info Block
    pdf.set_text_color(20, 20, 20)
    left_info = [
        ("Patient Name", pdf_data["display_name"]),
        ("Patient ID / MRN", pdf_data["display_patient_id"]),
        ("Date of Birth", dob_str),
        ("Sex", pdf_data["sex"]),
    ]
    right_info = [
        ("Lab Requisition", pdf_data["lab_no"]),
        ("Referring Physician", pdf_data["referring_physician"]),
        ("Specimen Type", pdf_data["specimen_type"]),
        ("Sample Collected", collected_str),
        ("Report Date", report_str),
    ]

    y_start = 34
    for i, (label, val) in enumerate(left_info):
        pdf.set_xy(14, y_start + i * 5.2)
        pdf.set_font("Times", "B", 9.5)
        pdf.cell(32, 5, f"{label}:")
        pdf.set_font("Times", "", 9.5)
        pdf.cell(56, 5, val)

    for i, (label, val) in enumerate(right_info):
        pdf.set_xy(106, y_start + i * 5.2)
        pdf.set_font("Times", "B", 9.5)
        pdf.cell(35, 5, f"{label}:")
        pdf.set_font("Times", "", 9.5)
        pdf.cell(55, 5, val)

    pdf.set_draw_color(160, 160, 160)
    pdf.line(14, 62, 196, 62)

    # Table Column Header
    col_w = [62, 26, 28, 42, 24]  # Sum = 182 mm
    col_titles = ["Parameter", "Result", "Units", "Normal Range", "Flag (L/H)"]
    pdf.set_xy(14, 64)
    pdf.set_font("Times", "B", 9.5)
    pdf.set_fill_color(242, 235, 236)
    for w, title in zip(col_w, col_titles):
        pdf.cell(w, 6.5, f" {title}", fill=True)
    pdf.ln(6.5)
    pdf.set_draw_color(115, 28, 36)
    pdf.line(14, 70.5, 196, 70.5)

    # Section Dividers & Result Rows
    for sec_key, sec_rows in group_rows_by_section(pdf_data["rows"]):
        heading = SECTION_HEADINGS["Layout_C"][sec_key]
        pdf.ln(2)
        pdf.set_font("Times", "B", 9.5)
        pdf.set_text_color(115, 28, 36)
        pdf.cell(182, 5.5, heading, new_x="LMARGIN", new_y="NEXT")
        y_line = pdf.get_y()
        pdf.set_draw_color(190, 150, 155)
        pdf.line(14, y_line, 196, y_line)

        pdf.set_text_color(20, 20, 20)
        pdf.set_font("Times", "", 9.5)
        for row in sec_rows:
            val_str = format_number_str(row["value"], row["decimals"])
            ref_str = (
                f"{format_number_str(row['ref_low'], row['decimals'])} - "
                f"{format_number_str(row['ref_high'], row['decimals'])}"
            )
            flag = compute_flag(row["value"], row["ref_low"], row["ref_high"])

            pdf.cell(col_w[0], 5.8, f" {row['display_test_name']}")
            pdf.cell(col_w[1], 5.8, f" {val_str}")
            pdf.cell(col_w[2], 5.8, f" {row['unit']}")
            pdf.cell(col_w[3], 5.8, f" {ref_str}")
            pdf.set_font("Times", "B", 9.5)
            pdf.cell(col_w[4], 5.8, f"   {flag}", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Times", "", 9.5)

            row_y = pdf.get_y()
            pdf.set_draw_color(232, 232, 232)
            pdf.line(14, row_y, 196, row_y)

    # Bottom Footer
    pdf.set_draw_color(150, 150, 150)
    pdf.line(14, 258, 196, 258)
    pdf.set_xy(14, 260)
    pdf.set_font("Times", "I", 8.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(
        182,
        4,
        "Pathology Disclaimer: Results pertain solely to the specimen tested and must be evaluated "
        "alongside patient history. Flag key: L = Below Normal Range, H = Above Normal Range.",
    )
    pdf.set_xy(14, 271)
    pdf.set_font("Times", "B", 9)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(130, 4.5, f"Reviewed by: {pdf_data['pathologist']}")
    pdf.set_font("Times", "", 9)
    pdf.cell(52, 4.5, "Page 1 of 1", align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Times", "I", 8.5)
    pdf.cell(182, 4.5, "Electronically verified -- no signature required")

    pdf.output(str(output_path))


LAYOUT_RENDERERS = {
    "Layout_A": render_layout_a,
    "Layout_B": render_layout_b,
    "Layout_C": render_layout_c,
}


# ---------------------------------------------------------------------------
# Step 4: Orchestrate Full Dataset Generation & Ground Truth Export
# ---------------------------------------------------------------------------


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    Faker.seed(RANDOM_SEED)
    fake = Faker("en_US")
    fake.seed_instance(RANDOM_SEED)

    # Ensure output directories exist and remove stale PDFs from prior runs
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for old_pdf in PDF_DIR.glob("*.pdf"):
        old_pdf.unlink()

    # 1. Generate 25 patients
    patients = generate_patients(fake, rng)

    # 2. Generate 3-5 chronological reports per patient
    all_reports = []
    counter = 1
    for patient in patients:
        p_reports = generate_patient_reports(patient, fake, rng, counter)
        all_reports.extend(p_reports)
        counter += len(p_reports)

    # 3. Select ~28% of original reports to receive realistic messiness
    num_noisy = round(len(all_reports) * NOISY_REPORT_RATIO)
    noisy_indices = set(rng.sample(range(len(all_reports)), k=num_noisy))

    # 4. Render original PDFs
    for idx, report in enumerate(all_reports):
        inject_noise = idx in noisy_indices
        pdf_display = build_pdf_display_data(report, inject_noise, rng)
        out_path = PDF_DIR / report["filename"]
        renderer = LAYOUT_RENDERERS[report["layout_type"]]
        renderer(pdf_display, out_path)

    # 5. Create 5 exact duplicate PDFs copied under different filenames
    duplicate_sources = rng.sample(all_reports, k=NUM_DUPLICATES)
    duplicate_reports = []
    for dup_idx, src_report in enumerate(duplicate_sources, start=1):
        dup_filename = f"lab_report_dup_{dup_idx:02d}.pdf"
        shutil.copyfile(PDF_DIR / src_report["filename"], PDF_DIR / dup_filename)

        dup_entry = dict(src_report)
        dup_entry["filename"] = dup_filename
        dup_entry["is_duplicate"] = True
        dup_entry["duplicate_of"] = src_report["filename"]
        duplicate_reports.append(dup_entry)

    combined_reports = all_reports + duplicate_reports

    # 6. Build clean ground_truth.json
    clean_patients = [
        {
            "patient_id": p["patient_id"],
            "full_name": p["full_name"],
            "dob": p["dob"],
            "sex": p["sex"],
            "trend": p["trend"],
        }
        for p in patients
    ]

    report_manifest = [
        {
            "filename": r["filename"],
            "patient_id": r["patient"]["patient_id"],
            "layout_type": r["layout_type"],
            "report_date": r["report_date"].strftime("%Y-%m-%d"),
            "is_duplicate": r["is_duplicate"],
            "duplicate_of": r["duplicate_of"],
            "is_noisy": r["is_noisy"],
            "noise_types": r["noise_types"],
        }
        for r in combined_reports
    ]

    # Flat standardized test records as requested
    ground_truth_records = []
    for r in combined_reports:
        rep_date_str = r["report_date"].strftime("%Y-%m-%d")
        p_id = r["patient"]["patient_id"]
        for test_row in r["clean_results"]:
            ground_truth_records.append(
                {
                    "patient_id": p_id,
                    "filename": r["filename"],
                    "layout_type": r["layout_type"],
                    "report_date": rep_date_str,
                    "test_name": test_row["test_name"],
                    "value": test_row["value"],
                    "unit": test_row["unit"],
                    "is_duplicate": r["is_duplicate"],
                }
            )

    layout_counts = {layout: 0 for layout in LAYOUT_CHOICES}
    for r in combined_reports:
        layout_counts[r["layout_type"]] += 1

    ground_truth_payload = {
        "summary": {
            "seed": RANDOM_SEED,
            "total_patients": len(clean_patients),
            "total_original_pdfs": len(all_reports),
            "total_duplicate_pdfs": len(duplicate_reports),
            "total_pdfs": len(combined_reports),
            "noisy_original_pdfs": num_noisy,
            "pdfs_per_layout": layout_counts,
            "total_test_records": len(ground_truth_records),
        },
        "patients": clean_patients,
        "reports": report_manifest,
        "records": ground_truth_records,
    }

    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUND_TRUTH_PATH, "w", encoding="utf-8") as f:
        json.dump(ground_truth_payload, f, indent=2)

    # Print generation summary
    print("=== Synthetic Medical Lab Dataset Summary ===")
    print(f"Total patients           : {len(clean_patients)}")
    print(f"Original reports created : {len(all_reports)}")
    print(f"Noisy original reports   : {num_noisy} ({num_noisy / len(all_reports) * 100:.1f}%)")
    print(f"Exact duplicate PDFs     : {len(duplicate_reports)}")
    print(f"Total PDF files          : {len(combined_reports)}")
    print("PDFs per layout:")
    for layout, count in layout_counts.items():
        print(f"  - {layout}: {count}")
    print(f"Total clean test records : {len(ground_truth_records)}")
    print(f"Saved ground truth to    : {GROUND_TRUTH_PATH}")
    print(f"Saved PDFs to            : {PDF_DIR}")


if __name__ == "__main__":
    main()
