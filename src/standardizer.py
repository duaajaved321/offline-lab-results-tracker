"""
Lab Test Name, Unit & Value Standardizer (`src/standardizer.py`)
================================================================
Normalizes raw extracted PDF lab rows into a consistent canonical format:
1. Maps clinical test aliases (`A1C`, `FBS`, `fasting blood sugar`, `blood sugar fasting`,
   `cholesterol`, `direct ldl`, `triglyceride`, `creatinine, serum`, `platelet count`,
   `Hgb`, `SGPT`, `sgpt (alt)`, `SGOT`, `sgot (ast)`, etc.) to the 12 canonical test names.
2. Normalizes unit aliases (`gm/dL` -> `g/dL`, `mm/1hr` -> `mm/hr`, `X 10³ / µL` -> `x10^3/uL`)
   and converts alternate units (`mmol/L` -> `mg/dL` for glucose/lipids, raw `/cmm` -> `x10^3/uL`
   for WBC/Platelets) across both values and reference intervals.
3. Computes clinical abnormality flags (`"Low"`, `"Normal"`, `"High"`).
"""

import re
from typing import Any

# Canonical unit and decimal precision for each of the 12 core tracked tests
CANONICAL_SPECS: dict[str, dict[str, Any]] = {
    "Hemoglobin": {"unit": "g/dL", "decimals": 1},
    "WBC": {"unit": "x10^3/uL", "decimals": 1},
    "Platelets": {"unit": "x10^3/uL", "decimals": 0},
    "HbA1c": {"unit": "%", "decimals": 1},
    "Fasting Glucose": {"unit": "mg/dL", "decimals": 0},
    "Total Cholesterol": {"unit": "mg/dL", "decimals": 0},
    "LDL Cholesterol": {"unit": "mg/dL", "decimals": 0},
    "HDL Cholesterol": {"unit": "mg/dL", "decimals": 0},
    "Triglycerides": {"unit": "mg/dL", "decimals": 0},
    "Creatinine": {"unit": "mg/dL", "decimals": 2},
    "ALT": {"unit": "U/L", "decimals": 0},
    "AST": {"unit": "U/L", "decimals": 0},
}

# Normalized lowercase alias -> canonical test name lookup
ALIAS_LOOKUP: dict[str, str] = {
    # Hemoglobin
    "hemoglobin": "Hemoglobin",
    "haemoglobin": "Hemoglobin",
    "hemoglobin (hb)": "Hemoglobin",
    "haemoglobin (hb)": "Hemoglobin",
    "hb (hemoglobin)": "Hemoglobin",
    "hgb": "Hemoglobin",
    "hb": "Hemoglobin",
    # WBC
    "wbc": "WBC",
    "white blood cell count": "WBC",
    "white blood cells": "WBC",
    "total wbc": "WBC",
    "total wbc count": "WBC",
    "wbc count": "WBC",
    "total leucocyte count": "WBC",
    "total leukocyte count": "WBC",
    "total leucocytes count": "WBC",
    "tlc": "WBC",
    "leukocytes": "WBC",
    "leucocytes": "WBC",
    # Platelets
    "platelets": "Platelets",
    "platelet count": "Platelets",
    "total platelet count": "Platelets",
    "plt": "Platelets",
    "thrombocytes": "Platelets",
    # HbA1c
    "hba1c": "HbA1c",
    "hb a1c": "HbA1c",
    "a1c": "HbA1c",
    "glycated hemoglobin": "HbA1c",
    "glycated haemoglobin": "HbA1c",
    "glycosylated hemoglobin": "HbA1c",
    "glycosylated haemoglobin": "HbA1c",
    "hba1c (glycated hemoglobin)": "HbA1c",
    # Fasting Glucose
    "fasting glucose": "Fasting Glucose",
    "glucose, fasting": "Fasting Glucose",
    "glucose fasting": "Fasting Glucose",
    "glucose - fasting": "Fasting Glucose",
    "glucose (fasting)": "Fasting Glucose",
    "fasting blood sugar": "Fasting Glucose",
    "blood sugar fasting": "Fasting Glucose",
    "blood sugar (fasting)": "Fasting Glucose",
    "fasting blood glucose": "Fasting Glucose",
    "blood glucose fasting": "Fasting Glucose",
    "fasting plasma glucose": "Fasting Glucose",
    "fbs": "Fasting Glucose",
    "fpg": "Fasting Glucose",
    # Total Cholesterol
    "total cholesterol": "Total Cholesterol",
    "cholesterol": "Total Cholesterol",
    "cholesterol, total": "Total Cholesterol",
    "cholesterol total": "Total Cholesterol",
    "cholesterol - total": "Total Cholesterol",
    "serum cholesterol": "Total Cholesterol",
    "t. cholesterol": "Total Cholesterol",
    # LDL Cholesterol
    "ldl cholesterol": "LDL Cholesterol",
    "direct ldl": "LDL Cholesterol",
    "ldl direct": "LDL Cholesterol",
    "direct ldl cholesterol": "LDL Cholesterol",
    "ldl cholesterol, direct": "LDL Cholesterol",
    "ldl cholesterol - direct": "LDL Cholesterol",
    "ldl - direct": "LDL Cholesterol",
    "ldl-c": "LDL Cholesterol",
    "ldl c": "LDL Cholesterol",
    "ldl": "LDL Cholesterol",
    "low density lipoprotein": "LDL Cholesterol",
    # HDL Cholesterol
    "hdl cholesterol": "HDL Cholesterol",
    "direct hdl": "HDL Cholesterol",
    "hdl direct": "HDL Cholesterol",
    "hdl cholesterol, direct": "HDL Cholesterol",
    "hdl - direct": "HDL Cholesterol",
    "hdl-c": "HDL Cholesterol",
    "hdl c": "HDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "high density lipoprotein": "HDL Cholesterol",
    # Triglycerides
    "triglycerides": "Triglycerides",
    "triglyceride": "Triglycerides",
    "serum triglycerides": "Triglycerides",
    "triglycerides, serum": "Triglycerides",
    "tg": "Triglycerides",
    "trigs": "Triglycerides",
    # Creatinine
    "creatinine": "Creatinine",
    "serum creatinine": "Creatinine",
    "creatinine, serum": "Creatinine",
    "creatinine - serum": "Creatinine",
    "s. creatinine": "Creatinine",
    "creat": "Creatinine",
    # ALT
    "alt": "ALT",
    "sgpt": "ALT",
    "alanine aminotransferase": "ALT",
    "alanine transaminase": "ALT",
    "alt (sgpt)": "ALT",
    "sgpt (alt)": "ALT",
    "sgpt / alt": "ALT",
    "alt / sgpt": "ALT",
    # AST
    "ast": "AST",
    "sgot": "AST",
    "aspartate aminotransferase": "AST",
    "aspartate transaminase": "AST",
    "ast (sgot)": "AST",
    "sgot (ast)": "AST",
    "sgot / ast": "AST",
    "ast / sgot": "AST",
}

# Conversion multipliers from alternate normalized unit key -> canonical unit
CONVERSION_FACTORS: dict[tuple[str, str], float] = {
    ("Fasting Glucose", "mmol/l"): 18.018,
    ("Total Cholesterol", "mmol/l"): 38.67,
    ("LDL Cholesterol", "mmol/l"): 38.67,
    ("HDL Cholesterol", "mmol/l"): 38.67,
    ("Triglycerides", "mmol/l"): 88.57,
    ("Creatinine", "umol/l"): 1 / 88.4,
    ("Hemoglobin", "g/l"): 0.1,
    ("Platelets", "lakhs/cmm"): 100.0,
    ("Platelets", "lakh/cmm"): 100.0,
    ("Platelets", "lakhs/ul"): 100.0,
}

# Raw cell-per-microliter unit keys (`1 cmm == 1 uL`) where counts >= 100 scale by 0.001 to x10^3/uL
RAW_PER_UL_UNITS = {"/cmm", "cells/cmm", "/cu.mm", "/cumm", "/ul", "cells/ul"}

# Unit string normalization -> clean display unit (used for both canonical & general clinical tests)
UNIT_SYNONYMS: dict[str, str] = {
    "g/dl": "g/dL",
    "gm/dl": "g/dL",
    "gm%": "g/dL",
    "g/l": "g/L",
    "x10^3/ul": "x10^3/uL",
    "10^3/ul": "x10^3/uL",
    "10^9/l": "x10^3/uL",
    "k/ul": "x10^3/uL",
    "thou/cmm": "x10^3/uL",
    "thousand/cmm": "x10^3/uL",
    "/cmm": "/cmm",
    "cells/cmm": "/cmm",
    "/cu.mm": "/cmm",
    "/cumm": "/cmm",
    "million/cmm": "million/cmm",
    "mill/cmm": "million/cmm",
    "million/ul": "million/uL",
    "mill/ul": "million/uL",
    "mm/hr": "mm/hr",
    "mm/1hr": "mm/hr",
    "mm/1sthr": "mm/hr",
    "%": "%",
    "fl": "fL",
    "pg": "pg",
    "mg/dl": "mg/dL",
    "mmol/l": "mmol/L",
    "umol/l": "umol/L",
    "ng/ml": "ng/mL",
    "pg/ml": "pg/mL",
    "u/l": "U/L",
    "iu/l": "U/L",
    "microiu/ml": "uIU/mL",
    "uiu/ml": "uIU/mL",
    "miu/ml": "mIU/mL",
}


def _clean_key(text: str) -> str:
    """Collapse internal whitespace and lowercase a string for dictionary matching."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def _normalize_unit_key(unit: str) -> str:
    """
    Normalize Unicode symbols and internal whitespace in clinical units so variants
    like `'X 10³ / µL'`, `'gm / dL'`, and `'mm / 1st hr'` match reliably.
    """
    if not unit:
        return ""
    u = unit.strip()
    u = (
        u.replace("µ", "u")
        .replace("μ", "u")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace("⁶", "^6")
        .replace("⁹", "^9")
    )
    u = u.lower()
    u = re.sub(r"\s*/\s*", "/", u)
    u = re.sub(r"^x\s+10", "x10", u)
    u = re.sub(r"\s+", "", u)
    return u


def _round_to_spec(val: float | None, decimals: int) -> int | float | None:
    """Round a numeric value cleanly according to the test's canonical precision."""
    if val is None:
        return None
    if decimals == 0:
        return int(round(val))
    return round(val, decimals)


def standardize_test_name(raw_name: str) -> str:
    """
    Map a raw test label (including abbreviations and clinical aliases)
    to one of the 12 canonical test names. Returns cleaned `raw_name` if unknown.
    """
    if not raw_name:
        return ""
    cleaned = _clean_key(raw_name).strip(" *:-")
    if cleaned in ALIAS_LOOKUP:
        return ALIAS_LOOKUP[cleaned]

    # Strip trailing parenthetical qualifiers if the full string wasn't an exact alias
    without_parens = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    if without_parens in ALIAS_LOOKUP:
        return ALIAS_LOOKUP[without_parens]

    return re.sub(r"\s+", " ", raw_name.strip())


def standardize_unit_and_value(
    standard_name: str,
    value: float,
    unit: str,
    ref_low: float | None,
    ref_high: float | None,
) -> tuple[int | float, str, int | float | None, int | float | None]:
    """
    Normalize unit aliases and convert alternate units (`mmol/L` -> `mg/dL`,
    raw `/cmm` -> `x10^3/uL`, `gm/dL` -> `g/dL`, `mm/1hr` -> `mm/hr`) for both
    `value` and `[ref_low, ref_high]`.
    """
    unit_key = _normalize_unit_key(unit)
    spec = CANONICAL_SPECS.get(standard_name)

    if spec is None:
        norm_unit = UNIT_SYNONYMS.get(unit_key, re.sub(r"\s+", " ", unit.strip()) if unit else "")
        return value, norm_unit, ref_low, ref_high

    canonical_unit = spec["unit"]
    decimals = spec["decimals"]

    # Handle raw cell counts in `/cmm` (`1 cmm == 1 uL`) for WBC & Platelets
    if standard_name in ("WBC", "Platelets") and unit_key in RAW_PER_UL_UNITS and value >= 100:
        factor: float | None = 0.001
    else:
        factor = CONVERSION_FACTORS.get((standard_name, unit_key))

    if factor is not None:
        conv_val = _round_to_spec(value * factor, decimals)
        conv_low = _round_to_spec(ref_low * factor, decimals) if ref_low is not None else None
        conv_high = _round_to_spec(ref_high * factor, decimals) if ref_high is not None else None
        return conv_val, canonical_unit, conv_low, conv_high

    std_val = _round_to_spec(value, decimals)
    std_low = _round_to_spec(ref_low, decimals)
    std_high = _round_to_spec(ref_high, decimals)
    return std_val, canonical_unit, std_low, std_high


def compute_flag(
    value: float | None,
    ref_low: float | None,
    ref_high: float | None,
) -> str:
    """Return `'Low'`, `'Normal'`, or `'High'` by comparing `value` against reference bounds."""
    if value is None:
        return "Normal"
    if ref_low is not None and value < ref_low:
        return "Low"
    if ref_high is not None and value > ref_high:
        return "High"
    return "Normal"


def standardize_report(parsed_report: dict[str, Any]) -> dict[str, Any]:
    """
    Apply test-name standardization, unit/value conversion, and abnormality flagging
    to every result row in a parsed PDF report dictionary.
    """
    standardized = dict(parsed_report)
    clean_results = []

    for row in parsed_report.get("results", []):
        raw_name = row.get("raw_test_name", "")
        std_name = standardize_test_name(raw_name)

        std_val, std_unit, std_low, std_high = standardize_unit_and_value(
            standard_name=std_name,
            value=row["value"],
            unit=row.get("unit", ""),
            ref_low=row.get("ref_low"),
            ref_high=row.get("ref_high"),
        )
        flag = compute_flag(std_val, std_low, std_high)

        clean_results.append(
            {
                "raw_test_name": raw_name,
                "standard_name": std_name,
                "value": std_val,
                "unit": std_unit,
                "ref_low": std_low,
                "ref_high": std_high,
                "flag": flag,
            }
        )

    standardized["results"] = clean_results
    return standardized
