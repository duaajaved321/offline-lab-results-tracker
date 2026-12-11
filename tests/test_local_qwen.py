"""Focused checks for optional local Qwen fallback (no model download required)."""
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import parser  # noqa: E402


class LocalQwenTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(parser.local_qwen_enabled())

    def test_enable_flag(self):
        with patch.dict(os.environ, {"ENABLE_LOCAL_QWEN": "1"}, clear=True):
            self.assertTrue(parser.local_qwen_enabled())

    def test_safe_merge(self):
        headers = {"lab_name": "Lab", "full_name": None, "patient_id": "P1",
                   "dob": None, "sex": None, "report_date": None}
        data = {"full_name": "Patient One", "patient_id": "wrong",
                "dob": "1990-01-02", "sex": "female", "report_date": "2026-01-03",
                "results": [
                    {"raw_test_name": "Glucose", "value": 95, "unit": "mg/dL",
                     "ref_low": 70, "ref_high": 100},
                    {"raw_test_name": "NaN", "value": math.nan, "unit": "mg/dL"}]}
        updated, rows, used = parser._merge_qwen_backup(headers, [], data)
        self.assertTrue(used)
        self.assertEqual(updated["patient_id"], "P1")
        self.assertEqual(updated["sex"], "Female")
        self.assertEqual(len(rows), 1)

    def test_does_not_replace_existing_rows(self):
        rows = [{"raw_test_name": "A1C", "value": 5.4, "unit": "%"}]
        updated, merged, used = parser._merge_qwen_backup(
            {"full_name": "Known", "patient_id": None, "dob": None,
             "sex": None, "report_date": None}, rows, {"full_name": "Other"})
        self.assertFalse(used)
        self.assertEqual(updated["full_name"], "Known")
        self.assertEqual(merged, rows)


if __name__ == "__main__":
    unittest.main()
