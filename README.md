# Offline Medical Lab Report Tracker

A **100% offline Python** medical lab report ingestion, standardization, patient entity-resolution, and longitudinal trend-monitoring system. Built with pure `pdfplumber`, `sqlite3`, `scikit-learn`, `pandas`, `matplotlib`, and `streamlit` — zero external cloud APIs and zero custom HTML/CSS/JS.

---

## Key Capabilities

1. **3-Layer Smart PDF Parser (`src/parser.py`)**
   - **Layer 1 (`rules`):** Fast, exact table and regex parsers for known hospital templates (City General, Metro Clinical, Apex Medical).
   - **Layer 2 (`universal`):** Layout-agnostic reader for unseen real-world clinical PDFs — parses flexible Page-1 headers (`Name`, `UHID`/`MR No.`/`Lab Id`, `Age / Sex` formats like `29 Y / F` or `Male / 41 Y 01-Feb-1982`, and `Report Date`/`Approved On`/`Printed On`), dynamically detects column order across multi-page tables while skipping non-result guideline tables, and includes a multi-page borderless fallback that stops before `Interpretation:` / `Limitations:` / `Explanation:-` / `Reference:` commentary.
   - **Layer 3 (`local_llm`):** Optional localhost Ollama backup (`qwen2.5:1.5b` at `http://localhost:11434/api/generate`) invoked **only** if Layer 2 leaves `full_name` missing or extracts `0` test rows. Skips gracefully without errors if Ollama is offline.
2. **Clinical Test & Unit Standardizer (`src/standardizer.py`)**
   - Maps common test aliases (`A1C`, `FBS`, `fasting blood sugar`, `cholesterol`, `direct ldl`, `creatinine, serum`, `Hgb`, `SGPT`, `SGOT`, etc.) to 12 canonical test names while preserving additional real-world analytes.
   - Normalizes unit aliases (`gm/dL` $\rightarrow$ `g/dL`, `mm/1hr` $\rightarrow$ `mm/hr`, `X 10³ / µL` $\rightarrow$ `x10^3/uL`) and converts alternate units (`mmol/L` $\rightarrow$ `mg/dL` for glucose/lipids, raw `/cmm` $\rightarrow$ `x10^3/uL` for WBC/Platelets) across values and reference ranges.
3. **Safe Patient Entity Resolution (`src/matcher.py` & `src/pipeline.py`)**
   - SHA-256 file-hash deduplication skips exact duplicate PDFs automatically.
   - Supports **Rule-Based (Recommended)** and **ML (`LogisticRegression`)** matchers using 5 interpretable pairwise features (`exact_id_match`, `id_conflict`, `dob_match`, `name_similarity` via `difflib.SequenceMatcher`, `sex_match`), routing borderline matches to a human **Review Queue** to keep wrong merges at zero.
4. **Interactive Streamlit Dashboard (`app.py`)**
   - **Upload & Ingest:** Single/multi-PDF upload or batch folder ingestion with parser-layer tracking (`rules`, `universal`, `local_llm`).
   - **Review Queue:** Side-by-side comparison with editable header fields (`full_name`, `patient_id`, `dob`, `sex`, `report_date`) before linking to an existing patient or creating a new patient.
   - **Patient Trends:** Longitudinal Matplotlib charts with shaded green normal reference bands, red abnormal point markers, clinical worsening-trend alerts, and historical tables.

---

## Folder Structure

```text
Final Project/
├── app.py                     # Pure-Python Streamlit dashboard (3 tabs + live DB sidebar)
├── eval.ipynb                 # Reproducible evaluation notebook (extraction, matching, error analysis)
├── requirements.txt           # Offline Python dependencies
├── README.md                  # Project documentation
├── data/
│   ├── ground_truth.json      # Clean ground-truth metadata & 1,224 standardized records
│   ├── lab_tracker.db         # SQLite database (patients, reports, results, review_queue)
│   ├── ml_matcher.pkl         # Trained patient-split LogisticRegression matcher
│   └── synthetic_pdfs/        # 102 multi-layout synthetic PDFs (with 28% realistic noise & 5 duplicates)
├── src/
│   ├── generate_data.py       # Synthetic patient, trend, messiness, and 3-layout PDF generator
│   ├── db.py                  # SQLite schema & context-managed CRUD helpers
│   ├── parser.py              # 3-layer smart PDF parser (rules -> universal -> local_llm)
│   ├── standardizer.py        # Canonical test-name, unit, value & flag standardizer
│   ├── matcher.py             # Rule-Based & ML patient matchers
│   └── pipeline.py            # End-to-end PDF/folder ingestion pipeline
└── tests/
    └── test_step2.py          # Automated extraction & standardization verification suite
```

---

## Offline Setup

1. Install Python dependencies (Python 3.11+):
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. *(Optional — Layer 3 AI Backup only)* To enable local LLM fallback on unusual borderless PDFs where Layer 2 misses the name or rows, run Ollama locally with `qwen2.5:1.5b`:
   ```powershell
   ollama pull qwen2.5:1.5b
   ```
   The tracker runs 100% without Ollama installed or running.

---

## How to Run

- **1. Launch the Streamlit Dashboard:**
  ```powershell
  python -m streamlit run app.py
  ```
- **2. (Optional) Regenerate Synthetic Dataset & Ground Truth:**
  ```powershell
  python src/generate_data.py
  ```
- **3. Run CLI Batch Ingestion into SQLite:**
  ```powershell
  python src/pipeline.py
  ```
- **4. Run Extraction & Standardization Verification:**
  ```powershell
  python tests/test_step2.py
  ```
- **5. Re-execute the Evaluation Notebook:**
  ```powershell
  python -m nbconvert --to notebook --execute --inplace eval.ipynb
  ```

---

## Evaluation Summary (`eval.ipynb`)

- **Extraction & Standardization (102 PDFs / 1,224 Test Rows across Layouts A, B, C):**
  - Header Fields (`Patient ID`, `Patient Name`, `DOB`, `Sex`, `Report Date`): **102/102 (100.0%)**
  - Canonical Test Names, Converted Numeric Values (`mmol/L` $\rightarrow$ `mg/dL`), and Units: **1,224/1,224 (100.0%)**
  - SHA-256 Exact Duplicate Detection: **102/102 (100.0%)** (`5/5` duplicates caught, `0` false duplicates)
- **Patient Matching (Zero-Leakage Split: 15 Train Patients / 10 Held-Out Test Patients):**

| Benchmark | Matcher | Precision | Recall | F1 | Wrong Merges (FP) | Review Queue |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Pairwise (407 pairs)** | Rule-Based | 1.000 | 0.878 | 0.935 | **0** | 9 |
| **Held-Out Pairwise (407 pairs)** | ML (`LogisticRegression`) | 1.000 | 1.000 | 1.000 | **0** | 0 |
| **Sequential Test Stream (37 PDFs)** | Rule-Based | 1.000 | 0.963 | 0.981 | **0** | 1 |
| **Sequential Test Stream (37 PDFs)** | ML (`LogisticRegression`) | 1.000 | 1.000 | 1.000 | **0** | 0 |

- **Key Takeaway:** `MLMatcher` recovers recall on reports with missing MRNs and dropped middle names, while `RuleBasedMatcher` remains safer under single-digit DOB typos and shared-birthday collisions where small-sample ML over-weights `dob_match`.
