# Offline Medical Lab Results Tracker

An offline Python application that turns medical lab-report PDFs into structured records, organizes results by patient, and shows how lab values change over time.

**Built as a final AI/ML internship project.**

## Live demo

Try the hosted Streamlit application: **[Open Offline Medical Lab Results Tracker](https://offline-lab-results-tracker.streamlit.app/)**

The hosted demo runs with the local Qwen inference component disabled because of deployment resource limits. See [Online deployment note](#online-deployment-note) for details.

The system combines PDF parsing, data standardization, patient matching, SQLite storage, and a Streamlit dashboard. It is designed to run locally without sending patient documents to cloud APIs.

> **Project scope:** This is an engineering prototype built and evaluated with synthetic data. It is not a diagnostic tool and is not approved for clinical use.

## At a glance

- **102** synthetic PDF reports
- **1,224** expected lab-result rows
- **3** report layouts in the generated dataset
- **25** synthetic patient profiles
- **3-layer** PDF extraction strategy
- **2** patient-matching approaches: rule-based and Logistic Regression

## The problem

Lab reports often arrive as PDFs, and different laboratories use different layouts, names, and units for the same tests. Manually organizing these reports makes it difficult to maintain a consistent patient history.

This project automates the main steps:

1. Read a lab-report PDF.
2. Extract patient details and test results.
3. Standardize test names and measurement units.
4. Decide whether the report belongs to an existing patient.
5. Save uncertain matches for human review.
6. Store results and display patient trends.

## How it works

### End-to-end workflow

```mermaid
flowchart TD
    A[Upload PDF or select a folder] --> B[Check file hash]
    B -->|Already processed| C[Skip duplicate]
    B -->|New file| D[Extract PDF content]
    D --> E[Standardize test names and units]
    E --> F[Match patient identity]
    F -->|Confident match| G[Save report to SQLite]
    F -->|New patient| H[Create patient and save report]
    F -->|Uncertain match| I[Send to review queue]
    G --> J[View patient history and trends]
    H --> J
    I --> K[Human reviews and resolves]
    K --> J
```

### PDF extraction workflow

The parser uses a layered fallback strategy: deterministic parsing handles known and varied text-based layouts first, and the application includes an LLM-assisted local fallback for cases where those parsers cannot find the patient name or any result rows.

```mermaid
flowchart TD
    A[PDF report] --> B{Known layout?}
    B -->|Yes| C[Layer 1: Template and regex rules]
    B -->|No| D[Layer 2: Universal parser]
    C --> E{Name or result rows missing?}
    D --> E
    E -->|Yes| F[Layer 3: LLM-assisted local Qwen fallback]
    E -->|No| G[Use extracted data]
    F --> H[Validate and send to human review]
    H --> G
    G --> I[Standardized report]
```

- **Layer 1 — Known layouts:** Uses targeted table and regular-expression parsers for the three generated layouts.
- **Layer 2 — Universal extraction:** Looks for patient fields and result tables in other text-based PDF layouts.
- **Layer 3 — LLM-assisted local Qwen fallback:** The application includes Qwen 2.5 1.5B Instruct in GGUF Q4_K_M format as its LLM fallback. The model is downloaded on first local use. It runs locally through `llama-cpp-python` only when the first two layers cannot find a patient name or any result rows. Model weights are not stored in GitHub.

The universal parser is a fallback for varied text-based PDFs, not a guarantee that every external PDF will parse correctly. Scanned image-only PDFs need OCR, which is not currently implemented.

## Key engineering decisions

| Decision | Why I chose it |
|---|---|
| Rules first, LLM last | Known layouts are faster and more predictable to parse with deterministic code. The integrated LLM fallback handles cases the deterministic parsers cannot resolve. |
| Local-first processing | The application can run without cloud APIs and keeps document processing on the local machine. |
| Canonical test names and units | Results from different labs are easier to compare when equivalent tests and units are normalized. |
| Rule-based matching as the default | Patient identity errors can mix records between people. Transparent rules are easier to inspect and keep conservative guardrails. |
| Human review queue | Ambiguous patient matches should be checked by a person instead of being silently merged. |
| SQLite | A lightweight relational database is sufficient for this local prototype and avoids a separate database server. |
| Synthetic data and ground truth | I can test extraction and matching against known expected values without publishing real patient information. |

## Patient matching

The application includes two approaches:

**1. Rule-based matching (recommended default)**

Uses patient ID, date of birth, name similarity, and sex to classify a candidate as:

- `auto_match` — link to an existing patient.
- `review` — ask a person to verify the match.
- `new_patient` — create a separate patient record.

**2. Logistic Regression matcher (experimental)**

A scikit-learn Logistic Regression model uses five pairwise features:

- Exact patient ID match
- Patient ID conflict
- Date-of-birth match
- Name similarity
- Sex match

The model uses two probability thresholds to separate automatic matches, review cases, and new patients.

### Matching decision flow

```mermaid
flowchart TD
    A[Incoming report] --> B[Compare with existing patients]
    B --> C[Calculate identity features]
    C --> D{Matcher decision}
    D -->|Auto match| E[Link to candidate patient]
    D -->|Review| F[Human verification]
    D -->|New patient| G[Create a separate patient]
    F --> H[Link to existing patient or create new patient]
```

**Important evaluation finding:** The ML model performed well on the generated benchmark, but the notebook also exposes cases where it makes unsafe decisions. In particular, it can over-rely on matching date of birth and sex when patients share a birthday. It can also be less tolerant of a date-of-birth typo even when the ID and name match.

For that reason, the rule-based matcher remains the default. The ML results are experimental and should not be interpreted as evidence that the model is safe for real patient identity decisions.

## Data standardization and storage

The standardization module:

- Maps common lab-test aliases to canonical names.
- Normalizes unit labels.
- Converts supported units for selected tests, including glucose and lipid measurements.
- Standardizes numeric values and reference ranges.
- Preserves additional analytes that are not in the canonical alias list.

SQLite stores the application data in four main tables:

| Table | What it stores |
|---|---|
| `patients` | Patient details |
| `reports` | Report metadata and file hashes |
| `results` | Individual lab measurements |
| `review_queue` | Reports waiting for identity verification |

## Dashboard

The Streamlit application has three main areas:

1. **Upload & Ingest:** Upload one or more PDFs or process a local folder. View ingestion counts, parser layers, duplicates, and errors.
2. **Review Queue:** Inspect extracted patient details, edit fields, and decide whether to link a report to an existing patient or create a new patient.
3. **Patient Trends:** View historical lab results, reference ranges, flags, and trend charts.

Trend indicators are simple reference-range and direction-of-change heuristics. They are not clinical deterioration predictions or medical advice.

## Evaluation

The notebook `eval.ipynb` evaluates extraction, standardization, duplicate detection, and patient matching using the generated dataset and its ground-truth file.

### Extraction and standardization

| Evaluation | Result |
|---|---:|
| Patient/header fields | 102 / 102 (100%) |
| Standardized lab-result rows | 1,224 / 1,224 (100%) |
| Exact duplicate PDFs detected | 5 / 5 |
| False duplicate detections in this dataset | 0 |

### Patient matching

The evaluation splits the 25 synthetic patients into 15 training patients and 10 held-out patients. The pairwise benchmark contains 407 pairs. The sequential test stream contains 37 PDFs.

| Benchmark | Matcher | Precision | Recall | F1 | Wrong merges in test |
|---|---|---:|---:|---:|---:|
| Held-out pairwise (407 pairs) | Rule-based | 1.000 | 0.878 | 0.935 | 0 |
| Held-out pairwise (407 pairs) | Logistic Regression | 1.000 | 1.000 | 1.000 | 0 |
| Sequential test stream (37 PDFs) | Rule-based | 1.000 | 0.963 | 0.981 | 0 |
| Sequential test stream (37 PDFs) | Logistic Regression | 1.000 | 1.000 | 1.000 | 0 |

**How to read these results:** They describe performance on this synthetic dataset only. They do not establish real-world accuracy. The notebook includes error analysis and deliberately constructed edge cases that reveal weaknesses not captured by the headline metrics.

## Tech stack

- **Language:** Python
- **PDF processing:** pdfplumber
- **Data processing:** pandas, NumPy
- **Machine learning:** scikit-learn (Logistic Regression)
- **Database:** SQLite
- **Dashboard and charts:** Streamlit, Matplotlib
- **LLM-assisted local fallback:** Qwen 2.5 1.5B Instruct GGUF (Q4_K_M) with llama.cpp
- **Evaluation:** Jupyter Notebook

## Project structure

```text
offline-lab-results-tracker/
├── app.py                  # Streamlit dashboard
├── eval.ipynb              # Evaluation and error analysis
├── requirements.txt        # Core Python dependencies
├── requirements-local-llm.txt # Local LLM runtime dependencies
├── data/
│   ├── ground_truth.json   # Expected values for synthetic data
│   └── synthetic_pdfs/     # Generated PDF reports
├── src/
│   ├── generate_data.py    # Synthetic dataset generator
│   ├── db.py               # SQLite schema and database helpers
│   ├── parser.py           # Rule, universal, and LLM-assisted Qwen parser
│   ├── local_qwen.py       # Local GGUF runtime for the LLM fallback
│   └── download_qwen.py    # Download model to local cache
│   ├── standardizer.py     # Test and unit standardization
│   ├── matcher.py          # Rule-based and ML patient matching
│   └── pipeline.py         # End-to-end ingestion pipeline
└── tests/
    └── test_step2.py       # Extraction and standardization checks
```

## Run locally

### 1. Get the project

```bash
git clone https://github.com/duaajaved321/offline-lab-results-tracker.git
cd offline-lab-results-tracker
```

### 2. Install dependencies

Use Python 3.11 or newer.

```bash
python -m pip install -r requirements.txt
```

### 3. Start the dashboard

```bash
python -m streamlit run app.py
```

### 4. Run the integrated local LLM fallback

The application includes an LLM-assisted fallback. The hosted deployment keeps LLM inference disabled because of its resource requirements; to run this component locally, install its runtime dependencies:

```bash
python -m pip install -r requirements-local-llm.txt
```

Enable the fallback before starting Streamlit.

**Windows PowerShell**
```powershell
$env:ENABLE_LOCAL_QWEN="1"
python -m streamlit run app.py
```

**macOS / Linux**
```bash
ENABLE_LOCAL_QWEN=1 python -m streamlit run app.py
```

The Q4_K_M model file is approximately 1.12 GB. It is downloaded from the official [Qwen GGUF repository](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) into the Hugging Face cache, not committed to this repository. To download it before starting the app:

```bash
python src/download_qwen.py
```

The model loads when the parser needs the LLM fallback. `ENABLE_LOCAL_QWEN=1` activates local inference; this setting controls whether the LLM runs in the current environment, rather than whether the application includes the LLM component. Any report using model-generated data is marked low-confidence and sent to the human review queue.
### 5. Optional: regenerate the synthetic dataset

```bash
python src/generate_data.py
```

### 6. Run the verification script

```bash
python tests/test_step2.py
```

### 7. Re-run the evaluation notebook

Open `eval.ipynb` in Jupyter and run its cells from top to bottom. The notebook expects the generated PDFs and `data/ground_truth.json` to be available.

## Online deployment note

The Streamlit Community Cloud demo runs with `ENABLE_LOCAL_QWEN=0` (the default). The quantized model is intentionally disabled in the hosted demo because its approximately 1.12 GB model file, inference runtime, and application memory can exceed available resources or make startup unreliable. The dashboard, deterministic PDF parsers, database workflow, and review queue remain available online.

The LLM component is part of the application, but hosted inference is disabled because the deployment environment does not provide sufficient resources for the approximately 1.12 GB model, its inference runtime, and the associated memory requirements. Run the application locally and follow the setup above to use the integrated LLM fallback. This is a deployment-resource limitation, not an optional or missing application feature.

## Current limitations and next steps

- The evaluation data is synthetic and uses three generated report layouts.
- Scanned image-only PDFs are not supported yet; an OCR stage is a future improvement.
- Patient matching needs broader, externally validated data and more identity-collision tests before real-world use.
- The ML matcher is experimental; the rule-based matcher remains the default.
- Database operations and review resolution need stronger transaction boundaries and failure-handling tests.
- The application has not been validated for clinical use, regulatory compliance, or production security.

## What this project demonstrates

- Building an end-to-end Python data application.
- Designing a multi-stage document extraction pipeline.
- Applying data cleaning, standardization, and unit conversion.
- Comparing rule-based logic with a classical machine-learning model.
- Designing a human-in-the-loop workflow for uncertain predictions.
- Persisting structured data with SQLite.
- Evaluating a system with ground truth, metrics, and failure analysis.

---

**Author:** [Dua Javed](https://github.com/duaajaved321)

