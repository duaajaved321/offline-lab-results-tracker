"""
Offline Medical Lab Report Tracker — Streamlit Dashboard (`app.py`)
===================================================================
Local-first Python UI built with Streamlit, Matplotlib, and Pandas.
The optional quantized Qwen fallback runs locally and is disabled by default.

Features:
- Sidebar: Live SQLite database statistics (Total Patients, Total Reports, Pending Reviews)
- Tab 1 (Upload & Ingest): PDF upload or local folder ingestion with matcher mode
  toggle (`Rule-Based (Recommended)` or `ML`) and 3-layer parser summary
  (`rules`, `universal`, `local_qwen`)
- Tab 2 (Review Queue): Editable `st.text_input` header fields (`full_name`,
  `patient_id`, `dob`, `sex`, `report_date`) side-by-side with the candidate patient
  before linking to an existing patient or creating a new patient
- Tab 3 (Patient Trends): Longitudinal test trend chart (shaded green normal band +
  red abnormal markers), clinical trend alerts, and full history table
"""

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import pandas as pd
import streamlit as st

# Add `src/` to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import db  # noqa: E402
import matcher  # noqa: E402
import parser  # noqa: E402
import pipeline  # noqa: E402
import standardizer  # noqa: E402

DB_PATH = db.DEFAULT_DB_PATH
CANONICAL_TESTS = list(standardizer.CANONICAL_SPECS.keys())


# ---------------------------------------------------------------------------
# Helper Functions (Review Resolution & Clinical Trend Analysis)
# ---------------------------------------------------------------------------


def format_number(val: float | int | None, unit: str = "") -> str:
    """Format a lab value or reference bound cleanly based on integer vs decimal precision."""
    if val is None:
        return "N/A"
    num = float(val)
    text = f"{int(round(num))}" if num.is_integer() else f"{num:g}"
    return f"{text} {unit}".strip()


def explain_review_reason(
    extracted: dict[str, Any],
    candidate: dict[str, Any] | None,
) -> str:
    """Build a clear, plain-English explanation of why a report was routed to review."""
    reasons: list[str] = []

    if extracted.get("low_confidence"):
        reasons.append("Missing patient name or test rows (low-confidence extraction)")

    if not extracted.get("patient_id"):
        reasons.append("Missing Patient ID / MRN on incoming report")

    if candidate is not None:
        feat = matcher.compute_pair_features(extracted, candidate)
        if feat["id_conflict"] == 1.0:
            reasons.append("Conflicting external Patient IDs despite matching demographics")
        if feat["dob_match"] == 0.0:
            reasons.append("Date of Birth differs from candidate patient")
        if feat["name_similarity"] < 0.85:
            reasons.append(
                f"Partial name similarity ({feat['name_similarity']:.0%}) — e.g. dropped middle name, swapped order, or typo"
            )
    else:
        reasons.append("No high-confidence candidate patient found")

    return "; ".join(reasons) if reasons else "Borderline matcher confidence score"


def _clean_edited_field(val: str | None) -> str | None:
    """Return stripped text input value, or None if blank."""
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


def resolve_review_link_existing(
    queue_item: dict[str, Any],
    target_patient_id: str,
    edited_fields: dict[str, str | None],
) -> None:
    """Link a pending review-queue report to an existing patient using edited report metadata."""
    extracted = json.loads(queue_item["extracted_json"])
    file_hash = queue_item["file_hash"]

    edited_rep_date = _clean_edited_field(edited_fields.get("report_date"))
    norm_rep_date = parser.normalize_date(edited_rep_date) or edited_rep_date or extracted.get("report_date")

    if not db.file_hash_exists(file_hash, include_review_queue=False, db_path=DB_PATH):
        db.insert_report(
            patient_id=target_patient_id,
            report_date=norm_rep_date,
            lab_name=extracted.get("lab_name"),
            file_name=extracted.get("file_name") or queue_item["file_name"],
            file_hash=file_hash,
            layout_type=extracted.get("layout_type") or "universal",
            results=extracted.get("results", []),
            db_path=DB_PATH,
        )

    db.update_review_status(queue_item["queue_id"], "resolved", db_path=DB_PATH)


def resolve_review_create_new(
    queue_item: dict[str, Any],
    edited_fields: dict[str, str | None],
) -> str:
    """Create a new patient record using the reviewer's edited fields and mark the item resolved."""
    extracted = json.loads(queue_item["extracted_json"])
    file_hash = queue_item["file_hash"]

    existing_patients = db.get_all_patients(DB_PATH)
    existing_ids = {p["patient_id"] for p in existing_patients}

    edited_pid = _clean_edited_field(edited_fields.get("patient_id"))
    if edited_pid and edited_pid not in existing_ids:
        new_pid = edited_pid
    else:
        idx = 1
        while f"AUTO-{idx:04d}" in existing_ids:
            idx += 1
        new_pid = f"AUTO-{idx:04d}"

    edited_name = _clean_edited_field(edited_fields.get("full_name")) or "Unknown Patient"
    edited_dob_raw = _clean_edited_field(edited_fields.get("dob"))
    edited_dob = parser.normalize_date(edited_dob_raw) or edited_dob_raw
    edited_sex = _clean_edited_field(edited_fields.get("sex"))
    edited_rep_date_raw = _clean_edited_field(edited_fields.get("report_date"))
    edited_rep_date = parser.normalize_date(edited_rep_date_raw) or edited_rep_date_raw

    db.insert_patient(
        patient_id=new_pid,
        full_name=edited_name,
        dob=edited_dob,
        sex=edited_sex,
        db_path=DB_PATH,
    )

    if not db.file_hash_exists(file_hash, include_review_queue=False, db_path=DB_PATH):
        db.insert_report(
            patient_id=new_pid,
            report_date=edited_rep_date,
            lab_name=extracted.get("lab_name"),
            file_name=extracted.get("file_name") or queue_item["file_name"],
            file_hash=file_hash,
            layout_type=extracted.get("layout_type") or "universal",
            results=extracted.get("results", []),
            db_path=DB_PATH,
        )

    db.update_review_status(queue_item["queue_id"], "resolved", db_path=DB_PATH)
    return new_pid


def _normalized_deviation(val: float, ref_low: float | None, ref_high: float | None) -> float:
    """
    Compute distance from the midpoint of `[ref_low, ref_high]` scaled by half-range.
    Values <= 1.0 are inside the normal range; values > 1.0 are abnormal.
    """
    if ref_low is None or ref_high is None or ref_high <= ref_low:
        return 0.0
    mid = 0.5 * (ref_low + ref_high)
    half_span = 0.5 * (ref_high - ref_low)
    return abs(val - mid) / half_span


def evaluate_trend_alert(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """
    Inspect chronological test readings and return `(alert_level, message)` where
    `alert_level` is `'error'`, `'warning'`, or `'success'`.
    """
    latest = rows[-1]
    val = float(latest["value"])
    unit = latest["unit"] or ""
    low = latest["ref_low"]
    high = latest["ref_high"]
    flag = latest["flag"]

    deviations = [_normalized_deviation(float(r["value"]), r["ref_low"], r["ref_high"]) for r in rows]

    worsening = False
    if len(rows) >= 3:
        same_side = (
            (float(rows[-3]["value"]) <= float(rows[-2]["value"]) <= float(rows[-1]["value"]))
            or (float(rows[-3]["value"]) >= float(rows[-2]["value"]) >= float(rows[-1]["value"]))
        )
        if same_side and (deviations[-3] < deviations[-2] < deviations[-1]) and deviations[-1] >= 0.80:
            worsening = True
    elif len(rows) == 2:
        if deviations[-2] < deviations[-1] and flag != "Normal":
            worsening = True

    if len(rows) >= 2 and rows[-2]["flag"] == flag and flag != "Normal":
        if deviations[-1] > deviations[-2]:
            worsening = True

    val_str = format_number(val, unit)
    range_str = (
        f"{format_number(low)} - {format_number(high, unit)}"
        if (low is not None and high is not None)
        else "N/A"
    )

    if flag != "Normal" and worsening:
        prev_str = format_number(rows[-2]["value"], unit)
        return (
            "error",
            f"Trend Alert — Abnormal & Worsening: Latest reading is {flag} ({val_str}; "
            f"reference {range_str}) and has moved further away from normal compared to "
            f"prior visit ({prev_str}).",
        )

    if flag != "Normal":
        if len(rows) >= 2 and deviations[-1] < deviations[-2]:
            prev_str = format_number(rows[-2]["value"], unit)
            return (
                "warning",
                f"Abnormal Latest Reading (Improving): Latest value is still {flag} ({val_str}; "
                f"reference {range_str}), though moving closer to normal from {prev_str}.",
            )
        return (
            "warning",
            f"Abnormal Latest Reading: Latest value is {flag} ({val_str}; reference {range_str}).",
        )

    if worsening:
        prev_str = format_number(rows[-2]["value"], unit)
        return (
            "warning",
            f"Trend Watch — Worsening Drift: Latest reading ({val_str}) is still within "
            f"reference range ({range_str}), but recent readings ({prev_str} -> {val_str}) "
            f"are moving steadily toward the abnormal boundary.",
        )

    return (
        "success",
        f"Normal & Stable: Latest reading ({val_str}) is within the normal reference range "
        f"({range_str}) with no worsening trend.",
    )


def build_trend_figure(
    patient_name: str,
    test_name: str,
    rows: list[dict[str, Any]],
) -> Figure:
    """Render a thread-safe Matplotlib trend plot with shaded normal band and labeled markers."""
    dates = [r["report_date"] or f"Visit {i + 1}" for i, r in enumerate(rows)]
    values = [float(r["value"]) for r in rows]
    flags = [r["flag"] for r in rows]
    unit = rows[-1]["unit"] or ""
    ref_low = rows[-1]["ref_low"]
    ref_high = rows[-1]["ref_high"]

    fig = Figure(figsize=(8.5, 4.0))
    ax = fig.subplots()
    x_positions = list(range(len(rows)))

    # Shaded green band for normal reference range
    if ref_low is not None and ref_high is not None:
        ax.axhspan(
            float(ref_low),
            float(ref_high),
            color="#2ca02c",
            alpha=0.15,
            label=f"Normal Range ({format_number(ref_low)} - {format_number(ref_high, unit)})",
        )
        ax.axhline(float(ref_low), color="#2ca02c", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.axhline(float(ref_high), color="#2ca02c", linestyle="--", linewidth=0.8, alpha=0.5)

    # Line connecting results chronologically
    ax.plot(x_positions, values, color="#3b6998", linewidth=2.0, zorder=2, label=test_name)

    normal_x = [x for x, f in zip(x_positions, flags) if f == "Normal"]
    normal_y = [v for v, f in zip(values, flags) if f == "Normal"]
    abn_x = [x for x, f in zip(x_positions, flags) if f != "Normal"]
    abn_y = [v for v, f in zip(values, flags) if f != "Normal"]

    if normal_x:
        ax.scatter(normal_x, normal_y, color="#1f77b4", s=65, zorder=3, label="Normal Reading")
    if abn_x:
        ax.scatter(abn_x, abn_y, color="#d62728", s=75, zorder=4, label="Abnormal (Low/High)")

    all_y = list(values)
    if ref_low is not None and ref_high is not None:
        all_y.extend([float(ref_low), float(ref_high)])
    y_min, y_max = min(all_y), max(all_y)
    pad = max((y_max - y_min) * 0.22, 0.5)
    ax.set_ylim(y_min - pad * 0.6, y_max + pad)

    for x, val, flag in zip(x_positions, values, flags):
        label_color = "#b01c1c" if flag != "Normal" else "#1a3d5c"
        ax.annotate(
            format_number(val),
            (x, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=label_color,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(dates, rotation=20 if len(dates) > 4 else 0)
    ax.set_xlabel("Report Date")
    ax.set_ylabel(f"{test_name} ({unit})" if unit else test_name)
    ax.set_title(f"{test_name} Over Time — {patient_name}")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------


def render_ingest_summary(summary: dict[str, Any]) -> None:
    """Display clear metric cards, parser-layer breakdown, and per-file ingestion log."""
    st.subheader("Last Ingestion Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reports Ingested", summary["ingested"])
    c2.metric("Duplicates Skipped", summary["skipped_duplicates"])
    c3.metric("Sent to Review Queue", summary["sent_to_review"])
    c4.metric("Errors", summary["errors"])

    layers = summary.get("parser_layers", {"rules": 0, "universal": 0, "local_qwen": 0})
    st.info(
        f"**Parser Layers Executed:** "
        f"`rules` (Layer 1): **{layers.get('rules', 0)}** | "
        f"`universal` (Layer 2): **{layers.get('universal', 0)}** | "
        f"`local_qwen` (Layer 3, optional local Qwen): **{layers.get('local_qwen', 0)}**"
    )

    if summary["errors"] > 0:
        st.error(f"Encountered {summary['errors']} error(s) during ingestion.")
    elif summary["sent_to_review"] > 0:
        st.warning(
            f"Ingested {summary['ingested']} report(s), skipped {summary['skipped_duplicates']} "
            f"duplicate(s), and routed {summary['sent_to_review']} borderline report(s) to the Review Queue."
        )
    else:
        st.success(
            f"Ingested {summary['ingested']} report(s) and skipped "
            f"{summary['skipped_duplicates']} exact duplicate(s) with 0 errors."
        )

    details = summary.get("details", [])
    if details:
        with st.expander(f"View Per-File Ingestion Log ({len(details)} file(s))"):
            log_df = pd.DataFrame(
                [
                    {
                        "File Name": d.get("file_name"),
                        "Status": d.get("status"),
                        "Parser Layer": d.get("parser_layer") or "—",
                        "Decision": d.get("decision"),
                        "Patient ID": d.get("patient_id") or "—",
                        "Match Score": f"{d['score']:.3f}" if d.get("score") is not None else "—",
                    }
                    for d in details
                ]
            )
            st.dataframe(log_df, width="stretch", hide_index=True)


def render_tab_upload() -> None:
    """Tab 1 — Upload PDF files or batch-ingest a local folder."""
    st.header("Upload & Ingest Lab Reports")
    st.write(
        "Ingest clinical lab PDFs completely offline through our **3-layer smart parser** "
        "(`rules` -> `universal` layout-agnostic reader -> optional local Qwen fallback). "
        "Exact duplicates are skipped via SHA-256 hashing, and ambiguous matches go to the Review Queue."
    )

    mode_choice = st.radio(
        "Patient Matcher Mode",
        options=["Rule-Based (Recommended)", "ML"],
        index=0,
        horizontal=True,
        help="Rule-Based uses deterministic clinical guardrails; ML uses a trained LogisticRegression model.",
    )
    matcher_mode = "rules" if mode_choice.startswith("Rule-Based") else "ml"

    st.divider()
    col_upload, col_folder = st.columns(2)

    # Option A: File Uploader
    with col_upload:
        with st.container(border=True):
            st.subheader("Option A: Upload PDF File(s)")
            uploaded_files = st.file_uploader(
                "Choose one or more PDF lab reports",
                type=["pdf"],
                accept_multiple_files=True,
            )
            if st.button("Ingest Uploaded PDF(s)", type="primary", disabled=not uploaded_files):
                agg_summary: dict[str, Any] = {
                    "matcher_mode": matcher_mode,
                    "total_files": len(uploaded_files),
                    "ingested": 0,
                    "skipped_duplicates": 0,
                    "sent_to_review": 0,
                    "errors": 0,
                    "parser_layers": {"rules": 0, "universal": 0, "local_qwen": 0},
                    "details": [],
                }
                with st.spinner(f"Ingesting {len(uploaded_files)} uploaded PDF(s)..."):
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_root = Path(tmp_dir)
                        for up_file in uploaded_files:
                            safe_name = Path(up_file.name).name
                            temp_pdf = tmp_root / safe_name
                            temp_pdf.write_bytes(up_file.getvalue())

                            res = pipeline.ingest_pdf(
                                temp_pdf,
                                matcher_mode=matcher_mode,
                                db_path=DB_PATH,
                            )
                            agg_summary["ingested"] += res["ingested"]
                            agg_summary["skipped_duplicates"] += res["skipped_duplicates"]
                            agg_summary["sent_to_review"] += res["sent_to_review"]
                            agg_summary["errors"] += res["errors"]
                            layer = res.get("parser_layer")
                            if layer in agg_summary["parser_layers"]:
                                agg_summary["parser_layers"][layer] += 1
                            agg_summary["details"].append(res)

                st.session_state["last_ingest_summary"] = agg_summary

    # Option B: Local Folder Batch Ingestion
    with col_folder:
        with st.container(border=True):
            st.subheader("Option B: Ingest Local Folder")
            folder_input = st.text_input(
                "Local PDF folder path",
                value="data/synthetic_pdfs/",
            )
            if st.button("Ingest Folder"):
                raw_path = Path(folder_input.strip())
                target_folder = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)

                if not target_folder.exists() or not target_folder.is_dir():
                    st.error(f"Folder not found: {target_folder}")
                else:
                    with st.spinner(f"Ingesting PDFs from {target_folder}..."):
                        folder_summary = pipeline.ingest_folder(
                            target_folder,
                            matcher_mode=matcher_mode,
                            db_path=DB_PATH,
                        )
                    st.session_state["last_ingest_summary"] = folder_summary

    if "last_ingest_summary" in st.session_state:
        st.divider()
        render_ingest_summary(st.session_state["last_ingest_summary"])


def render_tab_review() -> None:
    """Tab 2 — Human-in-the-loop Review Queue with editable header fields."""
    st.header("Patient Match Review Queue")
    pending_items = db.get_review_queue(status="pending", db_path=DB_PATH)

    if not pending_items:
        st.success("No pending reports in the Review Queue. All ingested reports are resolved!")
        return

    st.info(
        f"There are **{len(pending_items)}** pending report(s) awaiting verification. "
        f"You can edit any extracted header fields below before linking to the candidate patient or creating a new patient."
    )

    for item in pending_items:
        queue_id = item["queue_id"]
        extracted = json.loads(item["extracted_json"])
        cand_id = item["candidate_patient_id"]
        candidate = db.get_patient(cand_id, db_path=DB_PATH) if cand_id else None
        score = item["match_score"]
        reason_text = explain_review_reason(extracted, candidate)
        layer_used = extracted.get("parser_layer", "rules")

        with st.container(border=True):
            score_display = f"{score:.3f}" if score is not None else "N/A"
            st.subheader(
                f"Queue #{queue_id} — `{item['file_name']}` "
                f"(Match Score: {score_display} | Parser Layer: `{layer_used}`)"
            )
            st.caption(f"Reason flagged: {reason_text}")

            col_inc, col_cand = st.columns(2)

            with col_inc:
                st.markdown("**Incoming PDF Report (Editable Fields)**")
                ed_name = st.text_input(
                    "Full Name",
                    value=extracted.get("full_name") or "",
                    key=f"ed_name_{queue_id}",
                )
                ed_pid = st.text_input(
                    "Patient ID / MRN",
                    value=extracted.get("patient_id") or "",
                    key=f"ed_pid_{queue_id}",
                )
                ed_dob = st.text_input(
                    "Date of Birth (YYYY-MM-DD)",
                    value=extracted.get("dob") or "",
                    key=f"ed_dob_{queue_id}",
                )
                ed_sex = st.text_input(
                    "Sex",
                    value=extracted.get("sex") or "",
                    key=f"ed_sex_{queue_id}",
                )
                ed_rep_date = st.text_input(
                    "Report Date (YYYY-MM-DD)",
                    value=extracted.get("report_date") or "",
                    key=f"ed_rdate_{queue_id}",
                )
                st.caption(f"Lab Name: {extracted.get('lab_name') or 'Unknown'}")

            with col_cand:
                st.markdown("**Candidate Existing Patient (Database)**")
                if candidate is not None:
                    st.write(f"- **Full Name:** {candidate['full_name']}")
                    st.write(f"- **Patient ID:** {candidate['patient_id']}")
                    st.write(f"- **Date of Birth:** {candidate['dob'] or 'N/A'}")
                    st.write(f"- **Sex:** {candidate['sex'] or 'N/A'}")
                else:
                    st.write("No existing candidate patient matched in database.")

            edited_fields = {
                "full_name": ed_name,
                "patient_id": ed_pid,
                "dob": ed_dob,
                "sex": ed_sex,
                "report_date": ed_rep_date,
            }

            results_preview = extracted.get("results", [])
            if results_preview:
                with st.expander(f"Preview Standardized Lab Results ({len(results_preview)} tests)"):
                    preview_df = pd.DataFrame(
                        [
                            {
                                "Test": r.get("standard_name"),
                                "Raw Label": r.get("raw_test_name"),
                                "Value": r.get("value"),
                                "Unit": r.get("unit"),
                                "Ref Range": f"{format_number(r.get('ref_low'))} - {format_number(r.get('ref_high'))}",
                                "Flag": r.get("flag"),
                            }
                            for r in results_preview
                        ]
                    )
                    st.dataframe(preview_df, width="stretch", hide_index=True)

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                link_label = (
                    f"Link to Existing Patient ({candidate['patient_id']})"
                    if candidate is not None
                    else "Link to Existing Patient (Unavailable)"
                )
                if st.button(
                    link_label,
                    key=f"link_btn_{queue_id}",
                    type="primary",
                    disabled=(candidate is None),
                    width="stretch",
                ):
                    resolve_review_link_existing(item, candidate["patient_id"], edited_fields)
                    st.rerun()

            with btn_col2:
                if st.button(
                    "Create New Patient",
                    key=f"create_btn_{queue_id}",
                    width="stretch",
                ):
                    resolve_review_create_new(item, edited_fields)
                    st.rerun()


def render_tab_trends() -> None:
    """Tab 3 — Longitudinal patient test trends, alerts, chart, and history table."""
    st.header("Patient Longitudinal Lab Trends")
    patients = db.get_all_patients(DB_PATH)

    if not patients:
        st.info("No patients stored yet. Go to **Upload & Ingest** to ingest PDF lab reports first.")
        return

    patient_labels = {
        f"{p['full_name']} ({p['patient_id']} | DOB: {p['dob'] or 'N/A'})": p for p in patients
    }

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        chosen_label = st.selectbox("Select Patient", options=list(patient_labels.keys()))
    selected_patient = patient_labels[chosen_label]

    all_patient_rows = db.get_patient_results(selected_patient["patient_id"], db_path=DB_PATH)
    present_tests = {r["standard_name"] for r in all_patient_rows}
    ordered_tests = [t for t in CANONICAL_TESTS if t in present_tests]
    for extra in sorted(present_tests - set(ordered_tests)):
        ordered_tests.append(extra)

    if not ordered_tests:
        st.warning("No lab test results found for the selected patient.")
        return

    default_test_idx = ordered_tests.index("HbA1c") if "HbA1c" in ordered_tests else 0
    with sel_col2:
        selected_test = st.selectbox(
            "Select Standardized Lab Test",
            options=ordered_tests,
            index=default_test_idx,
        )

    history = db.get_patient_results(
        selected_patient["patient_id"],
        standard_name=selected_test,
        db_path=DB_PATH,
    )

    if not history:
        st.info(f"No stored records for {selected_test}.")
        return

    latest = history[-1]
    unit = latest["unit"] or ""
    ref_range_str = (
        f"{format_number(latest['ref_low'])} - {format_number(latest['ref_high'], unit)}"
        if (latest["ref_low"] is not None and latest["ref_high"] is not None)
        else "N/A"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest Value", format_number(latest["value"], unit))
    m2.metric("Reference Range", ref_range_str)
    m3.metric("Latest Status", latest["flag"])
    m4.metric("Stored Visits", len(history))

    alert_level, alert_msg = evaluate_trend_alert(history)
    if alert_level == "error":
        st.error(alert_msg)
    elif alert_level == "warning":
        st.warning(alert_msg)
    else:
        st.success(alert_msg)

    fig = build_trend_figure(selected_patient["full_name"], selected_test, history)
    st.pyplot(fig)

    st.subheader(f"Stored `{selected_test}` History — {selected_patient['full_name']}")
    table_df = pd.DataFrame(
        [
            {
                "report_date": r["report_date"],
                "lab_name": r["lab_name"],
                "value": float(r["value"]) if not float(r["value"]).is_integer() else int(round(r["value"])),
                "unit": r["unit"],
                "ref_range": (
                    f"{format_number(r['ref_low'])} - {format_number(r['ref_high'])}"
                    if (r["ref_low"] is not None and r["ref_high"] is not None)
                    else "N/A"
                ),
                "flag": r["flag"],
            }
            for r in history
        ]
    )
    st.dataframe(table_df, width="stretch", hide_index=True)


def render_sidebar() -> None:
    """Render sidebar database statistics after main tab actions so counts stay live."""
    patients_count = len(db.get_all_patients(DB_PATH))
    reports_count = len(db.get_all_reports(DB_PATH))
    pending_count = len(db.get_review_queue(status="pending", db_path=DB_PATH))

    with st.sidebar:
        st.title("Lab Report Tracker")
        st.caption("100% Offline 3-Layer Clinical PDF Pipeline")
        st.divider()

        st.subheader("Database Summary")
        st.metric("Total Patients", patients_count)
        st.metric("Total Reports", reports_count)
        st.metric("Pending Reviews", pending_count)

        st.divider()
        with st.expander("Database Maintenance"):
            st.caption("Clear all ingested rows to test re-ingesting from scratch.")
            if st.button("Reset Database", width="stretch"):
                with db.get_connection(DB_PATH) as conn:
                    conn.executescript(
                        "DELETE FROM results; DELETE FROM reports; "
                        "DELETE FROM review_queue; DELETE FROM patients;"
                    )
                st.session_state.pop("last_ingest_summary", None)
                st.rerun()


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Offline Medical Lab Report Tracker",
        layout="wide",
    )
    db.init_db(DB_PATH)

    st.title("Offline Medical Lab Report Tracker")
    st.caption(
        "3-Layer Smart PDF Extraction, Test/Unit Standardization, Safe Patient Entity Resolution, and Longitudinal Trend Monitoring."
    )

    tab_upload, tab_review, tab_trends = st.tabs(
        [
            "1. Upload & Ingest",
            "2. Review Queue",
            "3. Patient Trends",
        ]
    )

    with tab_upload:
        render_tab_upload()

    with tab_review:
        render_tab_review()

    with tab_trends:
        render_tab_trends()

    render_sidebar()


if __name__ == "__main__":
    main()
