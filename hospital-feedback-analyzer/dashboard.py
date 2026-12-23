"""Hospital Feedback Analyser — SQLite-backed Streamlit Web Application.

Preserves all existing classification logic from `analyzer.py`, `preprocess.py`,
`keywords.py`, and `report.py`, while adding permanent SQLite storage, privacy
masking, honest unclassified handling, and 6 presentation-ready pages.

Run with:
    streamlit run test.py
"""

from __future__ import annotations

import html
import warnings
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import database as db
from analyzer import HospitalFeedbackAnalyzer
from keywords import extract_top_keywords
from pdf_report import (
    CORE_DEPARTMENTS,
    build_core_department_summary,
    generate_pdf_report,
    map_to_core_departments,
)
from report import build_report, report_to_markdown

# ---------------------------------------------------------------------------
# Theme Constants (Professional Hospital Blue, White & Light Grey)
# ---------------------------------------------------------------------------
PRIMARY_BLUE = "#1d4ed8"
ACCENT_BLUE = "#2563eb"
SENTIMENT_COLORS = {
    "Positive": "#16a34a",
    "Neutral": "#d97706",
    "Negative": "#dc2626",
}
SENTIMENT_BG = {
    "Positive": "#f0fdf4",
    "Neutral": "#fffbeb",
    "Negative": "#fef2f2",
}

NAV_PAGES = [
    "📝 Patient Feedback",
    "📊 Dashboard",
    "🗂️ Feedback Records",
    "🏥 Department Analysis",
    "📄 Reports & Downloads",
    "ℹ️ About Project",
]


# ---------------------------------------------------------------------------
# Styling (Responsive Card-Based Hospital Blue / White / Light Grey Theme)
# ---------------------------------------------------------------------------
def inject_styles() -> None:
    """Apply clean, responsive hospital-themed CSS across desktop and mobile."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }
        .stApp {
            background-color: #f4f6f9;
            color: #0f2942;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        [data-testid="stSidebar"] * {
            color: #0f2942;
        }
        h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
            color: #0f2942;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1e40af 0%, #2563eb 65%, #3b82f6 100%);
            border-radius: 16px;
            padding: 24px 28px;
            color: #ffffff;
            box-shadow: 0 8px 24px rgba(29, 78, 216, 0.16);
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff !important;
            margin: 0 0 6px 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #dbeafe !important;
            margin: 0;
        }
        .hero-badge {
            display: inline-block;
            margin-top: 12px;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.18);
            color: #ffffff !important;
            font-size: 0.8rem;
            font-weight: 500;
        }
        .card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 2px 10px rgba(15, 41, 66, 0.04);
            height: 100%;
            margin-bottom: 12px;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #1d4ed8;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 2px 10px rgba(15, 41, 66, 0.05);
            margin-bottom: 12px;
        }
        .kpi-label {
            font-size: 0.85rem;
            font-weight: 500;
            color: #64748b !important;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            color: #0f2942;
            line-height: 1.1;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748b !important;
            margin-top: 6px;
        }
        .quote-box {
            background: #eff6ff;
            border-left: 4px solid #2563eb;
            border-radius: 10px;
            padding: 16px 20px;
            color: #1e3a8a !important;
            font-size: 1rem;
            line-height: 1.5;
            margin: 10px 0 18px 0;
        }
        .recent-item {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 10px;
            box-shadow: 0 1px 4px rgba(15, 41, 66, 0.03);
        }
        .dept-pill {
            display: inline-block;
            background: #eff6ff;
            color: #1d4ed8 !important;
            border: 1px solid #bfdbfe;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 2px 4px 2px 0;
        }
        .unclassified-pill {
            display: inline-block;
            background: #f1f5f9;
            color: #475569 !important;
            border: 1px solid #cbd5e1;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 2px 4px 2px 0;
        }
        .complaint-chip {
            display: inline-block;
            background: #fef2f2;
            color: #b91c1c !important;
            border: 1px solid #fecaca;
            border-radius: 999px;
            padding: 5px 12px;
            font-size: 0.84rem;
            font-weight: 500;
            margin: 4px 6px 4px 0;
        }
        .section-note {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.85rem;
            color: #475569 !important;
            margin-top: 8px;
        }
        .disclaimer-footer {
            margin-top: 2.2rem;
            padding: 12px 16px;
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-left: 4px solid #1d4ed8;
            border-radius: 10px;
            color: #1e3a8a !important;
            font-size: 0.85rem;
        }
        /* Crisp white text on blue primary buttons (including form submit buttons) */
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: #1d4ed8 !important;
            border-color: #1d4ed8 !important;
            color: #ffffff !important;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }
        .stButton > button[kind="primary"] *,
        .stDownloadButton > button[kind="primary"] *,
        .stFormSubmitButton > button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] * {
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background-color: #1e40af !important;
            border-color: #1e40af !important;
            color: #ffffff !important;
        }
        .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
        }
        /* Mobile-friendly layout */
        @media (max-width: 768px) {
            .hero-banner { padding: 18px; }
            .hero-title { font-size: 1.4rem; }
            .kpi-value { font-size: 1.55rem; }
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Analyzer & SQLite Initialization Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_analyzer() -> HospitalFeedbackAnalyzer:
    """Load the existing HospitalFeedbackAnalyzer once per server process."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HospitalFeedbackAnalyzer(models_dir=config.MODELS_DIR)


def _prediction_to_record(
    text: str,
    prediction: Dict[str, Any],
    patient_name: str,
    source: str,
    timestamp: str | None = None,
) -> Dict[str, Any]:
    """Convert an analyzer output dict into a SQLite-ready record."""
    sub_depts = list(prediction.get("departments", ["General"]))
    core_depts = map_to_core_departments(sub_depts)
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_name = patient_name.strip() or "Anonymous"
    sent = str(prediction.get("sentiment", "neutral")).lower()

    return {
        "patient_name": safe_name,
        "text": text,
        "departments": sub_depts,
        "core_departments": core_depts,
        "sentiment": sent,
        "confidence": float(prediction.get("confidence", 0.0)),
        "urgent": bool(prediction.get("urgent", False)),
        "urgency_score": float(prediction.get("urgency_score", 0.0)),
        "priority": str(prediction.get("priority", "other")),
        "owner": str(prediction.get("owner", config.DEPT_OWNERS["General"])),
        "respond_within_hours": int(prediction.get("respond_within_hours", 72)),
        "keywords": list(prediction.get("keywords", [])),
        "source": source,
        "timestamp": ts,
        "date": ts[:10],
    }


def _import_csv_into_db(csv_bytes: bytes, analyzer: HospitalFeedbackAnalyzer, default_source: str) -> int:
    """Analyse rows from a CSV file and permanently append them to SQLite."""
    raw_df = pd.read_csv(BytesIO(csv_bytes))
    if "text" not in raw_df.columns:
        raise ValueError("The CSV file must contain a 'text' column.")

    texts = raw_df["text"].fillna("").astype(str).tolist()
    preds = analyzer.predict_batch(texts)

    records: List[Dict[str, Any]] = []
    for idx, pred in enumerate(preds.to_dict(orient="records")):
        raw_text = texts[idx].strip()
        if not raw_text:
            continue
        masked_text, _ = db.mask_pii(raw_text)
        raw_name = (
            str(raw_df["patient_name"].iloc[idx])
            if "patient_name" in raw_df.columns and pd.notna(raw_df["patient_name"].iloc[idx])
            else "Anonymous"
        )
        raw_date = (
            str(raw_df["date"].iloc[idx])
            if "date" in raw_df.columns and pd.notna(raw_df["date"].iloc[idx])
            else datetime.now().strftime("%Y-%m-%d")
        )
        ts = raw_date if len(raw_date) > 10 else f"{raw_date} 09:00:00"
        src = (
            str(raw_df["source"].iloc[idx])
            if "source" in raw_df.columns and pd.notna(raw_df["source"].iloc[idx])
            else default_source
        )
        records.append(_prediction_to_record(masked_text, pred, raw_name, src, timestamp=ts))

    return db.insert_feedback_bulk(records, config.DEFAULT_DB_PATH)


def ensure_db_ready(analyzer: HospitalFeedbackAnalyzer) -> None:
    """Initialize SQLite and seed sample data ONCE on very first app run."""
    db.init_db(config.DEFAULT_DB_PATH)
    if not db.is_initialized(config.DEFAULT_DB_PATH):
        if config.DEFAULT_DATA_PATH.exists():
            with st.spinner("Preparing hospital feedback database for first use..."):
                _import_csv_into_db(
                    config.DEFAULT_DATA_PATH.read_bytes(),
                    analyzer,
                    default_source="Sample CSV",
                )
        else:
            db.mark_initialized(config.DEFAULT_DB_PATH)

    if "confirm_reset" not in st.session_state:
        st.session_state["confirm_reset"] = False
    if "last_submission" not in st.session_state:
        st.session_state["last_submission"] = None
    if "last_submission_redacted" not in st.session_state:
        st.session_state["last_submission_redacted"] = False


def get_sentiment_counts(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate exact dynamic counts and percentages from current DB records."""
    total = int(len(df))
    pos = int((df["sentiment"] == "positive").sum()) if total else 0
    neg = int((df["sentiment"] == "negative").sum()) if total else 0
    neu = int((df["sentiment"] == "neutral").sum()) if total else 0
    urg = int(df["urgent"].astype(bool).sum()) if total else 0

    return {
        "total": total,
        "pos": pos,
        "neg": neg,
        "neu": neu,
        "urg": urg,
        "pos_pct": round((pos / total) * 100, 1) if total else 0.0,
        "neg_pct": round((neg / total) * 100, 1) if total else 0.0,
        "neu_pct": round((neu / total) * 100, 1) if total else 0.0,
        "urg_pct": round((urg / total) * 100, 1) if total else 0.0,
    }


def render_hero(title: str, subtitle: str, badge_text: str) -> None:
    """Render the hospital-themed top header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🏥 {html.escape(title)}</div>
            <div class="hero-subtitle">{html.escape(subtitle)}</div>
            <div class="hero-badge">{html.escape(badge_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, border_color: str) -> None:
    """Render one rounded KPI card with a colored top accent bar."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {border_color};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Display the educational disclaimer and privacy note on every page."""
    st.markdown(
        f'<div class="disclaimer-footer"><strong>Disclaimer & Privacy:</strong> '
        f"{html.escape(config.DISCLAIMER)} Feedback records are stored locally in SQLite "
        "with optional patient names and automatic masking of email/phone numbers. "
        "Statistics reflect automated predictions — true accuracy/precision requires "
        "evaluation on verified human-labelled data.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation & Persistent Data Controls
# ---------------------------------------------------------------------------
def render_sidebar(analyzer: HospitalFeedbackAnalyzer, total_records: int) -> str:
    """Render the clean hospital sidebar menu and return the active page."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 8px 0 12px 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 12px;">
                <div style="font-size: 1.2rem; font-weight: 700; color: #1d4ed8;">🏥 MedPulse Analytics</div>
                <div style="font-size: 0.8rem; color: #64748b;">Hospital Feedback Analyser</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio("Navigation", NAV_PAGES, index=0, label_visibility="collapsed")

        st.divider()
        st.markdown(f"**Saved Records (SQLite):** `{total_records:,}`")
        mode_text = "Trained ML Model" if analyzer.mode == "ml" else "Rule-Based Classifier"
        st.caption(f"Classifier: **{mode_text}**")

        # CSV Upload appends permanently to SQLite (never overwrites)
        with st.expander("📤 Import Feedback CSV"):
            uploaded = st.file_uploader(
                "CSV with a `text` column",
                type=["csv"],
                key="sidebar_csv_uploader",
            )
            if uploaded is not None and st.button("Append CSV to Database", width="stretch"):
                try:
                    added = _import_csv_into_db(
                        uploaded.getvalue(), analyzer, default_source="Uploaded CSV"
                    )
                    st.success(f"Added {added} records to SQLite.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

        # Reset Data with two-step confirmation
        st.divider()
        st.markdown("**Database Controls**")
        if not st.session_state["confirm_reset"]:
            if st.button("🔄 Reset / Restore Data", width="stretch"):
                st.session_state["confirm_reset"] = True
                st.rerun()
        else:
            st.warning("Choose an action below:")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Clear All", type="primary", width="stretch"):
                    db.clear_all_feedback(config.DEFAULT_DB_PATH)
                    st.session_state["last_submission"] = None
                    st.session_state["confirm_reset"] = False
                    st.success("Database cleared.")
                    st.rerun()
            with c2:
                if st.button("Cancel", width="stretch"):
                    st.session_state["confirm_reset"] = False
                    st.rerun()

            if config.DEFAULT_DATA_PATH.exists():
                if st.button("Load Sample Data", width="stretch"):
                    added = _import_csv_into_db(
                        config.DEFAULT_DATA_PATH.read_bytes(),
                        analyzer,
                        default_source="Sample CSV",
                    )
                    st.session_state["confirm_reset"] = False
                    st.success(f"Loaded {added} sample records.")
                    st.rerun()

    return page


# ---------------------------------------------------------------------------
# Page 1: Patient Feedback Submission
# ---------------------------------------------------------------------------
def page_patient_feedback(analyzer: HospitalFeedbackAnalyzer, total_records: int) -> None:
    render_hero(
        "Share Your Hospital Feedback",
        "Write about your hospital visit in your own words. Our system automatically identifies the department, sentiment, and urgency — and saves it securely.",
        f"{total_records:,} Feedbacks Saved Permanently in SQLite",
    )

    st.markdown(
        '<div class="section-note">🔒 <strong>Privacy Protection:</strong> '
        "Your name is optional (leave blank to submit as <strong>Anonymous</strong>). "
        "Any email addresses or phone numbers typed in your feedback are automatically masked before saving.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    with st.form("patient_feedback_form", clear_on_submit=True):
        patient_name = st.text_input(
            "Patient Name (Optional)",
            placeholder="Optional — leave blank to stay Anonymous",
            max_chars=80,
        )
        feedback_text = st.text_area(
            "Your Feedback",
            height=170,
            placeholder="Describe your hospital experience here...",
            max_chars=2000,
        )
        col_hint, col_btn = st.columns([2, 1])
        with col_hint:
            st.caption(
                "You can mention any department (Nursing Care, Billing & Administration, "
                "Cleanliness & Facilities, Pharmacy & Diagnostics)."
            )
        with col_btn:
            submitted = st.form_submit_button(
                "🔍 Analyse My Feedback",
                type="primary",
                width="stretch",
            )

    if submitted:
        raw_text = feedback_text.strip()
        if not raw_text:
            st.warning("Please enter your hospital feedback before submitting.")
        elif len(raw_text) < 5:
            st.warning("Please write at least a short sentence (5+ characters) describing your experience.")
        else:
            try:
                masked_text, was_redacted = db.mask_pii(raw_text)
                prediction = analyzer.predict(masked_text)
                record = _prediction_to_record(
                    text=masked_text,
                    prediction=prediction,
                    patient_name=patient_name,
                    source="Patient Portal",
                )
                saved = db.insert_feedback(record, config.DEFAULT_DB_PATH)
                st.session_state["last_submission"] = saved
                st.session_state["last_submission_redacted"] = was_redacted
                st.session_state["just_submitted"] = True
                # Rerun immediately so sidebar count and hero badge update right away.
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save your feedback: {exc}")

    # Display immediate analysis result in separate visual cards
    result = st.session_state.get("last_submission")
    if result:
        if st.session_state.pop("just_submitted", False):
            st.success(
                f"Thank you! Your feedback has been analysed and saved with unique ID "
                f"**{result['id']}** on **{result['timestamp']}**."
            )
            if st.session_state.get("last_submission_redacted"):
                st.info("Privacy notice: email/phone details in your message were automatically masked.")
        st.subheader("Your Feedback Analysis")
        st.caption(
            f"Feedback ID: **{result['id']}**  •  Submitted by: **{result['patient_name']}**  •  "
            f"Date & Time: **{result['timestamp']}**"
        )
        st.markdown(
            f'<div class="quote-box">“{html.escape(result["text"])}”</div>',
            unsafe_allow_html=True,
        )

        sent_label = result["sentiment_label"]
        sent_color = SENTIMENT_COLORS.get(sent_label, "#475569")
        sent_bg = SENTIMENT_BG.get(sent_label, "#f8fafc")
        sent_emoji = {"Positive": "😊", "Neutral": "😐", "Negative": "😟"}.get(sent_label, "💬")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                f"""
                <div class="card" style="background:{sent_bg}; border-top:4px solid {sent_color};">
                    <div class="kpi-label">Sentiment Classification</div>
                    <div style="font-size:1.65rem; font-weight:700; color:{sent_color};">
                        {sent_emoji} {html.escape(sent_label)}
                    </div>
                    <div class="kpi-sub">
                        Classifier confidence: {result['confidence'] * 100:.1f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with r2:
            pills_html = "".join(
                (
                    f'<span class="unclassified-pill">{html.escape(d)}</span>'
                    if d == "Unclassified"
                    else f'<span class="dept-pill">{html.escape(d)}</span>'
                )
                for d in result["core_departments"]
            )
            sub_note = (
                "No specific department keywords matched."
                if result["core_departments"] == ["Unclassified"]
                else f"Specific area: {result['sub_departments_display']}"
            )
            st.markdown(
                f"""
                <div class="card" style="border-top:4px solid #1d4ed8;">
                    <div class="kpi-label">Identified Department(s)</div>
                    <div style="margin: 8px 0;">{pills_html}</div>
                    <div class="kpi-sub">{html.escape(sub_note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with r3:
            is_urg = bool(result["urgent"])
            p_color = "#dc2626" if is_urg else ("#d97706" if sent_label == "Negative" else "#16a34a")
            p_title = "Urgent Alert" if is_urg else ("Follow-Up Needed" if sent_label == "Negative" else "Routine Review")
            p_icon = "🚨" if is_urg else ("⚠️" if sent_label == "Negative" else "✅")
            st.markdown(
                f"""
                <div class="card" style="border-top:4px solid {p_color};">
                    <div class="kpi-label">Priority & Response Target</div>
                    <div style="font-size:1.3rem; font-weight:700; color:{p_color};">
                        {p_icon} {p_title}
                    </div>
                    <div class="kpi-sub">
                        Target: within {result['respond_within_hours']}h  •  {html.escape(result['owner'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result["urgent"]:
            st.error(
                f"This message may involve a patient-safety or conduct issue. "
                f"Recommended escalation: **{result['owner']}** within **1 hour**."
            )
        elif sent_label == "Negative":
            st.warning(
                f"Thank you for letting us know. This concern has been logged for review by **{result['owner']}**."
            )
        elif sent_label == "Positive":
            st.success("Thank you for sharing your positive experience! We have logged it for the care team.")
        else:
            st.info("Thank you for your feedback. It has been recorded for ongoing quality monitoring.")

        st.caption("Submit another experience above anytime — all previous feedbacks remain safely stored.")

    render_footer()


# ---------------------------------------------------------------------------
# Page 2: Professional Admin Dashboard
# ---------------------------------------------------------------------------
def page_dashboard(df: pd.DataFrame, analyzer: HospitalFeedbackAnalyzer) -> None:
    stats = get_sentiment_counts(df)
    mode_label = "Trained ML Models" if analyzer.mode == "ml" else "Rule-Based Classifier"
    render_hero(
        "Hospital Feedback Dashboard",
        "Monitor patient sentiment, department performance, feedback trends, and common complaints.",
        f"{stats['total']:,} Stored Feedbacks  •  {mode_label}",
    )

    # 4 Dynamic KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Feedbacks", f"{stats['total']:,}", f"{stats['urg']:,} flagged urgent", PRIMARY_BLUE)
    with c2:
        render_kpi_card("Positive Feedbacks", f"{stats['pos']:,}", f"{stats['pos_pct']:.1f}% of total", SENTIMENT_COLORS["Positive"])
    with c3:
        render_kpi_card("Negative Feedbacks", f"{stats['neg']:,}", f"{stats['neg_pct']:.1f}% of total", SENTIMENT_COLORS["Negative"])
    with c4:
        render_kpi_card("Neutral Feedbacks", f"{stats['neu']:,}", f"{stats['neu_pct']:.1f}% of total", SENTIMENT_COLORS["Neutral"])

    if df.empty:
        st.info(
            "No feedback records in the database yet. Open **📝 Patient Feedback** to submit an entry, "
            "or use **Reset / Restore Data → Load Sample Data** in the sidebar."
        )
        render_footer()
        return

    core_df = build_core_department_summary(df, include_unclassified=True)
    report_data = build_report(df)

    # Department-wise Quick Statistics Strip
    st.subheader("Department-wise Statistics")
    d_cols = st.columns(len(core_df))
    for col, (_, row) in zip(d_cols, core_df.iterrows()):
        with col:
            st.markdown(
                f"""
                <div class="card" style="padding:14px 16px; border-top:3px solid #2563eb;">
                    <div style="font-size:0.78rem;font-weight:600;color:#64748b;">{html.escape(row['Department'])}</div>
                    <div style="font-size:1.45rem;font-weight:700;color:#0f2942;">{int(row['Total']):,}</div>
                    <div style="font-size:0.76rem;color:#64748b;">
                        <span style="color:#16a34a;">+{int(row['Positive'])}</span> /
                        <span style="color:#d97706;">~{int(row['Neutral'])}</span> /
                        <span style="color:#dc2626;">-{int(row['Negative'])}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Charts Row 1: Sentiment Pie + Department Volume Bar
    r1c1, r1c2 = st.columns([1, 1.35])
    with r1c1:
        st.subheader("Sentiment Distribution")
        pie_df = pd.DataFrame(
            [
                {"Sentiment": "Positive", "Count": stats["pos"]},
                {"Sentiment": "Neutral", "Count": stats["neu"]},
                {"Sentiment": "Negative", "Count": stats["neg"]},
            ]
        )
        fig_pie = px.pie(
            pie_df,
            values="Count",
            names="Sentiment",
            hole=0.5,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        fig_pie.update_traces(textinfo="percent+label", textposition="inside")
        fig_pie.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=330,
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_pie, width="stretch")

    with r1c2:
        st.subheader("Department-wise Feedback Volume")
        fig_vol = px.bar(
            core_df,
            x="Department",
            y="Total",
            text="Total",
            color_discrete_sequence=[ACCENT_BLUE],
        )
        fig_vol.update_traces(textposition="outside")
        fig_vol.update_layout(
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=330,
            margin=dict(t=25, b=40, l=10, r=10),
            xaxis_title="",
            yaxis_title="Feedback Count",
        )
        st.plotly_chart(fig_vol, width="stretch")

    # Charts Row 2: Department Sentiment Comparison + Trends Over Time
    r2c1, r2c2 = st.columns([1.15, 1.15])
    with r2c1:
        st.subheader("Department-wise Sentiment Comparison")
        fig_cmp = go.Figure()
        for sent in ("Positive", "Neutral", "Negative"):
            fig_cmp.add_trace(
                go.Bar(
                    name=sent,
                    x=core_df["Department"],
                    y=core_df[sent],
                    marker_color=SENTIMENT_COLORS[sent],
                )
            )
        fig_cmp.update_layout(
            barmode="group",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=330,
            margin=dict(t=25, b=40, l=10, r=10),
            yaxis_title="Feedback Count",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_cmp, width="stretch")

    with r2c2:
        st.subheader("Feedback Trends Over Time")
        if report_data["weekly_trend"]:
            trend_df = pd.DataFrame(report_data["weekly_trend"]).rename(
                columns={
                    "positive": "Positive",
                    "neutral": "Neutral",
                    "negative": "Negative",
                }
            )
            fig_trend = px.line(
                trend_df,
                x="week",
                y=["Positive", "Neutral", "Negative"],
                markers=True,
                color_discrete_map=SENTIMENT_COLORS,
                labels={"week": "Week Starting", "value": "Count", "variable": "Sentiment"},
            )
            fig_trend.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                height=330,
                margin=dict(t=25, b=30, l=10, r=10),
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_trend, width="stretch")
        else:
            st.info("Not enough date information to chart trends yet.")

    # Bottom Row: Recent Feedback + Common Patient Complaints
    b1, b2 = st.columns([1.45, 1])
    with b1:
        st.subheader("Recent Feedback")
        for _, row in df.head(5).iterrows():
            s_label = str(row["sentiment_label"])
            s_color = SENTIMENT_COLORS.get(s_label, "#475569")
            urg_tag = " &nbsp;•&nbsp; <b style='color:#dc2626;'>🚨 Urgent</b>" if row["urgent"] else ""
            snippet = str(row["text"])
            if len(snippet) > 150:
                snippet = snippet[:147] + "..."
            st.markdown(
                f"""
                <div class="recent-item">
                    <div style="font-size:0.78rem; color:#64748b; margin-bottom:4px;">
                        <b>{html.escape(str(row['id']))}</b> &nbsp;•&nbsp;
                        {html.escape(str(row['patient_name']))} &nbsp;•&nbsp;
                        {html.escape(str(row['timestamp']))} &nbsp;•&nbsp;
                        <b style="color:{s_color};">{html.escape(s_label)}</b>{urg_tag}
                    </div>
                    <div style="font-size:0.9rem; color:#0f2942;">{html.escape(snippet)}</div>
                    <div style="font-size:0.76rem; color:#2563eb; margin-top:4px;">
                        {html.escape(str(row['departments_display']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with b2:
        st.subheader("Common Patient Complaints")
        complaints = report_data.get("top_complaints", [])
        if complaints:
            chips = "".join(
                f'<span class="complaint-chip">{html.escape(item["term"])} ({item["count"]})</span>'
                for item in complaints
            )
            st.markdown(
                f'<div class="card">{chips}'
                '<div class="kpi-sub" style="margin-top:10px;">'
                "Extracted dynamically from negative and urgent feedback mentions.</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("No common complaints detected yet.")

        praises = report_data.get("top_praises", [])
        if praises:
            st.markdown("**Top Positive Themes**")
            p_chips = "".join(
                f'<span class="dept-pill" style="background:#f0fdf4;color:#15803d !important;border-color:#bbf7d0;">'
                f'{html.escape(item["term"])} ({item["count"]})</span>'
                for item in praises
            )
            st.markdown(f'<div class="card">{p_chips}</div>', unsafe_allow_html=True)

    render_footer()


# ---------------------------------------------------------------------------
# Page 3: Feedback Records
# ---------------------------------------------------------------------------
def page_records(df: pd.DataFrame) -> None:
    render_hero(
        "Feedback Records",
        "Search, filter, and review all permanently stored patient feedback entries.",
        f"{len(df):,} Total Records in SQLite Database",
    )

    if df.empty:
        st.info(
            "No feedback records found. Submit feedback on **📝 Patient Feedback** "
            "or restore sample data from the sidebar."
        )
        render_footer()
        return

    f1, f2, f3 = st.columns([2, 1.2, 1])
    with f1:
        search_query = st.text_input(
            "Search (ID, Patient Name, or Feedback)",
            placeholder="e.g. FB-0001, Anonymous, pharmacy, clean...",
        )
    with f2:
        dept_filter = st.selectbox(
            "Filter by Department",
            options=["All Departments"] + CORE_DEPARTMENTS + ["Unclassified"],
        )
    with f3:
        sent_filter = st.selectbox(
            "Filter by Sentiment",
            options=["All Sentiments", "Positive", "Neutral", "Negative"],
        )

    filtered = df.copy()
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[
            filtered["text"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["id"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["patient_name"].astype(str).str.lower().str.contains(q, na=False)
        ]

    if dept_filter != "All Departments":
        filtered = filtered[
            filtered["core_departments"].apply(
                lambda ds: dept_filter in ds if isinstance(ds, list) else False
            )
        ]

    if sent_filter != "All Sentiments":
        filtered = filtered[filtered["sentiment_label"] == sent_filter]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** feedback records.")
    if filtered.empty:
        st.warning("No records match your search or selected filters.")
        render_footer()
        return

    display_df = filtered[
        ["id", "patient_name", "text", "departments_display", "sentiment_label", "timestamp", "urgent"]
    ].rename(
        columns={
            "id": "Feedback ID",
            "patient_name": "Patient Name",
            "text": "Feedback",
            "departments_display": "Department",
            "sentiment_label": "Sentiment",
            "timestamp": "Date & Time",
            "urgent": "Urgent",
        }
    )

    def _style_sentiment(val: object) -> str:
        label = str(val)
        return (
            f"color: {SENTIMENT_COLORS.get(label, '#334155')}; "
            f"background-color: {SENTIMENT_BG.get(label, 'transparent')}; "
            "font-weight: 600;"
        )

    styled = display_df.style.map(_style_sentiment, subset=["Sentiment"])
    st.dataframe(styled, width="stretch", height=480, hide_index=True)

    render_footer()


# ---------------------------------------------------------------------------
# Page 4: Department Analysis
# ---------------------------------------------------------------------------
def page_departments(df: pd.DataFrame) -> None:
    render_hero(
        "Department Analysis",
        "Inspect feedback volume, sentiment breakdown, and common complaints for each hospital department.",
        "4 Core Departments + Honest Unclassified Handling",
    )

    if df.empty:
        st.info("No feedback records available yet. Submit feedback or load sample data first.")
        render_footer()
        return

    core_df = build_core_department_summary(df, include_unclassified=True)

    icons = {
        "Nursing Care": "👩‍⚕️",
        "Billing & Administration": "💳",
        "Cleanliness & Facilities": "🧼",
        "Pharmacy & Diagnostics": "💊",
        "Unclassified": "❓",
    }
    sub_labels = {
        "Nursing Care": "Nursing, Doctors, Emergency",
        "Billing & Administration": "Billing, Waiting Time",
        "Cleanliness & Facilities": "Cleanliness/Facilities, Food",
        "Pharmacy & Diagnostics": "Pharmacy",
        "Unclassified": "No department keyword matched",
    }

    cols = st.columns(len(core_df))
    for col, (_, row) in zip(cols, core_df.iterrows()):
        name = row["Department"]
        border = "#64748b" if name == "Unclassified" else "#2563eb"
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color:{border};">
                    <div class="kpi-label">{icons.get(name, '🏥')} {html.escape(name)}</div>
                    <div class="kpi-value">{int(row['Total']):,}</div>
                    <div class="kpi-sub">
                        <span style="color:#16a34a;font-weight:600;">+{int(row['Positive'])}</span> &nbsp;
                        <span style="color:#d97706;font-weight:600;">~{int(row['Neutral'])}</span> &nbsp;
                        <span style="color:#dc2626;font-weight:600;">-{int(row['Negative'])}</span>
                        <br/>{html.escape(sub_labels.get(name, ''))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.subheader("Sentiment Distribution by Department")
        fig = go.Figure()
        for sent in ("Positive", "Neutral", "Negative"):
            fig.add_trace(
                go.Bar(
                    name=sent,
                    x=core_df["Department"],
                    y=core_df[sent],
                    marker_color=SENTIMENT_COLORS[sent],
                )
            )
        fig.update_layout(
            barmode="group",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            height=350,
            margin=dict(t=25, b=40, l=10, r=10),
            yaxis_title="Feedback Count",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, width="stretch")

    with c2:
        st.subheader("Summary Table")
        st.dataframe(core_df, width="stretch", height=230, hide_index=True)
        st.markdown(
            '<div class="section-note">One feedback can mention multiple departments, '
            "so the sum across departments may be higher than the total record count.</div>",
            unsafe_allow_html=True,
        )

    # Common Complaints per Department
    st.subheader("Common Complaints by Department")
    dept_options = core_df["Department"].tolist()
    selected_dept = st.selectbox("Select department to view common complaints:", dept_options)
    dept_subset = df[
        df["core_departments"].apply(
            lambda ds: selected_dept in ds if isinstance(ds, list) else False
        )
    ]
    neg_subset = dept_subset[
        (dept_subset["sentiment"] == "negative") | (dept_subset["urgent"].astype(bool))
    ]

    if neg_subset.empty:
        st.success(f"No negative or urgent complaints recorded for **{selected_dept}**.")
    else:
        kws = extract_top_keywords(neg_subset["text"].astype(str).tolist(), top_n=8)
        if kws:
            kw_df = pd.DataFrame(kws, columns=["Complaint Keyword", "TF-IDF Score"]).iloc[::-1]
            fig_kw = px.bar(
                kw_df,
                x="TF-IDF Score",
                y="Complaint Keyword",
                orientation="h",
                color_discrete_sequence=["#dc2626"],
                title=f"Top Complaint Keywords — {selected_dept} ({len(neg_subset)} negative/urgent items)",
            )
            fig_kw.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                height=300,
                margin=dict(t=40, b=15, l=10, r=10),
            )
            st.plotly_chart(fig_kw, width="stretch")

        st.markdown("**Sample Recent Complaints**")
        for _, row in neg_subset.head(3).iterrows():
            st.markdown(
                f'<div class="recent-item"><div style="font-size:0.78rem;color:#dc2626;font-weight:600;">'
                f'{html.escape(str(row["id"]))} • {html.escape(str(row["timestamp"]))}</div>'
                f'<div style="font-size:0.9rem;color:#0f2942;">{html.escape(str(row["text"]))}</div></div>',
                unsafe_allow_html=True,
            )

    # Preserve detailed 8 sub-departments from existing classifier
    with st.expander("View Original 8 Sub-Department Breakdown"):
        report_data = build_report(df)
        if report_data["department_table"]:
            st.dataframe(
                pd.DataFrame(report_data["department_table"]),
                width="stretch",
                hide_index=True,
            )

    render_footer()


# ---------------------------------------------------------------------------
# Page 5: Reports & Downloads
# ---------------------------------------------------------------------------
def page_reports(df: pd.DataFrame, analyzer: HospitalFeedbackAnalyzer) -> None:
    render_hero(
        "Reports & Downloads",
        "Download complete feedback records as CSV or generate presentation-ready PDF and Markdown reports.",
        "Dynamic Statistics  •  No Hardcoded Numbers",
    )

    if df.empty:
        st.info("No feedback records available yet to export. Submit feedback or load sample data first.")
        render_footer()
        return

    report_data = build_report(df)
    md_text = report_to_markdown(report_data)

    export_df = df[
        [
            "id",
            "patient_name",
            "timestamp",
            "text",
            "departments_display",
            "sub_departments_display",
            "sentiment_label",
            "confidence",
            "urgent",
            "priority",
            "owner",
            "source",
        ]
    ].rename(
        columns={
            "id": "Feedback ID",
            "patient_name": "Patient Name",
            "timestamp": "Date & Time",
            "text": "Feedback",
            "departments_display": "Department",
            "sub_departments_display": "Sub-Departments",
            "sentiment_label": "Sentiment",
            "confidence": "Confidence Score",
            "urgent": "Urgent",
            "priority": "Priority",
            "owner": "Assigned Owner",
            "source": "Source",
        }
    )

    st.subheader("Download Options")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="📥 Download CSV Records",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="hospital_feedback_records.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with d2:
        try:
            pdf_bytes = generate_pdf_report(df, report_data, analyzer.mode)
            st.download_button(
                label="📄 Download PDF Summary Report",
                data=pdf_bytes,
                file_name="hospital_feedback_summary.pdf",
                mime="application/pdf",
                width="stretch",
            )
        except Exception as exc:
            st.error(f"PDF generation failed: {exc}")
    with d3:
        st.download_button(
            label="📝 Download Markdown Report",
            data=md_text.encode("utf-8"),
            file_name="hospital_feedback_report.md",
            mime="text/markdown",
            width="stretch",
        )

    st.divider()
    stats = get_sentiment_counts(df)
    st.subheader("Sentiment-wise Statistics")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Total Feedbacks", f"{stats['total']:,}")
    p2.metric("Positive", f"{stats['pos']:,}", f"{stats['pos_pct']:.1f}%")
    p3.metric("Neutral", f"{stats['neu']:,}", f"{stats['neu_pct']:.1f}%")
    p4.metric("Negative", f"{stats['neg']:,}", f"{stats['neg_pct']:.1f}%")

    st.subheader("Department-wise Statistics")
    st.dataframe(
        build_core_department_summary(df, include_unclassified=True),
        width="stretch",
        hide_index=True,
    )

    st.subheader("3 Recommended Actions")
    a_cols = st.columns(3)
    for col, action in zip(a_cols, report_data["recommended_actions"]):
        with col:
            st.markdown(
                f"""
                <div class="card" style="border-top:4px solid #1d4ed8;">
                    <div style="font-size:0.78rem;font-weight:700;color:#1d4ed8;">{html.escape(action['priority'])}</div>
                    <div style="font-weight:700;color:#0f2942;margin:6px 0;">{html.escape(action['title'])}</div>
                    <div style="font-size:0.88rem;color:#334155;margin-bottom:8px;">{html.escape(action['action'])}</div>
                    <div style="font-size:0.8rem;color:#64748b;">
                        <b>Owner:</b> {html.escape(action['owner'])}<br/>
                        <b>Deadline:</b> {html.escape(action['deadline'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_footer()


# ---------------------------------------------------------------------------
# Page 6: About Project
# ---------------------------------------------------------------------------
def page_about(analyzer: HospitalFeedbackAnalyzer, total_records: int) -> None:
    render_hero(
        "About Hospital Feedback Analyser",
        "College mini-project overview, system architecture, privacy safeguards, and honest evaluation notes.",
        "Python  •  Streamlit  •  Pandas  •  Plotly  •  SQLite  •  fpdf2",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="card">
                <h3 style="margin-top:0;color:#1d4ed8;">🎯 Project Objectives</h3>
                <ul style="line-height:1.8;color:#334155;">
                    <li>Let patients submit real feedback in their own words.</li>
                    <li>Automatically detect <b>Sentiment</b> (Positive, Neutral, Negative).</li>
                    <li>Identify relevant <b>Hospital Departments</b> (Nursing Care, Billing &amp; Administration, Cleanliness &amp; Facilities, Pharmacy &amp; Diagnostics).</li>
                    <li>Flag urgent patient-safety or conduct concerns for quick human review.</li>
                    <li>Provide administrators with interactive charts, searchable records, and downloadable CSV/PDF reports.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="card">
                <h3 style="margin-top:0;color:#1d4ed8;">🛠️ How It Works</h3>
                <ul style="line-height:1.8;color:#334155;">
                    <li><b>Preprocessing (<code>preprocess.py</code>):</b> Cleans text, expands contractions, normalizes typos, and preserves negations (<i>not</i>, <i>no</i>, <i>never</i>).</li>
                    <li><b>Classification (<code>analyzer.py</code>):</b> Uses trained scikit-learn ML models when available, with automatic fallback to keyword rules. Active mode: <b>{html.escape(analyzer.mode)}</b>.</li>
                    <li><b>Keywords (<code>keywords.py</code>):</b> Extracts top complaint and praise terms using TF-IDF &amp; RAKE-style scoring.</li>
                    <li><b>Storage (<code>database.py</code>):</b> Saves every record permanently in local SQLite (<code>{total_records:,}</code> rows currently stored) with unique IDs.</li>
                    <li><b>Reports (<code>pdf_report.py</code> &amp; <code>report.py</code>):</b> Generates CSV, PDF, and Markdown summaries with 3 recommended actions.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="card" style="border-top:4px solid #16a34a;">
            <h3 style="margin-top:0;color:#15803d;">🔒 Privacy, Ethics & Honest Limitations</h3>
            <ul style="line-height:1.8;color:#334155;">
                <li><b>Optional Identity:</b> Patient name is optional and defaults to <code>Anonymous</code>.</li>
                <li><b>PII Masking:</b> Email addresses and phone numbers inside feedback text are automatically replaced before saving.</li>
                <li><b>Honest Unclassified Handling:</b> Feedback without recognizable department keywords is labeled <code>Unclassified</code> instead of guessing a department.</li>
                <li><b>No Fake 100% Accuracy Claims:</b> Percentages shown on the dashboard represent feedback distribution, not model precision. True accuracy/precision must be measured on verified human-labelled evaluation data.</li>
                <li><b>Human Review Required:</b> This is an educational prototype — not a medical device and not for clinical triage.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_footer()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Hospital Feedback Analyser",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    analyzer = load_analyzer()
    ensure_db_ready(analyzer)

    df = db.load_all_feedback(config.DEFAULT_DB_PATH)
    page = render_sidebar(analyzer, len(df))

    if page == NAV_PAGES[0]:
        page_patient_feedback(analyzer, len(df))
    elif page == NAV_PAGES[1]:
        page_dashboard(df, analyzer)
    elif page == NAV_PAGES[2]:
        page_records(df)
    elif page == NAV_PAGES[3]:
        page_departments(df)
    elif page == NAV_PAGES[4]:
        page_reports(df, analyzer)
    elif page == NAV_PAGES[5]:
        page_about(analyzer, len(df))


if __name__ == "__main__":
    main()
