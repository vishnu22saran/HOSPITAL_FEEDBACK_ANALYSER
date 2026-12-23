"""PDF report generation and department-group helpers for Hospital Feedback Analyser.

Uses the pure-Python `fpdf2` library to generate a clean, hospital-themed PDF
report containing summary statistics, department-wise analysis, urgent alerts,
and the 3 recommended actions produced by `report.py`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

import config

# Maps the analyzer's 8 granular departments into the 4 headline hospital
# categories shown on the Department Analysis page.
CORE_DEPARTMENTS: List[str] = [
    "Nursing Care",
    "Billing & Administration",
    "Cleanliness & Facilities",
    "Pharmacy & Diagnostics",
]

SUB_DEPT_TO_CORE: Dict[str, str] = {
    "Nursing": "Nursing Care",
    "Doctors": "Nursing Care",
    "Emergency": "Nursing Care",
    "Billing": "Billing & Administration",
    "Waiting Time": "Billing & Administration",
    "Cleanliness/Facilities": "Cleanliness & Facilities",
    "Food": "Cleanliness & Facilities",
    "Pharmacy": "Pharmacy & Diagnostics",
}


def map_to_core_departments(sub_departments: List[str]) -> List[str]:
    """Convert analyzer sub-departments into unique headline department names.

    Honest unclassified handling: if no specific hospital department keyword
    matches, returns `["Unclassified"]` instead of guessing a department.

    Example:
        ["Nursing", "Doctors", "Billing"] -> ["Nursing Care", "Billing & Administration"]
        ["General"] -> ["Unclassified"]
    """
    mapped: List[str] = []
    for dept in sub_departments:
        core = SUB_DEPT_TO_CORE.get(dept)
        if core and core not in mapped:
            mapped.append(core)
    return mapped if mapped else ["Unclassified"]


def build_core_department_summary(
    df: pd.DataFrame,
    include_unclassified: bool = False,
) -> pd.DataFrame:
    """Count total, positive, neutral, negative, and urgent items per core department.

    All counts are computed directly from the current DataFrame (no hardcoded numbers).
    """
    dept_list = list(CORE_DEPARTMENTS)
    if include_unclassified and not df.empty and "core_departments" in df.columns:
        has_unclassified = df["core_departments"].apply(
            lambda items: "Unclassified" in items if isinstance(items, (list, tuple, set)) else False
        ).any()
        if has_unclassified:
            dept_list.append("Unclassified")

    rows: List[Dict[str, Any]] = []
    for core_dept in dept_list:
        if df.empty or "core_departments" not in df.columns:
            mask = pd.Series(False, index=df.index)
        else:
            mask = df["core_departments"].apply(
                lambda items: core_dept in items if isinstance(items, (list, tuple, set)) else False
            )

        subset = df[mask]
        total = int(len(subset))
        pos = int((subset["sentiment"] == "positive").sum()) if total else 0
        neu = int((subset["sentiment"] == "neutral").sum()) if total else 0
        neg = int((subset["sentiment"] == "negative").sum()) if total else 0
        urg = int(subset["urgent"].astype(bool).sum()) if total else 0

        rows.append(
            {
                "Department": core_dept,
                "Total": total,
                "Positive": pos,
                "Neutral": neu,
                "Negative": neg,
                "Urgent": urg,
                "Positive %": round((pos / total) * 100, 1) if total else 0.0,
                "Negative %": round((neg / total) * 100, 1) if total else 0.0,
            }
        )

    return pd.DataFrame(rows)


def _safe_pdf_text(text: object) -> str:
    """Encode text safely for FPDF core Latin-1 fonts (replaces unsupported symbols)."""
    if text is None:
        return ""
    cleaned = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(
    df: pd.DataFrame,
    report_data: Dict[str, Any],
    model_mode: str,
) -> bytes:
    """Generate a hospital-themed PDF summary report and return its raw bytes.

    Args:
        df: Analysed feedback DataFrame currently displayed in the app.
        report_data: Output dictionary from `report.build_report(df)`.
        model_mode: Active classifier label ("ml" or "rule-baseline").
    """
    from fpdf import FPDF

    class HospitalPDF(FPDF):
        def header(self) -> None:
            # Hospital blue banner at the top of each page.
            self.set_fill_color(29, 78, 216)
            self.rect(0, 0, 210, 24, "F")
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 15)
            self.set_xy(12, 6)
            self.cell(0, 7, "Hospital Feedback Analyser - Summary Report", ln=True)
            self.set_font("Helvetica", "", 9)
            self.set_x(12)
            self.cell(
                0,
                5,
                _safe_pdf_text(
                    f"Generated: {report_data.get('generated_at', '')} | Mode: {model_mode}"
                ),
            )
            self.ln(14)

        def footer(self) -> None:
            self.set_y(-14)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(
                0,
                6,
                _safe_pdf_text(
                    f"{config.DISCLAIMER}  |  Page {self.page_no()}"
                ),
                align="C",
            )

    pdf = HospitalPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Section 1: Summary Statistics
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Summary Statistics", ln=True)
    pdf.set_draw_color(203, 213, 225)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    totals = report_data["totals"]
    split = report_data["sentiment_split"]

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 41, 59)
    stats_rows = [
        ("Total Feedbacks Analysed", str(totals["total"])),
        (
            "Positive Feedback",
            f"{split['positive']['count']} ({split['positive']['pct']:.1f}%)",
        ),
        (
            "Neutral Feedback",
            f"{split['neutral']['count']} ({split['neutral']['pct']:.1f}%)",
        ),
        (
            "Negative Feedback",
            f"{split['negative']['count']} ({split['negative']['pct']:.1f}%)",
        ),
        (
            "Urgent / Patient-Safety Alerts",
            f"{totals['urgent']} ({totals['urgent_rate']:.1f}%)",
        ),
    ]
    for label, value in stats_rows:
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(95, 7, _safe_pdf_text(label), border=1, fill=True)
        pdf.set_fill_color(255, 255, 255)
        pdf.cell(95, 7, _safe_pdf_text(value), border=1, ln=True)

    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        0,
        5,
        _safe_pdf_text(
            "Note: Percentages are computed dynamically from the current feedback records. "
            "Real-world classification accuracy/precision requires evaluation on verified "
            "human-labelled data."
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    # Section 2: Core Department Analysis (4 requested headline categories)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Core Department Analysis", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    core_df = build_core_department_summary(df, include_unclassified=True)
    headers = ["Department", "Total", "Positive", "Neutral", "Negative", "Urgent", "Neg %"]
    widths = [58, 20, 22, 22, 24, 22, 22]

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_fill_color(29, 78, 216)
    pdf.set_text_color(255, 255, 255)
    for title, width in zip(headers, widths):
        pdf.cell(width, 7, title, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    for _, row in core_df.iterrows():
        values = [
            _safe_pdf_text(row["Department"]),
            str(row["Total"]),
            str(row["Positive"]),
            str(row["Neutral"]),
            str(row["Negative"]),
            str(row["Urgent"]),
            f"{row['Negative %']:.1f}%",
        ]
        for idx, (val, width) in enumerate(zip(values, widths)):
            align = "L" if idx == 0 else "C"
            pdf.cell(width, 7, val, border=1, align=align)
        pdf.ln()

    pdf.ln(4)

    # Section 3: Detailed Sub-Department Breakdown (preserves all 8 original labels)
    dept_table = report_data.get("department_table", [])
    if dept_table:
        pdf.set_text_color(15, 41, 66)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "3. Detailed Sub-Department Breakdown", ln=True)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(226, 232, 240)
        pdf.set_text_color(15, 41, 66)
        for title, width in zip(headers, widths):
            pdf.cell(width, 6.5, title, border=1, align="C", fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(30, 41, 59)
        for row in dept_table:
            values = [
                _safe_pdf_text(row["department"]),
                str(row["total"]),
                str(row["positive"]),
                str(row["neutral"]),
                str(row["negative"]),
                str(row["urgent"]),
                f"{row['negative_rate']:.1f}%",
            ]
            for idx, (val, width) in enumerate(zip(values, widths)):
                align = "L" if idx == 0 else "C"
                pdf.cell(width, 6.5, val, border=1, align=align)
            pdf.ln()
        pdf.ln(4)

    # Section 4: Top Complaints & Top Praises
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Top Complaints & Top Praises", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    complaints_str = (
        ", ".join(
            f"{item['term']} ({item['count']})"
            for item in report_data.get("top_complaints", [])
        )
        or "None detected"
    )
    praises_str = (
        ", ".join(
            f"{item['term']} ({item['count']})"
            for item in report_data.get("top_praises", [])
        )
        or "None detected"
    )

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(185, 28, 28)
    pdf.cell(0, 6, "Top Complaints:", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.5, _safe_pdf_text(complaints_str), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(21, 128, 61)
    pdf.cell(0, 6, "Top Praises:", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5.5, _safe_pdf_text(praises_str), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Section 5: 3 Recommended Actions
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "5. Recommended Actions", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    for idx, action in enumerate(report_data.get("recommended_actions", []), 1):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(29, 78, 216)
        pdf.multi_cell(
            0,
            6,
            _safe_pdf_text(f"{idx}. [{action['priority']}] {action['title']}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, _safe_pdf_text(action["action"]), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(
            0,
            5,
            _safe_pdf_text(
                f"Owner: {action['owner']}  |  Deadline: {action['deadline']}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(2)

    return bytes(pdf.output())
