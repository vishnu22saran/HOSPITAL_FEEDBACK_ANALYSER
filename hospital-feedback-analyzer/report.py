"""Summary report generator with exactly 3 template-based recommended actions.

Works on either:
  - Analyzer output DataFrames (containing `departments` list/string column), or
  - Raw labeled CSV DataFrames (containing `dept_<name>` binary columns).

Produces both a structured Python dict (`build_report`) and a formatted
Markdown report (`report_to_markdown`) with no external API calls.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

import config
from preprocess import tokenize

logger = logging.getLogger(__name__)


def _extract_row_departments(row: pd.Series) -> List[str]:
    """Read department names from either analyzer output or binary dept_* columns."""
    if "departments" in row.index:
        val = row["departments"]
        if isinstance(val, (list, tuple, set)):
            return [str(d) for d in val if str(d).strip()]
        if isinstance(val, str) and val.strip():
            return [p.strip() for p in val.split(",") if p.strip()]

    depts = [
        dept
        for col, dept in config.COL_TO_DEPT.items()
        if col in row.index and pd.notna(row[col]) and int(row[col]) == 1
    ]
    return depts if depts else ["General"]


# Bare single words that are too generic for complaint/praise headline topics,
# though they remain informative inside multi-word bigrams (e.g. "no bed").
_GENERIC_SINGLE_TERMS = set(config.NEGATIONS) | {
    "time",
    "every",
    "fix",
    "improve",
    "came",
    "made",
    "one",
    "two",
    "three",
    "like",
    "back",
    "even",
    "still",
    "way",
    "lot",
    "put",
    "say",
    "saying",
}


def _top_terms_by_frequency(
    texts: List[str],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Return top-N keywords/bigrams by document frequency for complaints/praises."""
    if not texts:
        return []

    counter: Counter[str] = Counter()
    for txt in texts:
        tokens = tokenize(txt, remove_stopwords=True, keep_negations=True)
        # Skip bare negations/filler as unigrams, while keeping informative bigrams
        # like "no discharge", "severe pain", or "wrong dose".
        doc_terms = {t for t in tokens if t not in _GENERIC_SINGLE_TERMS}
        for i in range(len(tokens) - 1):
            a, b = tokens[i], tokens[i + 1]
            if a in _GENERIC_SINGLE_TERMS and b in _GENERIC_SINGLE_TERMS:
                continue
            doc_terms.add(f"{a} {b}")
        for term in doc_terms:
            counter[term] += 1

    return [
        {"term": term, "count": int(count)}
        for term, count in counter.most_common(top_n)
    ]


def _build_weekly_trend(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Aggregate sentiment and urgency counts by ISO week when `date` exists."""
    if "date" not in df.columns or df.empty:
        return []

    temp = df.copy()
    temp["parsed_date"] = pd.to_datetime(temp["date"], errors="coerce")
    temp = temp.dropna(subset=["parsed_date"])
    if temp.empty:
        return []

    # Bucket each date to the Monday of its week for clean trend labels.
    temp["week"] = (
        temp["parsed_date"] - pd.to_timedelta(temp["parsed_date"].dt.day_of_week, unit="D")
    ).dt.strftime("%Y-%m-%d")

    trend_rows: List[Dict[str, Any]] = []
    for week, group in temp.groupby("week", sort=True):
        trend_rows.append(
            {
                "week": str(week),
                "total": int(len(group)),
                "positive": int((group["sentiment"] == "positive").sum()),
                "neutral": int((group["sentiment"] == "neutral").sum()),
                "negative": int((group["sentiment"] == "negative").sum()),
                "urgent": int(group["urgent"].astype(bool).sum()),
            }
        )
    return trend_rows


def _build_department_table(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build per-department sentiment and urgency breakdown."""
    stats: Dict[str, Dict[str, int]] = {
        dept: {"total": 0, "positive": 0, "neutral": 0, "negative": 0, "urgent": 0}
        for dept in config.DEPARTMENTS
    }

    for _, row in df.iterrows():
        sent = str(row.get("sentiment", "neutral"))
        is_urgent = bool(row.get("urgent", False))
        for dept in _extract_row_departments(row):
            if dept not in stats:
                stats[dept] = {
                    "total": 0,
                    "positive": 0,
                    "neutral": 0,
                    "negative": 0,
                    "urgent": 0,
                }
            stats[dept]["total"] += 1
            if sent in ("positive", "neutral", "negative"):
                stats[dept][sent] += 1
            if is_urgent:
                stats[dept]["urgent"] += 1

    rows: List[Dict[str, Any]] = []
    for dept, counts in stats.items():
        total = counts["total"]
        if total == 0:
            continue
        neg_rate = round((counts["negative"] / total) * 100, 1)
        rows.append(
            {
                "department": dept,
                "total": total,
                "positive": counts["positive"],
                "neutral": counts["neutral"],
                "negative": counts["negative"],
                "urgent": counts["urgent"],
                "negative_rate": neg_rate,
                "owner": config.DEPT_OWNERS.get(dept, config.DEPT_OWNERS["General"]),
            }
        )

    rows.sort(key=lambda r: (-r["urgent"], -r["negative_rate"], -r["total"]))
    return rows


def _generate_three_actions(
    urgent_count: int,
    dept_table: List[Dict[str, Any]],
    top_complaints: List[Dict[str, Any]],
    top_praises: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Generate EXACTLY 3 template-based recommended actions (safety first)."""
    actions: List[Dict[str, str]] = []

    # Action 1: ALWAYS prioritize patient-safety / urgent feedback if present.
    if urgent_count > 0:
        urgent_depts = [d for d in dept_table if d["urgent"] > 0]
        top_urgent_dept = urgent_depts[0]["department"] if urgent_depts else "Emergency"
        top_urgent_n = urgent_depts[0]["urgent"] if urgent_depts else urgent_count
        actions.append(
            {
                "priority": "P1 - Patient Safety",
                "title": f"Immediate safety audit in {top_urgent_dept}",
                "action": (
                    f"Review all {urgent_count} urgent alerts ({top_urgent_n} involving "
                    f"{top_urgent_dept}), verify incident logs, and contact affected "
                    "patients within the 1-hour SLA."
                ),
                "owner": config.SAFETY_OWNER,
                "deadline": "Within 24 hours (initial contact within 1 hour)",
            }
        )

    # Action 2: Address department with the highest negative feedback volume/rate.
    neg_depts = [d for d in dept_table if d["negative"] > 0]
    neg_depts.sort(key=lambda r: (-r["negative"], -r["negative_rate"]))
    if neg_depts:
        worst = neg_depts[0]
        complaint_hint = (
            f" focusing on '{top_complaints[0]['term']}'"
            if top_complaints
            else ""
        )
        actions.append(
            {
                "priority": "P2 - Service Recovery",
                "title": f"Reduce negative complaints in {worst['department']}",
                "action": (
                    f"Launch a targeted workflow fix for {worst['department']} "
                    f"({worst['negative']} negative items, {worst['negative_rate']:.1f}% "
                    f"negative rate){complaint_hint} and close the loop with affected patients."
                ),
                "owner": worst["owner"],
                "deadline": "Within 7 days",
            }
        )

    # Action 3: Secondary complaint area OR sustain what patients praise most.
    used_titles = {a["title"] for a in actions}
    second_neg = next(
        (
            d
            for d in neg_depts[1:]
            if f"Improve patient experience in {d['department']}" not in used_titles
        ),
        None,
    )
    if second_neg and len(actions) < 3:
        actions.append(
            {
                "priority": "P3 - Quality Improvement",
                "title": f"Improve patient experience in {second_neg['department']}",
                "action": (
                    f"Conduct a quick root-cause huddle in {second_neg['department']} "
                    f"({second_neg['negative']} negative mentions) and set a weekly KPI "
                    "target to cut negative feedback by 20% next month."
                ),
                "owner": second_neg["owner"],
                "deadline": "Within 14 days",
            }
        )

    # Guarantee EXACTLY 3 actions even on tiny, empty, or all-positive datasets.
    praise_hint = top_praises[0]["term"] if top_praises else "positive care practices"
    fallback_templates: List[Dict[str, str]] = [
        {
            "priority": "P3 - Reinforce Strengths",
            "title": "Recognize teams and replicate top practices",
            "action": (
                f"Share patient praise highlighting '{praise_hint}' during shift huddles "
                "and standardize the checklist across all hospital wards."
            ),
            "owner": config.DEPT_OWNERS["General"],
            "deadline": "Within 14 days",
        },
        {
            "priority": "P3 - Continuous Monitoring",
            "title": "Maintain weekly patient-safety feedback review",
            "action": (
                "Keep automated monitoring active across portal, kiosk, SMS, and survey "
                "channels and verify SLA compliance every Monday."
            ),
            "owner": config.SAFETY_OWNER,
            "deadline": "Within 30 days",
        },
        {
            "priority": "P3 - Data Quality",
            "title": "Expand feedback collection coverage",
            "action": (
                "Encourage post-visit SMS/kiosk responses across all departments to "
                "improve visibility and detect emerging issues earlier."
            ),
            "owner": config.DEPT_OWNERS["General"],
            "deadline": "Within 30 days",
        },
    ]

    for template in fallback_templates:
        if len(actions) >= 3:
            break
        actions.append(template)

    return actions[:3]


def build_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Build a complete summary report dictionary from feedback records."""
    if df is None or df.empty:
        return {
            "app_name": config.APP_NAME,
            "disclaimer": config.DISCLAIMER,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "totals": {
                "total": 0,
                "urgent": 0,
                "urgent_rate": 0.0,
            },
            "sentiment_split": {
                s: {"count": 0, "pct": 0.0} for s in config.SENTIMENTS
            },
            "department_table": [],
            "urgent_count": 0,
            "urgent_cases": [],
            "weekly_trend": [],
            "top_complaints": [],
            "top_praises": [],
            "recommended_actions": _generate_three_actions(0, [], [], []),
        }

    work = df.copy()
    if "sentiment" not in work.columns:
        work["sentiment"] = "neutral"
    if "urgent" not in work.columns:
        work["urgent"] = False
    if "text" not in work.columns:
        work["text"] = ""

    total = len(work)
    urgent_mask = work["urgent"].astype(bool)
    urgent_count = int(urgent_mask.sum())

    sentiment_split: Dict[str, Dict[str, Any]] = {}
    for sent in config.SENTIMENTS:
        cnt = int((work["sentiment"] == sent).sum())
        pct = round((cnt / total) * 100, 1) if total else 0.0
        sentiment_split[sent] = {"count": cnt, "pct": pct}

    dept_table = _build_department_table(work)
    weekly_trend = _build_weekly_trend(work)

    complaint_texts = (
        work.loc[(work["sentiment"] == "negative") | urgent_mask, "text"]
        .dropna()
        .astype(str)
        .tolist()
    )
    praise_texts = (
        work.loc[work["sentiment"] == "positive", "text"]
        .dropna()
        .astype(str)
        .tolist()
    )
    top_complaints = _top_terms_by_frequency(complaint_texts, top_n=5)
    top_praises = _top_terms_by_frequency(praise_texts, top_n=5)

    urgent_cases: List[Dict[str, Any]] = []
    for _, row in work.loc[urgent_mask].head(10).iterrows():
        urgent_cases.append(
            {
                "text": str(row.get("text", "")),
                "departments": _extract_row_departments(row),
                "date": str(row.get("date", "N/A")),
            }
        )

    recommended_actions = _generate_three_actions(
        urgent_count=urgent_count,
        dept_table=dept_table,
        top_complaints=top_complaints,
        top_praises=top_praises,
    )

    return {
        "app_name": config.APP_NAME,
        "disclaimer": config.DISCLAIMER,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "totals": {
            "total": int(total),
            "urgent": urgent_count,
            "urgent_rate": round((urgent_count / total) * 100, 1) if total else 0.0,
        },
        "sentiment_split": sentiment_split,
        "department_table": dept_table,
        "urgent_count": urgent_count,
        "urgent_cases": urgent_cases,
        "weekly_trend": weekly_trend,
        "top_complaints": top_complaints,
        "top_praises": top_praises,
        "recommended_actions": recommended_actions,
    }


def report_to_markdown(report: Dict[str, Any]) -> str:
    """Format a report dictionary returned by `build_report()` as Markdown."""
    lines: List[str] = [
        f"# {report.get('app_name', config.APP_NAME)} — Summary Report",
        "",
        f"> **Disclaimer:** {report.get('disclaimer', config.DISCLAIMER)}",
        "",
        f"**Generated:** {report.get('generated_at', '')}",
        "",
        "## Overview",
        "",
        f"- **Total Feedback:** {report['totals']['total']}",
        f"- **Urgent / Patient-Safety Alerts:** {report['urgent_count']} "
        f"({report['totals']['urgent_rate']:.1f}%)",
        "",
        "### Sentiment Split",
        "",
        "| Sentiment | Count | Percentage |",
        "|---|---:|---:|",
    ]

    for sent in config.SENTIMENTS:
        sdata = report["sentiment_split"].get(sent, {"count": 0, "pct": 0.0})
        lines.append(f"| {sent.capitalize()} | {sdata['count']} | {sdata['pct']:.1f}% |")

    lines.extend(["", "## Department Sentiment Breakdown", ""])
    if report["department_table"]:
        lines.append(
            "| Department | Total | Positive | Neutral | Negative | Urgent | Neg Rate | Owner |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for row in report["department_table"]:
            lines.append(
                f"| {row['department']} | {row['total']} | {row['positive']} | "
                f"{row['neutral']} | {row['negative']} | {row['urgent']} | "
                f"{row['negative_rate']:.1f}% | {row['owner']} |"
            )
    else:
        lines.append("_No department data available._")

    lines.extend(["", "## Weekly Trend", ""])
    if report["weekly_trend"]:
        lines.append("| Week Starting | Total | Positive | Neutral | Negative | Urgent |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for wk in report["weekly_trend"]:
            lines.append(
                f"| {wk['week']} | {wk['total']} | {wk['positive']} | "
                f"{wk['neutral']} | {wk['negative']} | {wk['urgent']} |"
            )
    else:
        lines.append("_No date information provided for weekly trends._")

    lines.extend(["", "## Top 5 Complaints & Top 5 Praises", ""])
    lines.append("### Top 5 Complaints")
    if report["top_complaints"]:
        for i, item in enumerate(report["top_complaints"], 1):
            lines.append(f"{i}. `{item['term']}` ({item['count']} mentions)")
    else:
        lines.append("_None detected._")

    lines.extend(["", "### Top 5 Praises"])
    if report["top_praises"]:
        for i, item in enumerate(report["top_praises"], 1):
            lines.append(f"{i}. `{item['term']}` ({item['count']} mentions)")
    else:
        lines.append("_None detected._")

    lines.extend(["", "## 3 Recommended Actions", ""])
    for idx, action in enumerate(report["recommended_actions"], 1):
        lines.append(f"### {idx}. [{action['priority']}] {action['title']}")
        lines.append(f"- **Action:** {action['action']}")
        lines.append(f"- **Owner:** {action['owner']}")
        lines.append(f"- **Deadline:** {action['deadline']}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
