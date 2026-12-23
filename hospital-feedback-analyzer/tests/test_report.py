"""Unit tests for report generation in report.py."""

import pandas as pd

import config
from report import build_report, report_to_markdown


def test_report_has_exact_three_actions_safety_first() -> None:
    df = pd.DataFrame(
        [
            {
                "text": "Pharmacy gave me the wrong dose and I had an allergic reaction.",
                "sentiment": "negative",
                "departments": ["Pharmacy"],
                "urgent": True,
                "date": "2026-12-01",
            },
            {
                "text": "Billing overcharged me for my lab test.",
                "sentiment": "negative",
                "departments": ["Billing"],
                "urgent": False,
                "date": "2026-12-02",
            },
            {
                "text": "The nurse was very kind and attentive.",
                "sentiment": "positive",
                "departments": ["Nursing"],
                "urgent": False,
                "date": "2026-12-03",
            },
        ]
    )
    report = build_report(df)
    assert report["totals"]["total"] == 3
    assert report["urgent_count"] == 1
    assert len(report["recommended_actions"]) == 3
    assert "safety" in report["recommended_actions"][0]["priority"].lower()
    assert report["recommended_actions"][0]["owner"] == config.SAFETY_OWNER
    for action in report["recommended_actions"]:
        assert action["owner"]
        assert action["deadline"]


def test_report_exact_three_actions_on_empty_dataframe() -> None:
    report = build_report(pd.DataFrame())
    assert report["totals"]["total"] == 0
    assert len(report["recommended_actions"]) == 3


def test_report_to_markdown_includes_sections_and_disclaimer() -> None:
    df = pd.DataFrame(
        [
            {
                "text": "The doctor was thorough and helpful.",
                "sentiment": "positive",
                "dept_doctors": 1,
                "urgent": 0,
                "date": "2026-12-05",
            },
            {
                "text": "Waited 4 hours with poor communication.",
                "sentiment": "negative",
                "dept_waiting_time": 1,
                "urgent": 0,
                "date": "2026-12-06",
            },
        ]
    )
    report = build_report(df)
    md = report_to_markdown(report)
    assert config.DISCLAIMER in md
    assert "## Department Sentiment Breakdown" in md
    assert "## Weekly Trend" in md
    assert "## Top 5 Complaints & Top 5 Praises" in md
    assert "## 3 Recommended Actions" in md
