"""Unit tests for HospitalFeedbackAnalyzer in analyzer.py."""

import warnings
from pathlib import Path

import pandas as pd

import config
from analyzer import HospitalFeedbackAnalyzer

EXPECTED_KEYS = {
    "text",
    "sentiment",
    "confidence",
    "departments",
    "urgent",
    "urgency_score",
    "keywords",
    "priority",
    "owner",
    "respond_within_hours",
    "model",
}


def test_output_schema_in_fallback_mode(tmp_path: Path) -> None:
    empty_dir = tmp_path / "no_models_here"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        analyzer = HospitalFeedbackAnalyzer(models_dir=empty_dir)
        assert any("rule-baseline" in str(w.message) for w in caught)

    assert analyzer.mode == "rule-baseline"
    result = analyzer.predict("The nurse was kind but billing overcharged me")
    assert set(result.keys()) == EXPECTED_KEYS
    assert result["sentiment"] in config.SENTIMENTS
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["departments"], list) and len(result["departments"]) >= 1
    assert isinstance(result["urgent"], bool)
    assert 0.0 <= result["urgency_score"] <= 1.0
    assert isinstance(result["keywords"], list)
    assert result["respond_within_hours"] in (1, 24, 72)
    assert result["model"] == "rule-baseline"


def test_wrong_dose_is_flagged_urgent_and_not_positive() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyzer = HospitalFeedbackAnalyzer(use_rules_only=True)

    res = analyzer.predict("Thank you for being nice, but pharmacy gave me the wrong dose!")
    assert res["urgent"] is True
    assert res["sentiment"] != "positive"
    assert res["priority"] == "urgent"
    assert res["respond_within_hours"] == 1
    assert "Pharmacy" in res["departments"]


def test_multiple_safety_patterns_trigger_urgency() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyzer = HospitalFeedbackAnalyzer(use_rules_only=True)

    urgent_samples = [
        "My mother fell out of bed because there was no bed rail.",
        "I got an infection from the unsterilized room.",
        "Waited 5 hours in the ER and nobody helped me while screaming in pain.",
        "Discharged with no discharge instructions at all.",
        "Staff yelled at me and was verbally abusive.",
    ]
    for sample in urgent_samples:
        res = analyzer.predict(sample)
        assert res["urgent"] is True, f"Expected urgent=True for: {sample}"


def test_predict_batch_returns_dataframe() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyzer = HospitalFeedbackAnalyzer(use_rules_only=True)

    df = analyzer.predict_batch(
        [
            "The food was delicious and warm.",
            "Billing charged a hidden fee.",
        ]
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert EXPECTED_KEYS.issubset(set(df.columns))
