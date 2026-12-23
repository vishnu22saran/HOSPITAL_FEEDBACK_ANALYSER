"""Unit tests for SQLite permanent storage and privacy helpers in database.py."""

from pathlib import Path

import database as db
from pdf_report import map_to_core_departments


def test_mask_pii_redacts_email_and_phone() -> None:
    raw = "Please call 555-234-5678 or email john.doe@example.com about billing."
    masked, redacted = db.mask_pii(raw)
    assert redacted is True
    assert "555-234-5678" not in masked
    assert "john.doe@example.com" not in masked
    assert "[phone removed]" in masked
    assert "[email removed]" in masked
    assert "billing" in masked


def test_insert_appends_unique_ids_without_overwriting(tmp_path: Path) -> None:
    db_path = tmp_path / "test_feedback.db"
    db.init_db(db_path)

    r1 = db.insert_feedback(
        {
            "patient_name": "",
            "text": "The nurse was very caring.",
            "departments": ["Nursing"],
            "core_departments": ["Nursing Care"],
            "sentiment": "positive",
        },
        db_path=db_path,
    )
    r2 = db.insert_feedback(
        {
            "patient_name": "Asha",
            "text": "Billing was very slow today.",
            "departments": ["Billing", "Waiting Time"],
            "core_departments": ["Billing & Administration"],
            "sentiment": "negative",
        },
        db_path=db_path,
    )

    assert r1["id"] == "FB-0001"
    assert r2["id"] == "FB-0002"
    assert r1["patient_name"] == "Anonymous"
    assert r2["patient_name"] == "Asha"

    loaded = db.load_all_feedback(db_path)
    assert len(loaded) == 2
    assert set(loaded["id"]) == {"FB-0001", "FB-0002"}


def test_clear_preserves_initialized_flag_and_id_monotonicity(tmp_path: Path) -> None:
    db_path = tmp_path / "test_feedback.db"
    db.init_db(db_path)
    r1 = db.insert_feedback(
        {
            "text": "Clean room.",
            "departments": ["Cleanliness/Facilities"],
            "core_departments": ["Cleanliness & Facilities"],
            "sentiment": "positive",
        },
        db_path=db_path,
    )
    assert r1["id"] == "FB-0001"

    db.clear_all_feedback(db_path)
    assert db.count_feedback(db_path) == 0
    assert db.is_initialized(db_path) is True

    r2 = db.insert_feedback(
        {
            "text": "Helpful pharmacist.",
            "departments": ["Pharmacy"],
            "core_departments": ["Pharmacy & Diagnostics"],
            "sentiment": "positive",
        },
        db_path=db_path,
    )
    assert r2["id"] == "FB-0002"


def test_unclassified_department_handled_honestly() -> None:
    assert map_to_core_departments(["General"]) == ["Unclassified"]
    assert map_to_core_departments([]) == ["Unclassified"]
    assert map_to_core_departments(["Nursing", "Doctors"]) == ["Nursing Care"]
