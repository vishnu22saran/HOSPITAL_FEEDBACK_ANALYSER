"""Unit tests for text preprocessing in preprocess.py."""

from preprocess import clean_text, tokenize


def test_clean_removes_urls_emails_and_phones() -> None:
    raw = (
        "Check https://example.com or www.hospital.org, email me at "
        "patient@example.com or call 555-123-4567 about billing."
    )
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "patient" not in cleaned
    assert "555" not in cleaned
    assert "billing" in cleaned


def test_clean_normalizes_elongations_and_typos() -> None:
    raw = "The docter was sooo slowww and the foood was baaad"
    cleaned = clean_text(raw)
    assert "doctor" in cleaned
    assert "so " in f"{cleaned} "
    assert "slow" in cleaned
    assert "food" in cleaned
    assert "bad" in cleaned


def test_clean_expands_contractions_preserving_negations() -> None:
    raw = "The nurse wasn't helpful and I don't think it's clean."
    cleaned = clean_text(raw)
    assert "was not" in cleaned
    assert "do not" in cleaned
    assert "it is" in cleaned


def test_tokenize_keeps_negations_and_drops_stopwords() -> None:
    tokens = tokenize("The room was not clean and I never had no help.")
    assert "not" in tokens
    assert "never" in tokens
    assert "no" in tokens
    assert "the" not in tokens
    assert "and" not in tokens
    assert "clean" in tokens


def test_clean_handles_empty_and_none() -> None:
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]
