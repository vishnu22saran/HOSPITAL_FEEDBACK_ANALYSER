"""Text preprocessing utilities for hospital patient feedback.

Normalizes noisy user input (URLs, emails, phone numbers, repeated letters,
contractions, typos) while intentionally preserving negations such as "not",
"never", and "no" so sentiment and safety signals are not lost.
"""

from __future__ import annotations

import logging
import re
from typing import List, Set

import config

logger = logging.getLogger(__name__)

# Pre-compiled regex patterns keep batch preprocessing fast on CPU.
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}"
)
_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
_NON_ALPHA_NUM_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

_NEGATION_SET: Set[str] = set(config.NEGATIONS)
_DOUBLE_LETTER_SET: Set[str] = set(config.DOUBLE_LETTER_WORDS)

# Build the stopword set strictly without negations.
_BASE_STOPWORDS: Set[str] = set(config.STOPWORDS) - _NEGATION_SET


def _load_stopwords() -> Set[str]:
    """Return stopwords, augmenting with local NLTK stopwords if cached.

    Never attempts an internet download so the project stays offline-friendly.
    """
    stopwords = set(_BASE_STOPWORDS)
    try:
        from nltk.corpus import stopwords as nltk_stopwords

        # Only works if the corpus is already downloaded locally.
        stopwords.update(w.lower() for w in nltk_stopwords.words("english"))
    except Exception:
        # Safe fallback to the curated stopword list in config.py.
        pass
    return stopwords - _NEGATION_SET


STOPWORD_SET: Set[str] = _load_stopwords()


def _normalize_elongations(word: str) -> str:
    """Collapse 3+ repeated characters while keeping valid double letters.

    Examples:
        "sooo" -> "so"
        "noooo" -> "no"
        "baaad" -> "bad"
        "gooood" -> "good"
        "foood" -> "food"
    """
    if not _REPEATED_CHAR_RE.search(word):
        return word

    single = _REPEATED_CHAR_RE.sub(r"\1", word)
    double = _REPEATED_CHAR_RE.sub(r"\1\1", word)

    if double in _DOUBLE_LETTER_SET:
        return double
    if single in _DOUBLE_LETTER_SET:
        return single
    # Default: collapsing to a single char handles "sooo" -> "so" cleanly.
    return single


def _expand_contractions(text: str) -> str:
    """Expand common English contractions (e.g. "don't" -> "do not")."""
    # Normalize curly apostrophes from phones/browsers first.
    normalized = text.replace("\u2019", "'").replace("`", "'")
    for contraction, expansion in config.CONTRACTIONS.items():
        pattern = r"\b" + re.escape(contraction) + r"\b"
        normalized = re.sub(pattern, expansion, normalized)
    return normalized


def clean_text(text: str) -> str:
    """Clean and normalize a single feedback string for ML and rules.

    Steps:
        1. Lowercase and handle non-string inputs safely.
        2. Remove URLs, email addresses, and phone numbers.
        3. Expand contractions so negations become explicit ("wasn't" -> "was not").
        4. Strip punctuation (hyphens become spaces).
        5. Normalize elongated letters ("sooo" -> "so") and common typos.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower().strip()
    if not cleaned:
        return ""

    # Remove PII/noise before punctuation stripping so delimiters match cleanly.
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(" ", cleaned)

    cleaned = _expand_contractions(cleaned)
    cleaned = cleaned.replace("-", " ")
    cleaned = _NON_ALPHA_NUM_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    normalized_tokens: List[str] = []
    for token in cleaned.split():
        token = _normalize_elongations(token)
        token = config.TYPO_MAP.get(token, token)
        normalized_tokens.append(token)

    result = " ".join(normalized_tokens)
    return _MULTI_SPACE_RE.sub(" ", result).strip()


def tokenize(
    text: str,
    remove_stopwords: bool = True,
    keep_negations: bool = True,
) -> List[str]:
    """Clean and split text into word tokens.

    Args:
        text: Raw patient feedback text.
        remove_stopwords: Drop common low-information words if True.
        keep_negations: Preserve negation words ("not", "never", "no", etc.)
            even when removing stopwords.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens = cleaned.split()
    if not remove_stopwords:
        return tokens

    active_stopwords = STOPWORD_SET if keep_negations else (STOPWORD_SET | _NEGATION_SET)
    return [tok for tok in tokens if tok not in active_stopwords and len(tok) > 1]
