"""Keyword and topic extraction using TF-IDF (unigrams + bigrams) and RAKE-style phrases.

Works completely offline. Supports optional `wordcloud` rendering when installed,
with a clean fallback flag so the dashboard can show a Plotly bar chart instead.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

import config
from preprocess import STOPWORD_SET, clean_text, tokenize

logger = logging.getLogger(__name__)


def has_wordcloud() -> bool:
    """Return True if the optional `wordcloud` package is installed."""
    try:
        import wordcloud  # noqa: F401

        return True
    except ImportError:
        return False


def _rake_candidate_phrases(text: str) -> List[str]:
    """Split cleaned text on stopwords to extract short RAKE-style phrases."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    phrases: List[str] = []
    current: List[str] = []
    for token in cleaned.split():
        # Stop on stopwords except negations, which carry crucial meaning.
        if token in STOPWORD_SET or len(token) <= 1:
            if current:
                phrases.append(" ".join(current[:3]))
                current = []
        else:
            current.append(token)
    if current:
        phrases.append(" ".join(current[:3]))
    return phrases


def extract_feedback_keywords(text: str, top_n: int = 5) -> List[str]:
    """Extract up to `top_n` salient keywords/phrases from a single feedback item.

    Uses a lightweight RAKE-style phrase scorer: words that co-occur in multi-word
    phrases receive higher scores, prioritizing meaningful clinical terms like
    "wrong dose" or "call button ignored" over generic single words.
    """
    phrases = _rake_candidate_phrases(text)
    if not phrases:
        return []

    word_freq: Counter[str] = Counter()
    word_degree: Counter[str] = Counter()

    for phrase in phrases:
        words = phrase.split()
        degree = len(words) - 1
        for w in words:
            word_freq[w] += 1
            word_degree[w] += degree

    word_score: Dict[str, float] = {
        w: (word_degree[w] + freq) / freq for w, freq in word_freq.items()
    }

    phrase_scores: Dict[str, float] = {}
    for phrase in phrases:
        # Keep phrases readable (1-3 words).
        words = phrase.split()
        score = sum(word_score[w] for w in words)
        phrase_scores[phrase] = max(phrase_scores.get(phrase, 0.0), score)

    ranked = sorted(
        phrase_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [phrase for phrase, _ in ranked[:top_n]]


def _extract_top_keywords_pure_python(
    cleaned_texts: Sequence[str],
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """Pure-Python TF-IDF (unigrams + bigrams) fallback when sklearn is unavailable."""
    import math

    n_docs = len(cleaned_texts)
    if n_docs == 0:
        return []

    min_df = 2 if n_docs >= 10 else 1
    doc_freq: Counter[str] = Counter()
    doc_tfs: List[Dict[str, float]] = []

    for txt in cleaned_texts:
        tokens = [
            tok for tok in txt.split() if tok not in STOPWORD_SET and len(tok) > 1
        ]
        terms = list(tokens)
        terms.extend(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
        if not terms:
            continue
        counts = Counter(terms)
        total = sum(counts.values())
        doc_tfs.append({term: (1.0 + math.log(cnt)) / total for term, cnt in counts.items()})
        for term in counts:
            doc_freq[term] += 1

    if not doc_tfs:
        return []

    scores: Dict[str, float] = {}
    for term, df in doc_freq.items():
        if df < min_df:
            continue
        idf = math.log((1 + n_docs) / (1 + df)) + 1.0
        mean_tf = sum(tf_map.get(term, 0.0) for tf_map in doc_tfs) / n_docs
        scores[term] = mean_tf * idf

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(term, round(float(score), 4)) for term, score in ranked[:top_n]]


def extract_top_keywords(
    texts: Sequence[str],
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """Return top-N unigram/bigram keywords ranked by mean TF-IDF score."""
    cleaned_texts = [clean_text(t) for t in texts if isinstance(t, str) and t.strip()]
    if not cleaned_texts:
        return []

    # Lazy import keeps single-feedback RAKE extraction lightweight and falls
    # back cleanly to pure-Python TF-IDF if scikit-learn cannot load.
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception as exc:
        logger.warning("Using pure-Python TF-IDF fallback (%s).", exc)
        return _extract_top_keywords_pure_python(cleaned_texts, top_n=top_n)

    # Use min_df=1 on tiny subsets so small filters never fail.
    min_df = 2 if len(cleaned_texts) >= 10 else 1
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=list(STOPWORD_SET),
        min_df=min_df,
        max_features=2000,
        sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform(cleaned_texts)
    except ValueError:
        # Happens when every document only contained stopwords.
        return []

    scores = matrix.mean(axis=0).A1
    features = vectorizer.get_feature_names_out()
    pairs = sorted(
        zip(features.tolist(), scores.tolist()),
        key=lambda item: (-item[1], item[0]),
    )
    return [(term, round(float(score), 4)) for term, score in pairs[:top_n]]


def _rows_for_department(df: pd.DataFrame, dept: str) -> pd.DataFrame:
    """Filter rows belonging to a department across both CSV and analyzer schemas."""
    col = config.dept_to_col(dept)
    if col in df.columns:
        return df[df[col] == 1]

    if "departments" in df.columns:
        def has_dept(val: object) -> bool:
            if isinstance(val, (list, tuple, set)):
                return dept in val
            if isinstance(val, str):
                parts = [p.strip() for p in val.split(",") if p.strip()]
                return dept in parts
            return False

        return df[df["departments"].apply(has_dept)]

    return df.iloc[0:0]


def keywords_by_department(
    df: pd.DataFrame,
    top_n: int = 8,
) -> Dict[str, List[Tuple[str, float]]]:
    """Compute top-N TF-IDF keywords for each configured hospital department."""
    result: Dict[str, List[Tuple[str, float]]] = {}
    if "text" not in df.columns or df.empty:
        return {dept: [] for dept in config.DEPARTMENTS}

    for dept in config.DEPARTMENTS:
        dept_df = _rows_for_department(df, dept)
        texts = dept_df["text"].dropna().astype(str).tolist()
        result[dept] = extract_top_keywords(texts, top_n=top_n)
    return result


def get_word_frequencies(
    texts: Sequence[str],
    top_n: int = 50,
) -> Dict[str, int]:
    """Return raw token frequencies suitable for a word cloud or bar chart."""
    counter: Counter[str] = Counter()
    for text in texts:
        for token in tokenize(text, remove_stopwords=True, keep_negations=True):
            counter[token] += 1
    return dict(counter.most_common(top_n))


def generate_wordcloud_figure(freqs: Dict[str, int]) -> Optional[object]:
    """Build a matplotlib Figure containing a word cloud if installed.

    Returns None when the optional `wordcloud` package is unavailable so
    callers can gracefully display a Plotly bar chart instead.
    """
    if not freqs or not has_wordcloud():
        return None

    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="teal",
        max_words=60,
        random_state=config.RANDOM_SEED,
    ).generate_from_frequencies(freqs)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout()
    return fig
