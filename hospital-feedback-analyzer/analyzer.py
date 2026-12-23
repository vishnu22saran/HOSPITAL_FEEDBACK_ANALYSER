"""Core inference engine for the Hospital Feedback Analyzer.

Loads trained scikit-learn models when available and automatically falls back
to transparent rule-based keywords (with a visible warning) if models are
missing or disabled. For patient safety, ML urgency and keyword urgency rules
are OR-combined so either signal can raise an urgent alert.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import config
from keywords import extract_feedback_keywords
from preprocess import clean_text, tokenize

logger = logging.getLogger(__name__)

_POSITIVE_SET = set(config.POSITIVE_WORDS)
_NEGATIVE_SET = set(config.NEGATIVE_WORDS)
_NEGATION_SET = set(config.NEGATIONS)


def _match_phrase(cleaned_text: str, phrase: str) -> bool:
    """Match a keyword or phrase on word boundaries inside cleaned text."""
    pattern = r"\b" + re.escape(phrase) + r"\b"
    return re.search(pattern, cleaned_text) is not None


class HospitalFeedbackAnalyzer:
    """Analyze patient feedback for sentiment, departments, urgency, and SLA.

    Attributes:
        mode: Either "ml" when trained joblib models are loaded, or
            "rule-baseline" when running in keyword fallback mode.
    """

    def __init__(
        self,
        models_dir: Path = config.MODELS_DIR,
        use_rules_only: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.sentiment_model: Optional[Any] = None
        self.dept_model: Optional[Any] = None
        self.urgency_model: Optional[Any] = None
        self.urgency_threshold: float = 0.50
        self.mode: str = "rule-baseline"

        if use_rules_only:
            self._warn_fallback("Rule-based fallback mode requested explicitly.")
            return

        self._try_load_models()

    def _warn_fallback(self, reason: str) -> None:
        msg = (
            f"{reason} Falling back to 'rule-baseline' mode. "
            "Run 'python train.py --data data/feedback.csv' for ML predictions."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    def _try_load_models(self) -> None:
        """Attempt to load all saved model artifacts; warn and fall back if absent."""
        sent_path = self.models_dir / config.SENTIMENT_MODEL_PATH.name
        dept_path = self.models_dir / config.DEPT_MODEL_PATH.name
        urg_path = self.models_dir / config.URGENCY_MODEL_PATH.name
        thr_path = self.models_dir / config.URGENCY_THRESHOLD_PATH.name

        missing = [p.name for p in (sent_path, dept_path, urg_path) if not p.exists()]
        if missing:
            self._warn_fallback(
                f"Missing trained model file(s) in '{self.models_dir}': {', '.join(missing)}."
            )
            return

        try:
            self.sentiment_model = joblib.load(sent_path)
            self.dept_model = joblib.load(dept_path)
            self.urgency_model = joblib.load(urg_path)
            if thr_path.exists():
                thr_data = joblib.load(thr_path)
                if isinstance(thr_data, dict):
                    self.urgency_threshold = float(thr_data.get("threshold", 0.50))
                else:
                    self.urgency_threshold = float(thr_data)
            self.mode = "ml"
            logger.info(
                "Loaded ML models from %s (urgency threshold=%.2f).",
                self.models_dir,
                self.urgency_threshold,
            )
        except Exception as exc:
            self.sentiment_model = None
            self.dept_model = None
            self.urgency_model = None
            self.mode = "rule-baseline"
            self._warn_fallback(f"Failed to load ML models ({exc}).")

    # ------------------------------------------------------------------
    # Rule-based helpers (also used to augment ML urgency for safety)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_urgency_rules(cleaned_text: str) -> Tuple[bool, List[str]]:
        """Check whether any patient-safety urgency phrase appears in text."""
        hits = [
            phrase
            for phrase in config.URGENCY_KEYWORDS
            if _match_phrase(cleaned_text, phrase)
        ]
        return bool(hits), hits

    @staticmethod
    def _predict_departments_rules(cleaned_text: str) -> List[str]:
        """Detect mentioned departments using config.DEPT_KEYWORDS."""
        matched: List[str] = []
        for dept, kw_list in config.DEPT_KEYWORDS.items():
            if any(_match_phrase(cleaned_text, kw) for kw in kw_list):
                matched.append(dept)
        return matched

    @staticmethod
    def _predict_sentiment_rules(cleaned_text: str) -> Tuple[str, float]:
        """Score sentiment using positive/negative lexicon with negation flipping."""
        tokens = tokenize(cleaned_text, remove_stopwords=True, keep_negations=True)
        pos_score = 0.0
        neg_score = 0.0

        for idx, tok in enumerate(tokens):
            negated = idx > 0 and tokens[idx - 1] in _NEGATION_SET
            if tok in _POSITIVE_SET:
                if negated:
                    neg_score += 1.0
                else:
                    pos_score += 1.0
            elif tok in _NEGATIVE_SET:
                if negated:
                    pos_score += 0.5
                else:
                    neg_score += 1.0

        total = pos_score + neg_score
        if total == 0:
            return "neutral", 0.55

        if pos_score > neg_score:
            conf = min(0.95, 0.55 + 0.40 * (pos_score - neg_score) / total)
            return "positive", round(conf, 4)
        if neg_score > pos_score:
            conf = min(0.95, 0.55 + 0.40 * (neg_score - pos_score) / total)
            return "negative", round(conf, 4)
        return "neutral", 0.50

    @staticmethod
    def _assign_sla_and_owner(
        sentiment: str,
        urgent: bool,
        departments: List[str],
    ) -> Tuple[str, str, int]:
        """Map prediction outcome to priority tier, owner role, and SLA hours."""
        if urgent:
            sla = config.SLA_TABLE["urgent"]
            owner = config.SAFETY_OWNER
        elif sentiment == "negative":
            sla = config.SLA_TABLE["negative"]
            primary = departments[0] if departments else "General"
            owner = config.DEPT_OWNERS.get(primary, config.DEPT_OWNERS["General"])
        else:
            sla = config.SLA_TABLE["other"]
            primary = departments[0] if departments else "General"
            owner = config.DEPT_OWNERS.get(primary, config.DEPT_OWNERS["General"])

        return str(sla["label"]), owner, int(sla["respond_within_hours"])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(self, text: str) -> Dict[str, Any]:
        """Analyze a single patient feedback message and return a structured dict."""
        raw_text = "" if text is None else str(text).strip()
        cleaned = clean_text(raw_text)

        rule_urgent, rule_hits = self._check_urgency_rules(cleaned)

        if self.mode == "ml" and self.sentiment_model is not None:
            # Sentiment with calibrated Logistic Regression probabilities
            sent_probs = self.sentiment_model.predict_proba([raw_text])[0]
            sent_classes = list(self.sentiment_model.classes_)
            best_idx = int(np.argmax(sent_probs))
            sentiment = str(sent_classes[best_idx])
            confidence = float(sent_probs[best_idx])

            # Multi-label departments via OneVsRest LinearSVC
            dept_bin = self.dept_model.predict([raw_text])[0]
            departments = [
                dept
                for dept, flag in zip(config.DEPARTMENTS, dept_bin)
                if int(flag) == 1
            ]
            # Fall back to keyword department detection if ML returns empty.
            if not departments:
                departments = self._predict_departments_rules(cleaned)

            # Urgency probability from Logistic Regression
            ml_urgency_score = float(self.urgency_model.predict_proba([raw_text])[0][1])
            ml_urgent = ml_urgency_score >= self.urgency_threshold
        else:
            sentiment, confidence = self._predict_sentiment_rules(cleaned)
            departments = self._predict_departments_rules(cleaned)
            ml_urgency_score = 0.10 if not rule_urgent else 0.90
            ml_urgent = False

        # Safety-first OR logic: either ML OR keyword rule flags urgency.
        urgent = bool(ml_urgent or rule_urgent)
        if rule_urgent:
            urgency_score = max(ml_urgency_score, min(0.99, 0.82 + 0.05 * len(rule_hits)))
        else:
            urgency_score = ml_urgency_score

        # Maintain label consistency: urgent safety feedback is never positive.
        if urgent and sentiment == "positive":
            sentiment = "negative"
            confidence = max(confidence, 0.70)

        if not departments:
            departments = ["General"]

        keywords = extract_feedback_keywords(raw_text, top_n=5)
        priority, owner, respond_hours = self._assign_sla_and_owner(
            sentiment, urgent, departments
        )

        return {
            "text": raw_text,
            "sentiment": sentiment,
            "confidence": round(float(confidence), 4),
            "departments": departments,
            "urgent": urgent,
            "urgency_score": round(float(urgency_score), 4),
            "keywords": keywords,
            "priority": priority,
            "owner": owner,
            "respond_within_hours": respond_hours,
            "model": self.mode,
        }

    def predict_batch(self, texts: Iterable[str]) -> pd.DataFrame:
        """Analyze multiple feedback messages and return results as a DataFrame."""
        records = [self.predict(t) for t in texts]
        return pd.DataFrame(records)
