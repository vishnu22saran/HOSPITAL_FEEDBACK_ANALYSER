"""Model training and evaluation pipeline for the Hospital Feedback Analyzer.

Trains three classic scikit-learn TF-IDF models on CPU:
    1. Sentiment (multiclass: Logistic Regression)
    2. Department (multi-label: OneVsRest + Linear SVM)
    3. Urgency (binary: Logistic Regression with class_weight="balanced")

Tunes the urgency decision threshold on the validation set to achieve >= 90%
recall (missing an urgent patient-safety issue is the costliest mistake).
Also compares the ML sentiment model against an optional VADER baseline.

Usage:
    python train.py --data data/feedback.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib

# Non-interactive backend so saving PNG charts works cleanly in headless runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from preprocess import clean_text

logger = logging.getLogger(__name__)


def _build_tfidf() -> TfidfVectorizer:
    """Create the shared TF-IDF vectorizer used across all three models."""
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=12000,
        sublinear_tf=True,
    )


def _split_data(
    df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split preserving both sentiment and urgency ratios."""
    strat_key = df["sentiment"].astype(str) + "_" + df["urgent"].astype(str)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=strat_key,
    )
    temp_strat = temp_df["sentiment"].astype(str) + "_" + temp_df["urgent"].astype(str)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_strat,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _tune_urgency_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_recall: float = 0.90,
) -> Tuple[float, Dict[str, float]]:
    """Pick the highest threshold on validation data with recall >= target_recall.

    Choosing the highest threshold that satisfies the recall constraint avoids
    unnecessary false alarms while protecting patient safety.
    """
    best_threshold = 0.50
    best_stats: Dict[str, float] = {}
    found_target = False

    thresholds = np.linspace(0.05, 0.95, 91)
    best_fallback_recall = -1.0
    fallback_threshold = 0.05
    fallback_stats: Dict[str, float] = {}

    for thr in thresholds:
        preds = (val_probs >= thr).astype(int)
        rec = float(recall_score(y_val, preds, zero_division=0))
        prec = float(precision_score(y_val, preds, zero_division=0))
        f1 = float(f1_score(y_val, preds, zero_division=0))

        if rec >= target_recall:
            found_target = True
            # Keep raising threshold while recall stays >= target to boost precision.
            best_threshold = float(round(thr, 2))
            best_stats = {"recall": rec, "precision": prec, "f1": f1}
        elif rec > best_fallback_recall:
            best_fallback_recall = rec
            fallback_threshold = float(round(thr, 2))
            fallback_stats = {"recall": rec, "precision": prec, "f1": f1}

    if not found_target:
        logger.warning(
            "Validation recall could not reach %.0f%%; using %.2f (recall=%.2f%%).",
            target_recall * 100,
            fallback_threshold,
            best_fallback_recall * 100,
        )
        return fallback_threshold, fallback_stats
    return best_threshold, best_stats


def _evaluate_vader(texts: List[str], y_true: List[str]) -> Optional[Dict[str, float]]:
    """Evaluate VADER sentiment baseline on the test split if installed."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        logger.warning("vaderSentiment not installed; skipping VADER baseline.")
        return None

    sia = SentimentIntensityAnalyzer()
    preds: List[str] = []
    for txt in texts:
        score = sia.polarity_scores(str(txt))["compound"]
        if score >= 0.05:
            preds.append("positive")
        elif score <= -0.05:
            preds.append("negative")
        else:
            preds.append("neutral")

    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(
            float(f1_score(y_true, preds, average="macro", zero_division=0)),
            4,
        ),
    }


def _plot_confusion_matrices(
    sent_cm: np.ndarray,
    urg_cm: np.ndarray,
    out_path: Path,
) -> None:
    """Save side-by-side Sentiment and Urgency confusion matrices as PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Sentiment matrix
    im0 = axes[0].imshow(sent_cm, cmap="Blues")
    axes[0].set_title("Sentiment Confusion Matrix (Test)")
    axes[0].set_xticks(range(len(config.SENTIMENTS)))
    axes[0].set_yticks(range(len(config.SENTIMENTS)))
    axes[0].set_xticklabels(config.SENTIMENTS, rotation=20)
    axes[0].set_yticklabels(config.SENTIMENTS)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    for i in range(sent_cm.shape[0]):
        for j in range(sent_cm.shape[1]):
            color = "white" if sent_cm[i, j] > sent_cm.max() * 0.5 else "black"
            axes[0].text(j, i, str(sent_cm[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    # Urgency matrix
    im1 = axes[1].imshow(urg_cm, cmap="Reds")
    axes[1].set_title("Urgency Confusion Matrix (Test)")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Non-Urgent", "Urgent"])
    axes[1].set_yticklabels(["Non-Urgent", "Urgent"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    for i in range(urg_cm.shape[0]):
        for j in range(urg_cm.shape[1]):
            color = "white" if urg_cm[i, j] > urg_cm.max() * 0.5 else "black"
            axes[1].text(j, i, str(urg_cm[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    fig.suptitle(config.APP_NAME + " — Test Set Evaluation", fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_all(
    data_path: Path = config.DEFAULT_DATA_PATH,
    models_dir: Path = config.MODELS_DIR,
) -> Dict[str, Any]:
    """Train, evaluate, and persist all three models plus metrics and plots."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run data_gen.py first."
        )

    df = pd.read_csv(data_path)
    required_cols = {"text", "sentiment", "urgent", *config.DEPT_COLUMNS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "sentiment", "urgent"]).copy()
    df["text"] = df["text"].astype(str)
    df["urgent"] = df["urgent"].astype(int)

    train_df, val_df, test_df = _split_data(df, seed=config.RANDOM_SEED)
    logger.info(
        "Split sizes — train: %d | val: %d | test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    X_train = train_df["text"].tolist()
    X_val = val_df["text"].tolist()
    X_test = test_df["text"].tolist()

    # 1. Sentiment Model (Multiclass Logistic Regression for probability confidence)
    sentiment_model = Pipeline(
        [
            ("tfidf", _build_tfidf()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )
    sentiment_model.fit(X_train, train_df["sentiment"].tolist())
    sent_preds = sentiment_model.predict(X_test)
    sent_acc = float(accuracy_score(test_df["sentiment"], sent_preds))
    sent_macro_f1 = float(
        f1_score(test_df["sentiment"], sent_preds, average="macro", zero_division=0)
    )
    sent_cm = confusion_matrix(
        test_df["sentiment"], sent_preds, labels=config.SENTIMENTS
    )

    # 2. Department Model (Multi-label OneVsRest + Linear SVM)
    Y_train_dept = train_df[config.DEPT_COLUMNS].astype(int).values
    Y_test_dept = test_df[config.DEPT_COLUMNS].astype(int).values
    dept_model = Pipeline(
        [
            ("tfidf", _build_tfidf()),
            (
                "clf",
                OneVsRestClassifier(
                    LinearSVC(
                        class_weight="balanced",
                        random_state=config.RANDOM_SEED,
                    )
                ),
            ),
        ]
    )
    dept_model.fit(X_train, Y_train_dept)
    dept_preds = dept_model.predict(X_test)
    dept_micro_f1 = float(
        f1_score(Y_test_dept, dept_preds, average="micro", zero_division=0)
    )
    dept_macro_f1 = float(
        f1_score(Y_test_dept, dept_preds, average="macro", zero_division=0)
    )
    dept_subset_acc = float(accuracy_score(Y_test_dept, dept_preds))

    # 3. Urgency Model (Binary Logistic Regression + Validation Threshold Tuning)
    urgency_model = Pipeline(
        [
            ("tfidf", _build_tfidf()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )
    urgency_model.fit(X_train, train_df["urgent"].values)

    val_urg_probs = urgency_model.predict_proba(X_val)[:, 1]
    urg_threshold, val_urg_stats = _tune_urgency_threshold(
        val_df["urgent"].values, val_urg_probs, target_recall=0.90
    )

    test_urg_probs = urgency_model.predict_proba(X_test)[:, 1]
    test_urg_preds = (test_urg_probs >= urg_threshold).astype(int)
    urg_acc = float(accuracy_score(test_df["urgent"].values, test_urg_preds))
    urg_prec = float(
        precision_score(test_df["urgent"].values, test_urg_preds, zero_division=0)
    )
    urg_rec = float(
        recall_score(test_df["urgent"].values, test_urg_preds, zero_division=0)
    )
    urg_f1 = float(
        f1_score(test_df["urgent"].values, test_urg_preds, zero_division=0)
    )
    urg_cm = confusion_matrix(test_df["urgent"].values, test_urg_preds, labels=[0, 1])

    # Optional VADER sentiment baseline comparison
    vader_metrics = _evaluate_vader(X_test, test_df["sentiment"].tolist())

    # Persist artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(sentiment_model, models_dir / config.SENTIMENT_MODEL_PATH.name)
    joblib.dump(dept_model, models_dir / config.DEPT_MODEL_PATH.name)
    joblib.dump(urgency_model, models_dir / config.URGENCY_MODEL_PATH.name)
    joblib.dump(
        {"threshold": urg_threshold, "target_recall": 0.90},
        models_dir / config.URGENCY_THRESHOLD_PATH.name,
    )

    metrics: Dict[str, Any] = {
        "seed": config.RANDOM_SEED,
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "sentiment": {
            "accuracy": round(sent_acc, 4),
            "macro_f1": round(sent_macro_f1, 4),
            "labels": config.SENTIMENTS,
            "confusion_matrix": sent_cm.tolist(),
        },
        "departments": {
            "micro_f1": round(dept_micro_f1, 4),
            "macro_f1": round(dept_macro_f1, 4),
            "subset_accuracy": round(dept_subset_acc, 4),
            "labels": config.DEPARTMENTS,
        },
        "urgency": {
            "threshold": urg_threshold,
            "val_metrics": {k: round(v, 4) for k, v in val_urg_stats.items()},
            "accuracy": round(urg_acc, 4),
            "precision": round(urg_prec, 4),
            "recall": round(urg_rec, 4),
            "f1": round(urg_f1, 4),
            "confusion_matrix": urg_cm.tolist(),
        },
        "vader_baseline": vader_metrics,
    }

    metrics_path = models_dir / config.METRICS_PATH.name
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm_path = models_dir / config.CONFUSION_MATRIX_PATH.name
    _plot_confusion_matrices(sent_cm, urg_cm, cm_path)

    logger.info("Saved models, metrics.json, and confusion_matrix.png to %s", models_dir)
    _print_evaluation_summary(metrics)
    return metrics


def _print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    """Print readable test-set evaluation metrics and VADER comparison table."""
    sent = metrics["sentiment"]
    dept = metrics["departments"]
    urg = metrics["urgency"]

    print("\n=== Model Evaluation Summary (Test Set) ===")
    print(f"Sentiment  -> Accuracy: {sent['accuracy']:.4f} | Macro-F1: {sent['macro_f1']:.4f}")
    print("Sentiment Confusion Matrix (rows=actual, cols=pred):", sent["labels"])
    for label, row in zip(sent["labels"], sent["confusion_matrix"]):
        print(f"  {label:<10}: {row}")

    print(
        f"\nDepartment -> Micro-F1: {dept['micro_f1']:.4f} | "
        f"Macro-F1: {dept['macro_f1']:.4f} | Subset Acc: {dept['subset_accuracy']:.4f}"
    )

    print(
        f"\nUrgency    -> Threshold: {urg['threshold']:.2f} | "
        f"Recall: {urg['recall']:.4f} | Precision: {urg['precision']:.4f} | "
        f"F1: {urg['f1']:.4f} | Accuracy: {urg['accuracy']:.4f}"
    )
    print("Urgency Confusion Matrix (rows=actual, cols=pred): [0=Non-Urgent, 1=Urgent]")
    for label, row in zip(["Non-Urgent", "Urgent"], urg["confusion_matrix"]):
        print(f"  {label:<10}: {row}")

    print("\n--- Sentiment Baseline Comparison ---")
    print(f"{'Model':<22} {'Accuracy':>10} {'Macro-F1':>10}")
    print("-" * 44)
    print(
        f"{'TF-IDF + LogReg (ML)':<22} {sent['accuracy']:>10.4f} {sent['macro_f1']:>10.4f}"
    )
    if metrics.get("vader_baseline"):
        vb = metrics["vader_baseline"]
        print(f"{'VADER Baseline':<22} {vb['accuracy']:>10.4f} {vb['macro_f1']:>10.4f}")
    else:
        print(f"{'VADER Baseline':<22} {'N/A':>10} {'N/A':>10}")
    print("=" * 44 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train sentiment, department, and urgency models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=config.DEFAULT_DATA_PATH,
        help="Path to labeled feedback CSV (default: data/feedback.csv).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory to save trained .joblib models (default: models/).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    train_all(data_path=args.data, models_dir=args.models_dir)


if __name__ == "__main__":
    main()
