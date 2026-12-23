"""Command-line interface for the Hospital Feedback Analyzer.

Examples:
    python cli.py analyze "The nurse was kind but billing overcharged me"
    python cli.py batch data/feedback.csv --out reports/results.csv
    python cli.py report data/feedback.csv --out reports/summary_report.md
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd

import config
from analyzer import HospitalFeedbackAnalyzer
from report import build_report, report_to_markdown

logger = logging.getLogger(__name__)


class _Color:
    """Minimal ANSI color helper (automatically disabled when unsupported)."""

    ENABLED = False

    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"

    @classmethod
    def configure(cls, disable: bool = False) -> None:
        if disable or not sys.stdout.isatty():
            cls.ENABLED = False
            return
        # Enable VT100 escape sequences on Windows terminals.
        if os.name == "nt":
            os.system("")
        cls.ENABLED = True

    @classmethod
    def wrap(cls, text: str, code: str) -> str:
        if not cls.ENABLED:
            return text
        return f"{code}{text}{cls.RESET}"


def _format_single_result(res: Dict[str, Any]) -> str:
    """Pretty-print a single analyzer prediction with ANSI colors."""
    sent = res["sentiment"]
    sent_color = (
        _Color.GREEN
        if sent == "positive"
        else (_Color.RED if sent == "negative" else _Color.YELLOW)
    )
    urgent_text = (
        _Color.wrap("YES - URGENT ALERT", _Color.BOLD + _Color.RED)
        if res["urgent"]
        else _Color.wrap("No", _Color.GREEN)
    )

    lines = [
        _Color.wrap("=== Feedback Analysis ===", _Color.BOLD + _Color.CYAN),
        f"Text          : {res['text']}",
        f"Sentiment     : {_Color.wrap(sent.upper(), _Color.BOLD + sent_color)} "
        f"(confidence: {res['confidence']:.2f})",
        f"Departments   : {', '.join(res['departments'])}",
        f"Urgent        : {urgent_text} (score: {res['urgency_score']:.2f})",
        f"Priority      : {res['priority']} | Respond within: {res['respond_within_hours']}h",
        f"Owner         : {res['owner']}",
        f"Keywords      : {', '.join(res['keywords']) if res['keywords'] else 'none'}",
        f"Model Used    : {res['model']}",
        "",
        _Color.wrap(config.DISCLAIMER, _Color.YELLOW),
    ]
    return "\n".join(lines)


def _serialize_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Convert list columns to comma-separated strings for clean CSV export."""
    out = df.copy()
    for col in ("departments", "keywords"):
        if col in out.columns:
            out[col] = out[col].apply(
                lambda v: ", ".join(v) if isinstance(v, (list, tuple)) else str(v)
            )
    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    analyzer = HospitalFeedbackAnalyzer(
        models_dir=args.models_dir,
        use_rules_only=args.rules_only,
    )
    result = analyzer.predict(args.text)
    print(_format_single_result(result))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    if not input_path.exists():
        print(_Color.wrap(f"Error: file not found: {input_path}", _Color.RED))
        return 1

    raw_df = pd.read_csv(input_path)
    if "text" not in raw_df.columns:
        print(_Color.wrap("Error: input CSV must contain a 'text' column.", _Color.RED))
        return 1

    analyzer = HospitalFeedbackAnalyzer(
        models_dir=args.models_dir,
        use_rules_only=args.rules_only,
    )
    preds_df = analyzer.predict_batch(raw_df["text"].fillna("").astype(str))

    # Preserve useful metadata columns (id, source, date) when available.
    merged = preds_df.copy()
    for col in ("id", "source", "date"):
        if col in raw_df.columns:
            merged.insert(0 if col == "id" else len(merged.columns), col, raw_df[col].values)

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _serialize_for_csv(merged).to_csv(out_path, index=False, encoding="utf-8")

    urgent_n = int(preds_df["urgent"].sum())
    print(_Color.wrap("=== Batch Analysis Complete ===", _Color.BOLD + _Color.CYAN))
    print(f"Analyzed rows : {len(preds_df)}")
    print(f"Urgent flags  : {_Color.wrap(str(urgent_n), _Color.RED if urgent_n else _Color.GREEN)}")
    print(f"Model used    : {analyzer.mode}")
    print(f"Saved CSV     : {out_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    input_path: Path = args.input
    if not input_path.exists():
        print(_Color.wrap(f"Error: file not found: {input_path}", _Color.RED))
        return 1

    df = pd.read_csv(input_path)
    if "text" not in df.columns:
        print(_Color.wrap("Error: input CSV must contain a 'text' column.", _Color.RED))
        return 1

    # If the CSV does not already have sentiment/urgent columns, analyze it first.
    if "sentiment" not in df.columns or "urgent" not in df.columns:
        analyzer = HospitalFeedbackAnalyzer(
            models_dir=args.models_dir,
            use_rules_only=args.rules_only,
        )
        preds = analyzer.predict_batch(df["text"].fillna("").astype(str))
        if "date" in df.columns:
            preds["date"] = df["date"].values
        work_df = preds
    else:
        work_df = df

    report = build_report(work_df)
    md = report_to_markdown(report)
    print(md)

    if args.out:
        out_path: Path = args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(_Color.wrap(f"Saved markdown report to: {out_path}", _Color.GREEN))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hospital-feedback-analyzer",
        description=(
            f"{config.APP_NAME} CLI. {config.DISCLAIMER}"
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory containing trained .joblib models (default: models/).",
    )
    parser.add_argument(
        "--rules-only",
        action="store_true",
        help="Force rule-based fallback mode even if ML models exist.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colored terminal output.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_analyze = subparsers.add_parser(
        "analyze",
        help="Analyze a single patient feedback message.",
    )
    p_analyze.add_argument("text", type=str, help="Feedback text in quotes.")
    p_analyze.set_defaults(func=cmd_analyze)

    p_batch = subparsers.add_parser(
        "batch",
        help="Analyze every row in a CSV file (requires 'text' column).",
    )
    p_batch.add_argument("input", type=Path, help="Input CSV file path.")
    p_batch.add_argument(
        "--out",
        type=Path,
        default=config.DEFAULT_RESULTS_PATH,
        help="Output CSV path (default: reports/results.csv).",
    )
    p_batch.set_defaults(func=cmd_batch)

    p_report = subparsers.add_parser(
        "report",
        help="Generate a summary report with 3 recommended actions.",
    )
    p_report.add_argument("input", type=Path, help="Input CSV file path.")
    p_report.add_argument(
        "--out",
        type=Path,
        default=config.DEFAULT_REPORT_PATH,
        help="Optional Markdown output path (default: reports/summary_report.md).",
    )
    p_report.set_defaults(func=cmd_report)

    return parser


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    _Color.configure(disable=args.no_color)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
