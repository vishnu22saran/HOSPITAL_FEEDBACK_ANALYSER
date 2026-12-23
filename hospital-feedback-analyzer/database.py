"""SQLite permanent storage for the Hospital Feedback Analyser.

Uses Python's built-in `sqlite3` module so zero extra database setup is needed.
Every submitted feedback is appended permanently with a guaranteed unique ID
(never overwritten) and survives application restarts.

Also provides a simple privacy helper `mask_pii()` that hides email addresses
and phone numbers before storing/displaying patient feedback text.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import config

# Patterns for redacting sensitive contact info to protect patient privacy.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}"
)


def mask_pii(text: str) -> Tuple[str, bool]:
    """Mask email addresses and phone numbers inside feedback text.

    Returns:
        (masked_text, was_redacted)
    """
    if not text:
        return "", False

    masked = _EMAIL_RE.sub("[email removed]", text)
    masked = _PHONE_RE.sub("[phone removed]", masked)
    return masked, (masked != text)


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection and ensure the parent folder exists."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = config.DEFAULT_DB_PATH) -> None:
    """Create the `feedbacks` and `metadata` tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedbacks (
                id TEXT PRIMARY KEY,
                patient_name TEXT NOT NULL DEFAULT 'Anonymous',
                text TEXT NOT NULL,
                core_departments_json TEXT NOT NULL,
                sub_departments_json TEXT NOT NULL,
                department TEXT NOT NULL,
                sub_departments_display TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                urgent INTEGER NOT NULL DEFAULT 0,
                urgency_score REAL NOT NULL DEFAULT 0.0,
                priority TEXT NOT NULL DEFAULT 'other',
                owner TEXT NOT NULL DEFAULT 'Patient Experience Manager',
                respond_within_hours INTEGER NOT NULL DEFAULT 72,
                keywords_json TEXT NOT NULL DEFAULT '[]',
                source TEXT NOT NULL DEFAULT 'Patient Portal',
                date TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO metadata (key, value) VALUES ('next_id', '1')"
        )
        conn.commit()


def _get_meta(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO metadata (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, value),
    )


def _next_unique_id(conn: sqlite3.Connection) -> str:
    """Return a guaranteed unique ID (`FB-XXXX`) using a persistent counter."""
    current = int(_get_meta(conn, "next_id", "1"))
    while True:
        candidate = f"FB-{current:04d}"
        exists = conn.execute(
            "SELECT 1 FROM feedbacks WHERE id = ?", (candidate,)
        ).fetchone()
        if not exists:
            _set_meta(conn, "next_id", str(current + 1))
            return candidate
        current += 1


def is_initialized(db_path: Path = config.DEFAULT_DB_PATH) -> bool:
    """Return True if the database has already been initialized/seeded once."""
    init_db(db_path)
    with _connect(db_path) as conn:
        return _get_meta(conn, "initialized", "0") == "1"


def mark_initialized(db_path: Path = config.DEFAULT_DB_PATH) -> None:
    """Mark database as initialized so clearing data never re-seeds on restart."""
    init_db(db_path)
    with _connect(db_path) as conn:
        _set_meta(conn, "initialized", "1")
        conn.commit()


def insert_feedback(
    record: Dict[str, Any],
    db_path: Path = config.DEFAULT_DB_PATH,
    explicit_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Append one analysed feedback record to SQLite without overwriting existing rows."""
    init_db(db_path)

    patient_name = str(record.get("patient_name", "")).strip() or "Anonymous"
    created_at = str(
        record.get("timestamp")
        or record.get("created_at")
        or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    date_str = str(record.get("date") or created_at[:10])

    core_depts = list(record.get("core_departments", ["Unclassified"]))
    sub_depts = list(record.get("departments", ["General"]))
    keywords = list(record.get("keywords", []))
    sentiment = str(record.get("sentiment", "neutral")).lower()
    sentiment_label = sentiment.capitalize()

    with _connect(db_path) as conn:
        if explicit_id:
            exists = conn.execute(
                "SELECT 1 FROM feedbacks WHERE id = ?", (explicit_id,)
            ).fetchone()
            rec_id = _next_unique_id(conn) if exists else explicit_id
        else:
            rec_id = _next_unique_id(conn)

        conn.execute(
            """
            INSERT INTO feedbacks (
                id, patient_name, text,
                core_departments_json, sub_departments_json,
                department, sub_departments_display,
                sentiment, sentiment_label, confidence,
                urgent, urgency_score, priority, owner, respond_within_hours,
                keywords_json, source, date, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                patient_name,
                str(record.get("text", "")),
                json.dumps(core_depts),
                json.dumps(sub_depts),
                ", ".join(core_depts),
                ", ".join(sub_depts),
                sentiment,
                sentiment_label,
                float(record.get("confidence", 0.0)),
                int(bool(record.get("urgent", False))),
                float(record.get("urgency_score", 0.0)),
                str(record.get("priority", "other")),
                str(record.get("owner", config.DEPT_OWNERS["General"])),
                int(record.get("respond_within_hours", 72)),
                json.dumps(keywords),
                str(record.get("source", "Patient Portal")),
                date_str,
                created_at,
            ),
        )
        _set_meta(conn, "initialized", "1")
        conn.commit()

    saved = dict(record)
    saved["id"] = rec_id
    saved["patient_name"] = patient_name
    saved["timestamp"] = created_at
    saved["created_at"] = created_at
    saved["date"] = date_str
    saved["departments_display"] = ", ".join(core_depts)
    saved["sub_departments_display"] = ", ".join(sub_depts)
    saved["sentiment"] = sentiment
    saved["sentiment_label"] = sentiment_label
    return saved


def insert_feedback_bulk(
    records: List[Dict[str, Any]],
    db_path: Path = config.DEFAULT_DB_PATH,
) -> int:
    """Insert multiple feedback records in a single fast SQLite transaction."""
    if not records:
        return 0

    init_db(db_path)
    rows_to_insert = []
    with _connect(db_path) as conn:
        for record in records:
            patient_name = str(record.get("patient_name", "")).strip() or "Anonymous"
            created_at = str(
                record.get("timestamp")
                or record.get("created_at")
                or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
            date_str = str(record.get("date") or created_at[:10])
            core_depts = list(record.get("core_departments", ["Unclassified"]))
            sub_depts = list(record.get("departments", ["General"]))
            keywords = list(record.get("keywords", []))
            sentiment = str(record.get("sentiment", "neutral")).lower()
            rec_id = _next_unique_id(conn)

            rows_to_insert.append(
                (
                    rec_id,
                    patient_name,
                    str(record.get("text", "")),
                    json.dumps(core_depts),
                    json.dumps(sub_depts),
                    ", ".join(core_depts),
                    ", ".join(sub_depts),
                    sentiment,
                    sentiment.capitalize(),
                    float(record.get("confidence", 0.0)),
                    int(bool(record.get("urgent", False))),
                    float(record.get("urgency_score", 0.0)),
                    str(record.get("priority", "other")),
                    str(record.get("owner", config.DEPT_OWNERS["General"])),
                    int(record.get("respond_within_hours", 72)),
                    json.dumps(keywords),
                    str(record.get("source", "CSV")),
                    date_str,
                    created_at,
                )
            )

        conn.executemany(
            """
            INSERT INTO feedbacks (
                id, patient_name, text,
                core_departments_json, sub_departments_json,
                department, sub_departments_display,
                sentiment, sentiment_label, confidence,
                urgent, urgency_score, priority, owner, respond_within_hours,
                keywords_json, source, date, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        _set_meta(conn, "initialized", "1")
        conn.commit()
    return len(rows_to_insert)


def load_all_feedback(db_path: Path = config.DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load all stored feedback records ordered newest first as a DataFrame."""
    init_db(db_path)
    columns = [
        "id",
        "patient_name",
        "timestamp",
        "date",
        "text",
        "departments",
        "core_departments",
        "departments_display",
        "sub_departments_display",
        "sentiment",
        "sentiment_label",
        "confidence",
        "urgent",
        "urgency_score",
        "priority",
        "owner",
        "respond_within_hours",
        "keywords",
        "source",
    ]
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM feedbacks ORDER BY created_at DESC, id DESC"
        ).fetchall()

    if not rows:
        return pd.DataFrame(columns=columns)

    parsed: List[Dict[str, Any]] = []
    for row in rows:
        parsed.append(
            {
                "id": row["id"],
                "patient_name": row["patient_name"],
                "timestamp": row["created_at"],
                "date": row["date"],
                "text": row["text"],
                "departments": json.loads(row["sub_departments_json"]),
                "core_departments": json.loads(row["core_departments_json"]),
                "departments_display": row["department"],
                "sub_departments_display": row["sub_departments_display"],
                "sentiment": row["sentiment"],
                "sentiment_label": row["sentiment_label"],
                "confidence": float(row["confidence"]),
                "urgent": bool(row["urgent"]),
                "urgency_score": float(row["urgency_score"]),
                "priority": row["priority"],
                "owner": row["owner"],
                "respond_within_hours": int(row["respond_within_hours"]),
                "keywords": json.loads(row["keywords_json"]),
                "source": row["source"],
            }
        )
    return pd.DataFrame(parsed)


def clear_all_feedback(db_path: Path = config.DEFAULT_DB_PATH) -> None:
    """Delete all feedback records while keeping the DB marked initialized.

    The monotonic ID counter is preserved so old IDs are not accidentally reused.
    """
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM feedbacks")
        _set_meta(conn, "initialized", "1")
        conn.commit()


def count_feedback(db_path: Path = config.DEFAULT_DB_PATH) -> int:
    """Return total number of saved feedback rows."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM feedbacks").fetchone()
        return int(row["cnt"]) if row else 0
