"""SQLite repository functions for candidates, feedback, and dataset_meta provenance."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def get_candidate_raw_json(db_path: str | Path, candidate_id: str) -> dict[str, Any] | None:
    """Fetch and decode the full raw candidate JSON dossier by candidate_id."""
    path = Path(db_path)
    if not path.exists():
        return None
    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidates'")
        if not cur.fetchone():
            return None
        cur.execute("SELECT raw_json FROM candidates WHERE candidate_id = ?", (candidate_id,))
        row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return json.loads(row[0])


def upsert_feedback(db_path: str | Path, candidate_id: str, rating: str, notes: str = "") -> None:
    """Insert or update recruiter feedback for a candidate."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "INSERT OR REPLACE INTO feedback (candidate_id, rating, notes) VALUES (?, ?, ?)",
            (candidate_id, rating, notes),
        )
        conn.commit()
    finally:
        conn.close()


def get_all_feedback(db_path: str | Path) -> dict[str, dict[str, str]]:
    """Return all saved recruiter feedback keyed by candidate_id."""
    path = Path(db_path)
    if not path.exists():
        return {}
    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='feedback'")
        if not cur.fetchone():
            return {}
        cur.execute("SELECT candidate_id, rating, notes FROM feedback")
        rows = cur.fetchall()
    finally:
        conn.close()
    return {r[0]: {"rating": r[1], "notes": r[2]} for r in rows}


def write_dataset_meta(
    conn: sqlite3.Connection,
    *,
    dataset_mode: str,
    is_sample: bool,
    source_path: str,
    candidate_count: int,
    honeypot_count: int,
    ingested_at: str,
) -> None:
    """Record dataset provenance and counts in dataset_meta (singleton row id=1)."""
    conn.execute(
        """
        INSERT OR REPLACE INTO dataset_meta
            (id, dataset_mode, is_sample, source_path, candidate_count, honeypot_count, ingested_at)
        VALUES (1, ?, ?, ?, ?, ?, ?)
        """,
        (
            dataset_mode,
            1 if is_sample else 0,
            source_path,
            int(candidate_count),
            int(honeypot_count),
            ingested_at,
        ),
    )


def get_dataset_meta(db_path: str | Path) -> dict[str, Any] | None:
    """Read dataset provenance metadata from dataset_meta if present."""
    path = Path(db_path)
    if not path.exists():
        return None
    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='dataset_meta'")
        if not cur.fetchone():
            return None
        cur.execute(
            """
            SELECT dataset_mode, is_sample, source_path, candidate_count, honeypot_count, ingested_at
            FROM dataset_meta
            WHERE id = 1
            """
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return None
    return {
        "dataset_mode": row[0],
        "is_sample": bool(row[1]),
        "source_path": row[2],
        "candidate_count": int(row[3]),
        "honeypot_count": int(row[4]),
        "ingested_at": row[5],
    }
