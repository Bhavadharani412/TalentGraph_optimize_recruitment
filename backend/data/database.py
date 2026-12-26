"""SQLite schema initialization for candidates, embeddings, feedback, and dataset provenance."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Create database tables and indexes if they do not exist and return a connection."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidates (
        candidate_id TEXT PRIMARY KEY,
        name TEXT,
        headline TEXT,
        summary TEXT,
        location TEXT,
        country TEXT,
        years_of_experience REAL,
        current_title TEXT,
        current_company TEXT,
        is_honeypot INTEGER,
        honeypot_reason TEXT,
        base_score REAL,
        base_reasoning TEXT,
        notice_period_days INTEGER,
        willing_to_relocate INTEGER,
        last_active_date TEXT,
        recruiter_response_rate REAL,
        github_activity_score REAL,
        raw_json TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidate_embeddings (
        candidate_id TEXT PRIMARY KEY,
        embedding BLOB
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        candidate_id TEXT PRIMARY KEY,
        rating TEXT,
        notes TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS dataset_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        dataset_mode TEXT NOT NULL,
        is_sample INTEGER NOT NULL,
        source_path TEXT NOT NULL,
        candidate_count INTEGER NOT NULL,
        honeypot_count INTEGER NOT NULL,
        ingested_at TEXT NOT NULL
    )
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_yoe ON candidates(years_of_experience)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_score ON candidates(base_score)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_honeypot ON candidates(is_honeypot)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_notice ON candidates(notice_period_days)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_location ON candidates(location)")
    conn.commit()
    return conn


def ensure_feedback_table(db_path: str | Path) -> None:
    """Ensure the feedback table exists without mutating candidate data."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            candidate_id TEXT PRIMARY KEY,
            rating TEXT,
            notes TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """)
        conn.commit()
    finally:
        conn.close()
