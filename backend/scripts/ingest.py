import json
import logging
import os
import sqlite3
import sys
from datetime import datetime

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from scoring.embeddings import (
    DEFAULT_JD_QUERY,
    build_candidate_text,
    embed_text,
    embed_texts,
    serialize_embedding,
)
from scoring.honeypot import is_honeypot
from scoring.scoring import evaluate_candidate

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def init_db(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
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
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_yoe ON candidates(years_of_experience)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_score ON candidates(base_score)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_honeypot ON candidates(is_honeypot)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_notice ON candidates(notice_period_days)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_location ON candidates(location)")
    conn.commit()
    return conn


def iter_candidate_records(path: str):
    """Yield candidate dicts from either a JSONL file or a JSON array file."""
    with open(path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            data = json.load(f)
            for idx, item in enumerate(data, 1):
                yield idx, item
        else:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                yield line_num, json.loads(line)


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_dir = os.path.dirname(os.path.dirname(script_dir))
    candidates_file = os.path.join(script_dir, "..", "database", "candidates.jsonl")
    db_path = os.path.join(script_dir, "..", "database", "candidates.db")

    challenge_dir = "d:/india-runs/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"
    local_sample = os.path.join(
        repo_dir,
        "[PUB] India_runs_data_and_ai_challenge",
        "India_runs_data_and_ai_challenge",
        "sample_candidates.json",
    )

    if not os.path.exists(candidates_file):
        alt_jsonl = os.path.join(challenge_dir, "candidates.jsonl")
        if os.path.exists(alt_jsonl):
            candidates_file = alt_jsonl
            db_path = os.path.join(challenge_dir, "candidates.db")
        elif os.path.exists(local_sample):
            logger.info("candidates.jsonl not found; falling back to %s", local_sample)
            candidates_file = local_sample

    if not os.path.exists(candidates_file):
        logger.error("Neither candidates.jsonl nor sample_candidates.json found.")
        sys.exit(1)

    logger.info("Initializing database: %s", db_path)
    conn = init_db(db_path)
    cursor = conn.cursor()

    logger.info("Reading candidates from %s and ingesting...", candidates_file)

    count = 0
    inserted = 0
    errors = 0
    batch = []
    embedding_batch = []
    jd_vec = embed_text(DEFAULT_JD_QUERY)
    start_time = datetime.now()

    with open(candidates_file, "r", encoding="utf-8") as _check_f:
        pass

    for line_num, cand in iter_candidate_records(candidates_file):
        try:
            count += 1

            cand_text = build_candidate_text(cand)
            cand_vec = embed_text(cand_text, enrich=False)
            sem_score = float(max(0.0, min(1.0, float(cand_vec @ jd_vec))))

            honeypot, hp_reason = is_honeypot(cand)
            if not honeypot:
                eval_res = evaluate_candidate(cand, semantic_score=sem_score)
                if eval_res[0] is not None:
                    score, reasoning = eval_res
                else:
                    score, reasoning = 0.0, eval_res[1]
            else:
                score = 0.0
                reasoning = f"Excluded: Honeypot ({hp_reason})"

            profile = cand.get("profile", {})
            signals = cand.get("redrob_signals", {})
            cid = cand.get("candidate_id")

            batch.append((
                cid,
                profile.get("anonymized_name"),
                profile.get("headline"),
                profile.get("summary"),
                profile.get("location"),
                profile.get("country"),
                profile.get("years_of_experience", 0.0),
                profile.get("current_title"),
                profile.get("current_company"),
                1 if honeypot else 0,
                hp_reason if honeypot else None,
                score,
                reasoning,
                signals.get("notice_period_days", 90),
                1 if signals.get("willing_to_relocate") else 0,
                signals.get("last_active_date"),
                signals.get("recruiter_response_rate", 0.0),
                signals.get("github_activity_score", -1.0),
                json.dumps(cand),
            ))
            embedding_batch.append((cid, serialize_embedding(cand_vec)))

            if len(batch) >= 2000:
                cursor.executemany(
                    "INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    batch,
                )
                cursor.executemany(
                    "INSERT OR REPLACE INTO candidate_embeddings VALUES (?, ?)",
                    embedding_batch,
                )
                conn.commit()
                inserted += len(batch)
                batch = []
                embedding_batch = []

                elapsed = max(0.001, (datetime.now() - start_time).total_seconds())
                logger.info(
                    "Processed %d lines. Ingested %d candidates with 384-d embeddings. (Rate: %.1f/sec)",
                    count,
                    inserted,
                    inserted / elapsed,
                )

        except (json.JSONDecodeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            errors += 1
            logger.warning("Failed to process line %d: %s", line_num, exc)

    if batch:
        cursor.executemany(
            "INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
        cursor.executemany(
            "INSERT OR REPLACE INTO candidate_embeddings VALUES (?, ?)",
            embedding_batch,
        )
        conn.commit()
        inserted += len(batch)

    conn.close()

    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info(
        "Completed! Ingested %d / %d candidates (%d errors) into %s in %.2f seconds.",
        inserted,
        count,
        errors,
        db_path,
        elapsed,
    )


if __name__ == "__main__":
    main()
