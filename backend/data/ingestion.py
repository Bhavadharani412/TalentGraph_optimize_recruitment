"""Explicit dataset ingestion with strict FULL vs. SAMPLE mode separation and provenance tracking."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.core.settings import AppSettings, DatasetMode, get_settings
from backend.scoring.embeddings import (
    DEFAULT_JD_QUERY,
    build_candidate_text,
    embed_text,
    serialize_embedding,
)
from backend.scoring.honeypot import is_honeypot
from backend.scoring.scoring import evaluate_candidate

from .database import init_db
from .repository import write_dataset_meta

logger = logging.getLogger(__name__)


def resolve_dataset_source(
    mode: DatasetMode | str,
    input_path: str | Path | None = None,
    settings: AppSettings | None = None,
) -> tuple[DatasetMode, Path]:
    """Resolve and validate the input dataset path for FULL or SAMPLE mode.

    In FULL mode, a missing raw dataset file raises FileNotFoundError and NEVER
    silently falls back to the 50-candidate sample fixture.
    """
    cfg = settings or get_settings()
    resolved_mode = mode if isinstance(mode, DatasetMode) else DatasetMode(str(mode).strip().upper())

    if input_path is not None:
        path = Path(input_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Explicit input dataset not found: {path}")
        return resolved_mode, path

    if resolved_mode is DatasetMode.FULL:
        raw_path = cfg.resolved_raw_data_path
        if not raw_path.exists():
            raise FileNotFoundError(
                f"FULL dataset mode requested, but raw dataset not found at {raw_path}. "
                "Place the full JSONL dataset at RAW_DATA_PATH (default data/raw/candidates.jsonl) "
                "or explicitly run with --mode SAMPLE for the 50-candidate fixture."
            )
        return resolved_mode, raw_path

    sample_path = cfg.resolved_sample_data_path
    if not sample_path.exists():
        raise FileNotFoundError(
            f"SAMPLE dataset mode requested, but sample fixture not found at {sample_path}."
        )
    return resolved_mode, sample_path


def iter_candidate_records(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (record_number, candidate_dict) from a JSONL file or JSON array file."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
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


def ingest_dataset(
    *,
    mode: DatasetMode | str | None = None,
    db_path: str | Path | None = None,
    input_path: str | Path | None = None,
    settings: AppSettings | None = None,
    batch_size: int = 500,
    compute_embeddings: bool = True,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Ingest candidates into SQLite and persist dataset provenance in dataset_meta."""
    cfg = settings or get_settings()
    target_mode = mode if mode is not None else cfg.dataset_mode
    resolved_mode, source_path = resolve_dataset_source(target_mode, input_path=input_path, settings=cfg)
    target_db = Path(db_path) if db_path is not None else cfg.resolved_database_path

    logger.info(
        "Starting ingestion: mode=%s source=%s db=%s",
        resolved_mode.value,
        source_path,
        target_db,
    )

    conn = init_db(target_db)
    cursor = conn.cursor()

    if replace_existing:
        cursor.execute("DELETE FROM candidates")
        cursor.execute("DELETE FROM candidate_embeddings")
        conn.commit()

    jd_vec = embed_text(DEFAULT_JD_QUERY) if compute_embeddings else None
    batch: list[tuple[Any, ...]] = []
    embedding_batch: list[tuple[str, bytes]] = []
    inserted = 0
    honeypots = 0
    errors = 0
    t0 = time.perf_counter()

    try:
        for line_num, cand in iter_candidate_records(source_path):
            try:
                cid = cand.get("candidate_id")
                if not cid:
                    continue

                hp, hp_reason = is_honeypot(cand)
                if hp:
                    honeypots += 1

                cand_vec = None
                sem_score = None
                if compute_embeddings and jd_vec is not None:
                    cand_text = build_candidate_text(cand)
                    cand_vec = embed_text(cand_text, enrich=False)
                    sem_score = float(max(0.0, min(1.0, float(cand_vec @ jd_vec))))

                if not hp:
                    sc, rsn = evaluate_candidate(cand, semantic_score=sem_score)
                    score = sc if sc is not None else 0.0
                    reasoning = rsn
                else:
                    score = 0.0
                    reasoning = f"Excluded: Honeypot ({hp_reason})"

                profile = cand.get("profile", {})
                signals = cand.get("redrob_signals", {})

                batch.append(
                    (
                        cid,
                        profile.get("anonymized_name"),
                        profile.get("headline"),
                        profile.get("summary"),
                        profile.get("location"),
                        profile.get("country"),
                        profile.get("years_of_experience", 0.0),
                        profile.get("current_title"),
                        profile.get("current_company"),
                        1 if hp else 0,
                        hp_reason if hp else None,
                        score,
                        reasoning,
                        signals.get("notice_period_days", 90),
                        1 if signals.get("willing_to_relocate") else 0,
                        signals.get("last_active_date"),
                        signals.get("recruiter_response_rate", 0.0),
                        signals.get("github_activity_score", -1.0),
                        json.dumps(cand),
                    )
                )
                if cand_vec is not None:
                    embedding_batch.append((cid, serialize_embedding(cand_vec)))

                if len(batch) >= batch_size:
                    cursor.executemany(
                        "INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
                    if embedding_batch:
                        cursor.executemany(
                            "INSERT OR REPLACE INTO candidate_embeddings VALUES (?, ?)",
                            embedding_batch,
                        )
                    conn.commit()
                    inserted += len(batch)
                    batch = []
                    embedding_batch = []
            except Exception as exc:
                errors += 1
                logger.warning("Failed to ingest record %d: %s", line_num, exc)

        if batch:
            cursor.executemany(
                "INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
            if embedding_batch:
                cursor.executemany(
                    "INSERT OR REPLACE INTO candidate_embeddings VALUES (?, ?)",
                    embedding_batch,
                )
            inserted += len(batch)

        ingested_at = datetime.now(timezone.utc).isoformat()
        write_dataset_meta(
            conn,
            dataset_mode=resolved_mode.value,
            is_sample=(resolved_mode is DatasetMode.SAMPLE),
            source_path=str(source_path),
            candidate_count=inserted,
            honeypot_count=honeypots,
            ingested_at=ingested_at,
        )
        conn.commit()
    finally:
        conn.close()

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "dataset_mode": resolved_mode.value,
        "is_sample": resolved_mode is DatasetMode.SAMPLE,
        "source_path": str(source_path),
        "database_path": str(target_db),
        "candidate_count": inserted,
        "honeypot_count": honeypots,
        "errors": errors,
        "ingested_at": ingested_at,
        "elapsed_seconds": elapsed,
    }
    logger.info("Ingestion complete: %s", summary)
    return summary
