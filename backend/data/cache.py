"""In-memory candidate feature cache and FAISS vector index (read-only on API startup)."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from backend.scoring.embeddings import (
    DEFAULT_JD_QUERY,
    EMBEDDING_DIM,
    FaissCandidateIndex,
    build_candidate_text,
    deserialize_embedding,
    embed_text,
    embed_texts,
)
from backend.scoring.features import extract_candidate_features
from backend.scoring.metrics import CACHE_SIZE_GAUGE

from .repository import get_dataset_meta

logger = logging.getLogger(__name__)


class CandidateCache:
    """Holds precomputed candidate feature dicts, FAISS index, and dataset provenance."""

    def __init__(self) -> None:
        self.candidates: list[dict[str, Any]] = []
        self.faiss_index: FaissCandidateIndex = FaissCandidateIndex(EMBEDDING_DIM)
        self.dataset_meta: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return len(self.candidates) > 0

    def clear(self) -> None:
        self.candidates = []
        self.faiss_index = FaissCandidateIndex(EMBEDDING_DIM)
        self.dataset_meta = None
        CACHE_SIZE_GAUGE.set(0)

    def load_from_db(self, db_path: str | Path) -> int:
        """Load candidates, embeddings, and dataset_meta from SQLite.

        Never triggers automatic ingestion when the database or tables are missing.
        """
        path = Path(db_path)
        if not path.exists():
            logger.warning(
                "Database not found at %s. Run explicit ingestion: "
                "python -m backend.scripts.ingest --mode SAMPLE|FULL",
                path,
            )
            self.clear()
            return 0

        conn = sqlite3.connect(str(path))
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidates'")
            if not cursor.fetchone():
                logger.warning(
                    "Candidates table missing in %s. Run explicit ingestion: "
                    "python -m backend.scripts.ingest --mode SAMPLE|FULL",
                    path,
                )
                self.clear()
                return 0

            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='candidate_embeddings'"
            )
            has_emb_table = bool(cursor.fetchone())

            if has_emb_table:
                cursor.execute(
                    """
                    SELECT c.candidate_id, c.is_honeypot, c.honeypot_reason, c.base_score,
                           c.base_reasoning, c.raw_json, e.embedding
                    FROM candidates c
                    LEFT JOIN candidate_embeddings e ON c.candidate_id = e.candidate_id
                    """
                )
            else:
                cursor.execute(
                    """
                    SELECT candidate_id, is_honeypot, honeypot_reason, base_score,
                           base_reasoning, raw_json, NULL
                    FROM candidates
                    """
                )
            rows = cursor.fetchall()
        finally:
            conn.close()

        temp_cache: list[dict[str, Any]] = []
        vectors: list[np.ndarray | None] = []
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for cand_id, is_hp, hp_reason, b_score, b_reason, raw, emb_blob in rows:
            try:
                cand = json.loads(raw)
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning("Skipping corrupt raw_json for candidate %s: %s", cand_id, exc)
                continue
            features = extract_candidate_features(
                cand,
                is_honeypot=is_hp,
                honeypot_reason=hp_reason,
                base_score=b_score,
                base_reasoning=b_reason,
            )
            vec = deserialize_embedding(emb_blob)
            idx = len(temp_cache)
            if vec is None:
                missing_indices.append(idx)
                missing_texts.append(build_candidate_text(cand))
            vectors.append(vec)
            temp_cache.append(features)

        if missing_texts:
            computed_vecs = embed_texts(missing_texts, enrich=False)
            for list_pos, cache_idx in enumerate(missing_indices):
                vectors[cache_idx] = computed_vecs[list_pos]

        if temp_cache:
            mat = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
            cids = [c["candidate_id"] for c in temp_cache]
            self.faiss_index.build(cids, mat)
            default_jd_vec = embed_text(DEFAULT_JD_QUERY)
            default_sims = self.faiss_index.score_all(default_jd_vec)
            for idx, item in enumerate(temp_cache):
                item["semantic_score"] = float(default_sims[idx])
        else:
            self.faiss_index.build([], np.zeros((0, EMBEDDING_DIM), dtype=np.float32))

        self.candidates = temp_cache
        self.dataset_meta = get_dataset_meta(path)
        CACHE_SIZE_GAUGE.set(len(self.candidates))
        logger.info(
            "Loaded %d candidates into cache (mode=%s).",
            len(self.candidates),
            (self.dataset_meta or {}).get("dataset_mode", "UNKNOWN"),
        )
        return len(self.candidates)


candidate_cache = CandidateCache()
