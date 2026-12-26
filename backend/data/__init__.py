"""Data access layer: SQLite schema, repository, in-memory cache, and explicit ingestion."""

from .cache import CandidateCache, candidate_cache
from .database import ensure_feedback_table, init_db
from .ingestion import ingest_dataset, iter_candidate_records, resolve_dataset_source
from .repository import (
    get_all_feedback,
    get_candidate_raw_json,
    get_dataset_meta,
    upsert_feedback,
    write_dataset_meta,
)

__all__ = [
    "CandidateCache",
    "candidate_cache",
    "ensure_feedback_table",
    "get_all_feedback",
    "get_candidate_raw_json",
    "get_dataset_meta",
    "ingest_dataset",
    "init_db",
    "iter_candidate_records",
    "resolve_dataset_source",
    "upsert_feedback",
    "write_dataset_meta",
]
