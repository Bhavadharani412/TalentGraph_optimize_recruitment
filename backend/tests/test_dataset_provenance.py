"""Tests for explicit FULL vs. SAMPLE dataset modes, dataset_meta provenance, and no auto-ingest."""

import json

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.state import app_state
from backend.core.config_loader import (
    load_honeypot_config,
    load_jd_config,
    load_scoring_config,
)
from backend.core.logging import configure_logging
from backend.core.settings import AppSettings, DatasetMode, get_settings
from backend.data.ingestion import ingest_dataset, resolve_dataset_source
from backend.data.repository import get_dataset_meta


def test_full_mode_never_silently_falls_back_to_sample(tmp_path):
    missing_raw = tmp_path / "does_not_exist.jsonl"
    settings = AppSettings(
        dataset_mode=DatasetMode.FULL,
        raw_data_path=missing_raw,
        sample_data_path=get_settings().resolved_sample_data_path,
        database_path=tmp_path / "out.db",
    )
    with pytest.raises(FileNotFoundError, match="FULL dataset mode requested"):
        resolve_dataset_source(DatasetMode.FULL, settings=settings)

    with pytest.raises(FileNotFoundError, match="FULL dataset mode requested"):
        ingest_dataset(mode=DatasetMode.FULL, settings=settings, compute_embeddings=False)


def test_sample_and_full_mode_record_dataset_meta_provenance(tmp_path):
    sample_db = tmp_path / "sample.db"
    sample_summary = ingest_dataset(
        mode=DatasetMode.SAMPLE,
        db_path=sample_db,
        compute_embeddings=False,
    )
    assert sample_summary["dataset_mode"] == "SAMPLE"
    assert sample_summary["is_sample"] is True
    assert sample_summary["candidate_count"] == 50

    sample_meta = get_dataset_meta(sample_db)
    assert sample_meta is not None
    assert sample_meta["dataset_mode"] == "SAMPLE"
    assert sample_meta["is_sample"] is True
    assert sample_meta["candidate_count"] == 50
    assert sample_meta["ingested_at"]

    # Create a small synthetic JSONL to test FULL mode provenance cleanly
    with get_settings().resolved_sample_data_path.open("r", encoding="utf-8") as f:
        records = json.load(f)[:5]
    raw_jsonl = tmp_path / "full_candidates.jsonl"
    raw_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    full_db = tmp_path / "full.db"
    full_settings = AppSettings(
        dataset_mode=DatasetMode.FULL,
        raw_data_path=raw_jsonl,
        database_path=full_db,
    )
    full_summary = ingest_dataset(
        mode=DatasetMode.FULL,
        settings=full_settings,
        compute_embeddings=False,
    )
    assert full_summary["dataset_mode"] == "FULL"
    assert full_summary["is_sample"] is False
    assert full_summary["candidate_count"] == 5

    full_meta = get_dataset_meta(full_db)
    assert full_meta is not None
    assert full_meta["dataset_mode"] == "FULL"
    assert full_meta["is_sample"] is False
    assert full_meta["candidate_count"] == 5


def test_api_startup_never_auto_ingests_empty_database(tmp_path):
    empty_db = tmp_path / "uninitialized.db"
    app_state.db_path = empty_db
    app_state.cache.clear()

    loaded_count = app_state.load_cache()
    assert loaded_count == 0
    assert app_state.cache.is_loaded is False

    client = TestClient(app)
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["loaded"] is False
    assert body["candidate_count"] == 0
    assert body["total"] == 0


def test_root_config_files_load_and_validate():
    scoring = load_scoring_config()
    jd = load_jd_config()
    honeypot = load_honeypot_config()
    configure_logging()

    assert scoring.ref_date == "2026-06-28"
    assert abs((scoring.hybrid.semantic_weight + scoring.hybrid.rule_weight) - 1.0) < 1e-6
    assert jd.embedding_dim == 384
    assert len(jd.domain_expansions) >= 7
    assert len(honeypot.foundation_years) >= 20
