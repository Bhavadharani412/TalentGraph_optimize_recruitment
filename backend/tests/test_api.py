from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.state import app_state
from backend.core.settings import DatasetMode
from backend.data.ingestion import ingest_dataset


def test_api_cors_and_endpoints(tmp_path):
    db_path = tmp_path / "test_candidates.db"
    ingest_dataset(mode=DatasetMode.SAMPLE, db_path=db_path, compute_embeddings=False)

    app_state.db_path = db_path
    app_state.cache.clear()
    app_state.load_cache()

    client = TestClient(app)

    # Allowed origin receives explicit ACAO header
    resp_ok = client.get("/api/stats", headers={"Origin": "http://localhost:5173"})
    assert resp_ok.status_code == 200
    assert resp_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    stats_body = resp_ok.json()
    assert stats_body["total"] == 50
    assert stats_body["candidate_count"] == 50
    assert stats_body["dataset_mode"] == "SAMPLE"
    assert stats_body["is_sample"] is True
    assert stats_body["ingested_at"] is not None

    # Disallowed origin does not receive wildcard or reflected ACAO
    resp_bad = client.get("/api/stats", headers={"Origin": "https://evil.example"})
    assert resp_bad.headers.get("access-control-allow-origin") is None

    # Candidates listing & CSV export
    resp_list = client.get("/api/candidates?page=1&limit=10")
    assert resp_list.status_code == 200
    assert resp_list.json()["total"] > 0

    resp_export = client.get("/api/export")
    assert resp_export.status_code == 200
    assert "candidate_id,rank,score,reasoning" in resp_export.text
