import json
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.state import app_state
from backend.core.settings import DatasetMode, get_settings
from backend.data.ingestion import ingest_dataset
from backend.scoring.honeypot import is_honeypot
from backend.scoring.metrics import (
    CACHE_HITS_TOTAL,
    HONEYPOT_FLAGS_TOTAL,
    HTTP_REQUESTS_TOTAL,
)

SAMPLE_PATH = get_settings().resolved_sample_data_path


def _seed_test_db(db_path: Path, tmp_dir: Path) -> int:
    with SAMPLE_PATH.open("r", encoding="utf-8") as f:
        samples = json.load(f)

    samples.append({
        "candidate_id": "CAND_HONEYPOT_999",
        "profile": {
            "anonymized_name": "Fake Profile",
            "headline": "AI Engineer",
            "summary": "Worked at CRED in 2015 before it was founded.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 2.0,
            "current_title": "AI Engineer",
            "current_company": "CRED",
        },
        "skills": [{"name": "Embeddings", "duration_months": 12, "proficiency": "advanced"}],
        "career_history": [
            {
                "company": "CRED",
                "title": "AI Engineer",
                "description": "Built embeddings.",
                "start_date": "2015-01-01",
                "end_date": "2017-01-01",
                "duration_months": 24,
            }
        ],
        "redrob_signals": {"notice_period_days": 30, "willing_to_relocate": True},
    })

    seeded_json = tmp_dir / "seeded_samples.json"
    seeded_json.write_text(json.dumps(samples), encoding="utf-8")
    summary = ingest_dataset(
        mode=DatasetMode.SAMPLE,
        db_path=db_path,
        input_path=seeded_json,
        compute_embeddings=False,
    )
    return summary["honeypot_count"]


def test_metrics_endpoint_and_internal_security(tmp_path, monkeypatch):
    db_path = tmp_path / "obs_candidates.db"
    _seed_test_db(db_path, tmp_path)

    app_state.db_path = db_path
    app_state.cache.clear()
    app_state.load_cache()

    client = TestClient(app)

    # Trigger at least one candidate query so metrics are populated
    r = client.get("/api/candidates?page=1&limit=10")
    assert r.status_code == 200

    # Internal scrape succeeds with 200 OK and expected metric strings
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    assert "http_requests_total" in body
    assert "http_request_duration_seconds" in body
    assert "talentgraph_cache_hits_total" in body
    assert "talentgraph_honeypot_flags_total" in body
    assert "talentgraph_cache_candidates_loaded" in body

    # External untrusted IP via X-Forwarded-For is blocked with 403
    resp_ext = client.get("/metrics", headers={"X-Forwarded-For": "203.0.113.50"})
    assert resp_ext.status_code == 403

    # When METRICS_API_KEY is configured, token is required
    monkeypatch.setenv("METRICS_API_KEY", "secret-sre-token")
    assert client.get("/metrics").status_code == 403
    assert client.get("/metrics", headers={"Authorization": "Bearer secret-sre-token"}).status_code == 200


def test_simulate_1000_requests_and_verify_counter_accuracy(tmp_path):
    db_path = tmp_path / "obs_1000.db"
    hp_in_db = _seed_test_db(db_path, tmp_path)
    assert hp_in_db >= 1

    app_state.db_path = db_path
    app_state.cache.clear()
    app_state.load_cache()

    client = TestClient(app)

    before_http_candidates = HTTP_REQUESTS_TOTAL.labels(
        method="GET", handler="/api/candidates", status="200"
    )._value.get()
    before_http_stats = HTTP_REQUESTS_TOTAL.labels(
        method="GET", handler="/api/stats", status="200"
    )._value.get()
    before_cache_candidates = CACHE_HITS_TOTAL.labels(endpoint="/api/candidates")._value.get()
    before_cache_stats = CACHE_HITS_TOTAL.labels(endpoint="/api/stats")._value.get()
    before_hp_api = HONEYPOT_FLAGS_TOTAL.labels(source="api_filter")._value.get()
    before_hp_detector = HONEYPOT_FLAGS_TOTAL.labels(source="detector")._value.get()

    # Simulate 1,000 live API requests (500 to /api/candidates, 500 to /api/stats)
    t0 = time.perf_counter()
    for i in range(500):
        r1 = client.get("/api/candidates?page=1&limit=10")
        assert r1.status_code == 200
        r2 = client.get("/api/stats")
        assert r2.status_code == 200
    elapsed_sec = time.perf_counter() - t0
    avg_ms_per_req = (elapsed_sec / 1000.0) * 1000.0

    # Also trigger 10 direct honeypot detector flags
    for _ in range(10):
        flagged, _ = is_honeypot({
            "profile": {"years_of_experience": 2.0},
            "skills": [],
            "career_history": [{"company": "CRED", "start_date": "2015-01-01", "end_date": "2017-01-01", "duration_months": 24}],
        })
        assert flagged is True

    after_http_candidates = HTTP_REQUESTS_TOTAL.labels(
        method="GET", handler="/api/candidates", status="200"
    )._value.get()
    after_http_stats = HTTP_REQUESTS_TOTAL.labels(
        method="GET", handler="/api/stats", status="200"
    )._value.get()
    after_cache_candidates = CACHE_HITS_TOTAL.labels(endpoint="/api/candidates")._value.get()
    after_cache_stats = CACHE_HITS_TOTAL.labels(endpoint="/api/stats")._value.get()
    after_hp_api = HONEYPOT_FLAGS_TOTAL.labels(source="api_filter")._value.get()
    after_hp_detector = HONEYPOT_FLAGS_TOTAL.labels(source="detector")._value.get()

    assert (after_http_candidates - before_http_candidates) == 500
    assert (after_http_stats - before_http_stats) == 500
    assert (after_cache_candidates - before_cache_candidates) == 500
    assert (after_cache_stats - before_cache_stats) == 500
    assert (after_hp_api - before_hp_api) == 500 * hp_in_db
    assert (after_hp_detector - before_hp_detector) == 10

    # Verify /metrics scrape text reflects the incremented counters
    scrape = client.get("/metrics")
    assert scrape.status_code == 200
    assert re.search(r'http_requests_total\{handler="/api/candidates",method="GET",status="200"\} \d+', scrape.text)
    print(f"1,000 requests completed in {elapsed_sec:.3f}s ({avg_ms_per_req:.3f} ms/req)")
