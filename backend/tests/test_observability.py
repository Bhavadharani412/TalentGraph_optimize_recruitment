import json
import os
import re
import sys
import time

from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(BACKEND_DIR)
SAMPLE_PATH = os.path.join(
    REPO_DIR,
    "[PUB] India_runs_data_and_ai_challenge",
    "India_runs_data_and_ai_challenge",
    "sample_candidates.json",
)

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app.main as main_mod
import scripts.ingest as ingest_mod
from scoring.honeypot import is_honeypot
from scoring.metrics import (
    CACHE_HITS_TOTAL,
    HONEYPOT_FLAGS_TOTAL,
    HTTP_REQUESTS_TOTAL,
)


def _seed_test_db(db_path: str) -> int:
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)

    # Inject a known honeypot candidate so api_filter and detector both trigger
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

    conn = ingest_mod.init_db(db_path)
    cur = conn.cursor()
    batch = []
    hp_count = 0
    for cand in samples:
        hp, hp_reason = ingest_mod.is_honeypot(cand)
        if hp:
            hp_count += 1
        sc, rsn = (0.0, f"Excluded: Honeypot ({hp_reason})") if hp else ingest_mod.evaluate_candidate(cand)
        if sc is None:
            sc = 0.0
        p = cand.get("profile", {})
        sig = cand.get("redrob_signals", {})
        batch.append((
            cand["candidate_id"], p.get("anonymized_name"), p.get("headline"), p.get("summary"),
            p.get("location"), p.get("country"), p.get("years_of_experience", 0.0),
            p.get("current_title"), p.get("current_company"), 1 if hp else 0,
            hp_reason if hp else None, sc, rsn, sig.get("notice_period_days", 90),
            1 if sig.get("willing_to_relocate") else 0, sig.get("last_active_date"),
            sig.get("recruiter_response_rate", 0.0), sig.get("github_activity_score", -1.0),
            json.dumps(cand),
        ))
    cur.executemany("INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
    conn.commit()
    conn.close()
    return hp_count


def test_metrics_endpoint_and_internal_security(tmp_path, monkeypatch):
    db_path = str(tmp_path / "obs_candidates.db")
    _seed_test_db(db_path)

    main_mod.DB_PATH = db_path
    main_mod.CANDIDATES_CACHE = []
    main_mod.ensure_feedback_table()
    main_mod.preprocess_candidates()

    client = TestClient(main_mod.app)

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
    db_path = str(tmp_path / "obs_1000.db")
    hp_in_db = _seed_test_db(db_path)
    assert hp_in_db >= 1

    main_mod.DB_PATH = db_path
    main_mod.CANDIDATES_CACHE = []
    main_mod.ensure_feedback_table()
    main_mod.preprocess_candidates()

    client = TestClient(main_mod.app)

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
