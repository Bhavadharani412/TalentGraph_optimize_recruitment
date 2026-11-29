import json
import os
import sys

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


def test_api_cors_and_endpoints(tmp_path):
    db_path = str(tmp_path / "test_candidates.db")
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)

    conn = ingest_mod.init_db(db_path)
    cur = conn.cursor()
    batch = []
    for cand in samples:
        hp, hp_reason = ingest_mod.is_honeypot(cand)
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

    main_mod.DB_PATH = db_path
    main_mod.CANDIDATES_CACHE = []
    main_mod.ensure_feedback_table()
    main_mod.preprocess_candidates()

    client = TestClient(main_mod.app)

    # Allowed origin receives explicit ACAO header
    resp_ok = client.get("/api/stats", headers={"Origin": "http://localhost:5173"})
    assert resp_ok.status_code == 200
    assert resp_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert resp_ok.json()["total"] == 50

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
