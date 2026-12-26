import json
import os
import sys
import urllib.error

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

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
from scoring.explainability import (
    DEFAULT_OLLAMA_MODEL,
    SlidingWindowRateLimiter,
    StructuredReasoning,
    build_judge_prompts,
    clear_reasoning_cache,
    generate_structured_reasoning,
)
from scoring.features import extract_candidate_features


def _sample_candidate():
    return {
        "candidate_id": "CAND_EXPLAIN_1",
        "profile": {
            "anonymized_name": "Priya Nair",
            "headline": "Senior AI Engineer",
            "summary": "Built dense retrieval pipelines with FAISS and NDCG evaluation.",
            "location": "Pune, Maharashtra",
            "country": "India",
            "years_of_experience": 7.0,
            "current_title": "Senior AI Engineer",
            "current_company": "Swiggy",
        },
        "skills": [
            {"name": "Embeddings", "duration_months": 36, "proficiency": "expert"},
            {"name": "FAISS", "duration_months": 24, "proficiency": "advanced"},
            {"name": "Python", "duration_months": 60, "proficiency": "expert"},
        ],
        "career_history": [
            {
                "company": "Swiggy",
                "title": "Senior AI Engineer",
                "description": "Designed FAISS retrieval and offline NDCG@10 benchmarks.",
                "start_date": "2022-01-01",
                "end_date": "2026-01-01",
                "duration_months": 48,
            },
            {
                "company": "Razorpay",
                "title": "ML Engineer",
                "description": "Built Python ranking pipelines.",
                "start_date": "2019-01-01",
                "end_date": "2022-01-01",
                "duration_months": 36,
            },
        ],
        "redrob_signals": {
            "notice_period_days": 30,
            "willing_to_relocate": True,
            "last_active_date": "2026-06-20",
            "recruiter_response_rate": 0.85,
            "open_to_work_flag": True,
            "github_activity_score": 55.0,
            "saved_by_recruiters_30d": 3,
        },
    }


@pytest.fixture(autouse=True)
def _reset_explainability_state():
    clear_reasoning_cache()
    yield
    clear_reasoning_cache()


def test_default_model_is_qwen25_7b():
    assert DEFAULT_OLLAMA_MODEL == "qwen2.5:7b"


def test_structured_reasoning_schema_validation():
    valid = StructuredReasoning.model_validate(
        {
            "match_strengths": ["  Strong FAISS experience  ", ""],
            "missing_skills": ["  Kubernetes  "],
            "trajectory_analysis": "  Steady progression from ML Engineer to Senior AI Engineer.  ",
        }
    )
    assert valid.match_strengths == ["Strong FAISS experience"]
    assert valid.missing_skills == ["Kubernetes"]
    assert valid.trajectory_analysis == "Steady progression from ML Engineer to Senior AI Engineer."

    with pytest.raises(ValidationError):
        StructuredReasoning.model_validate(
            {"match_strengths": [], "missing_skills": [], "trajectory_analysis": "Valid"}
        )

    with pytest.raises(ValidationError):
        StructuredReasoning.model_validate(
            {"match_strengths": ["Python"], "missing_skills": [], "trajectory_analysis": "   "}
        )


def test_build_judge_prompts_grounds_candidate_data():
    cand = _sample_candidate()
    features = extract_candidate_features(cand)
    sys_prompt, user_prompt = build_judge_prompts(cand, features, score=0.8123)
    assert "Never invent qualifications" in sys_prompt
    assert "Swiggy" in user_prompt
    assert "FAISS" in user_prompt
    assert "0.8123" in user_prompt


def test_generate_structured_reasoning_llm_success_and_caching():
    cand = _sample_candidate()
    features = extract_candidate_features(cand)
    calls = {"count": 0}

    def fake_llm(_sys_prompt: str, _user_prompt: str) -> str:
        calls["count"] += 1
        return json.dumps(
            {
                "match_strengths": [
                    "7.0 YOE in production dense retrieval at Swiggy and Razorpay.",
                    "Hands-on FAISS indexing and NDCG@10 evaluation.",
                ],
                "missing_skills": ["LoRA / LLM fine-tuning"],
                "trajectory_analysis": "Progressed from ML Engineer at Razorpay to Senior AI Engineer at Swiggy with strong tenure stability.",
            }
        )

    limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=60.0)
    res1 = generate_structured_reasoning(
        cand, features, rank=1, top_k=20, rate_limiter=limiter, llm_caller=fake_llm
    )
    assert res1.source == "llm"
    assert res1.model == "qwen2.5:7b"
    assert res1.cached is False
    assert len(res1.reasoning.match_strengths) == 2
    assert res1.fallback_reasoning

    res2 = generate_structured_reasoning(
        cand, features, rank=1, top_k=20, rate_limiter=limiter, llm_caller=fake_llm
    )
    assert res2.source == "llm"
    assert res2.cached is True
    assert calls["count"] == 1


def test_fallback_on_invalid_json_and_ollama_unavailable():
    cand = _sample_candidate()
    features = extract_candidate_features(cand)
    limiter = SlidingWindowRateLimiter(max_calls=10, window_seconds=60.0)

    res_bad_json = generate_structured_reasoning(
        cand,
        features,
        rank=1,
        rate_limiter=limiter,
        llm_caller=lambda _s, _u: "not valid json {",
        use_cache=False,
    )
    assert res_bad_json.source == "fallback"
    assert res_bad_json.fallback_reason and "Invalid LLM response" in res_bad_json.fallback_reason
    assert len(res_bad_json.reasoning.match_strengths) >= 1
    assert res_bad_json.fallback_reasoning

    def raise_unavailable(_s: str, _u: str) -> str:
        raise urllib.error.URLError("Connection refused")

    res_down = generate_structured_reasoning(
        cand,
        features,
        rank=1,
        rate_limiter=limiter,
        llm_caller=raise_unavailable,
        use_cache=False,
    )
    assert res_down.source == "fallback"
    assert res_down.fallback_reason and "LLM unavailable" in res_down.fallback_reason


def test_rate_limiting_and_top_k_gating():
    cand = _sample_candidate()
    features = extract_candidate_features(cand)
    calls = {"count": 0}

    def fake_llm(_s: str, _u: str) -> str:
        calls["count"] += 1
        return json.dumps(
            {
                "match_strengths": ["Strong FAISS and Python background."],
                "missing_skills": [],
                "trajectory_analysis": "Consistent product engineering career trajectory.",
            }
        )

    # Outside top-K should not invoke LLM
    limiter = SlidingWindowRateLimiter(max_calls=1, window_seconds=60.0)
    res_outside = generate_structured_reasoning(
        cand, features, rank=25, top_k=20, rate_limiter=limiter, llm_caller=fake_llm, use_cache=False
    )
    assert res_outside.source == "fallback"
    assert calls["count"] == 0

    # First in-bounds call succeeds; second hits rate limit
    res_ok = generate_structured_reasoning(
        cand, features, rank=1, top_k=20, rate_limiter=limiter, llm_caller=fake_llm, use_cache=False
    )
    assert res_ok.source == "llm"
    assert calls["count"] == 1

    res_limited = generate_structured_reasoning(
        cand, features, rank=1, top_k=20, rate_limiter=limiter, llm_caller=fake_llm, use_cache=False
    )
    assert res_limited.source == "fallback"
    assert res_limited.rate_limited is True
    assert calls["count"] == 1


def test_api_generate_reasoning_endpoint_llm_and_fallback(tmp_path, monkeypatch):
    db_path = str(tmp_path / "explain_test.db")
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
        batch.append(
            (
                cand["candidate_id"],
                p.get("anonymized_name"),
                p.get("headline"),
                p.get("summary"),
                p.get("location"),
                p.get("country"),
                p.get("years_of_experience", 0.0),
                p.get("current_title"),
                p.get("current_company"),
                1 if hp else 0,
                hp_reason if hp else None,
                sc,
                rsn,
                sig.get("notice_period_days", 90),
                1 if sig.get("willing_to_relocate") else 0,
                sig.get("last_active_date"),
                sig.get("recruiter_response_rate", 0.0),
                sig.get("github_activity_score", -1.0),
                json.dumps(cand),
            )
        )
    cur.executemany(
        "INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch
    )
    conn.commit()
    conn.close()

    main_mod.DB_PATH = db_path
    main_mod.CANDIDATES_CACHE = []
    main_mod.ensure_feedback_table()
    main_mod.preprocess_candidates()

    client = TestClient(main_mod.app)

    # 404 for unknown candidate
    resp_404 = client.post("/api/generate_reasoning/NON_EXISTENT")
    assert resp_404.status_code == 404

    # Mock Ollama success for top-ranked candidate CAND_0000031
    import scoring.explainability as explain_mod

    explain_mod._DEFAULT_RATE_LIMITER.reset()

    def mock_ollama(*_args, **_kwargs) -> str:
        return json.dumps(
            {
                "match_strengths": [
                    "Direct experience in Recommendation Systems, FAISS, and Pinecone.",
                    "Product engineering history at Swiggy, Uber, and Zomato.",
                ],
                "missing_skills": ["Explicit A/B testing metrics"],
                "trajectory_analysis": "Strong 6.0-year progression across Indian product engineering teams.",
            }
        )

    monkeypatch.setattr(explain_mod, "call_ollama_chat", mock_ollama)
    resp_llm = client.post("/api/generate_reasoning/CAND_0000031")
    assert resp_llm.status_code == 200
    body = resp_llm.json()
    assert body["source"] == "llm"
    assert body["model"] == "qwen2.5:7b"
    assert len(body["reasoning"]["match_strengths"]) == 2
    assert body["fallback_reasoning"]

    # Mock Ollama offline -> graceful fallback
    clear_reasoning_cache()
    explain_mod._DEFAULT_RATE_LIMITER.reset()

    def mock_ollama_down(*_args, **_kwargs) -> str:
        raise urllib.error.URLError("Ollama server not running")

    monkeypatch.setattr(explain_mod, "call_ollama_chat", mock_ollama_down)
    resp_fb = client.get("/api/generate_reasoning/CAND_0000031")
    assert resp_fb.status_code == 200
    fb_body = resp_fb.json()
    assert fb_body["source"] == "fallback"
    assert len(fb_body["reasoning"]["match_strengths"]) >= 1
    assert fb_body["fallback_reasoning"]
