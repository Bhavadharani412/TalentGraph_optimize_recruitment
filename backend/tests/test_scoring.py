import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from scoring.features import extract_candidate_features
from scoring.scoring import compute_dynamic_score, evaluate_candidate


def _base_candidate(**overrides):
    cand = {
        "candidate_id": "CAND_TEST",
        "profile": {
            "anonymized_name": "Test User",
            "headline": "AI Engineer",
            "summary": "Built dense retrieval systems.",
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
                "description": "Built vector search.",
                "start_date": "2022-01-01",
                "end_date": "2026-01-01",
                "duration_months": 48,
            },
            {
                "company": "Razorpay",
                "title": "ML Engineer",
                "description": "Trained ranking models.",
                "start_date": "2019-01-01",
                "end_date": "2022-01-01",
                "duration_months": 36,
            },
        ],
        "redrob_signals": {
            "notice_period_days": 15,
            "willing_to_relocate": True,
            "last_active_date": "2026-06-20",
            "recruiter_response_rate": 0.9,
            "open_to_work_flag": False,
            "github_activity_score": 10.0,
            "saved_by_recruiters_30d": 0,
        },
    }
    cand.update(overrides)
    return cand


def test_map_substring_does_not_trigger_eval_keyword():
    cand = _base_candidate()
    cand["profile"]["summary"] = "Owned product roadmap, heatmap analytics, and sitemap generation."
    features = extract_candidate_features(cand)
    assert features["has_eval"] is False


def test_map_word_boundary_triggers_eval_keyword():
    cand = _base_candidate()
    cand["profile"]["summary"] = "Evaluated retrieval pipelines using MAP and NDCG@10."
    features = extract_candidate_features(cand)
    assert features["has_eval"] is True


def test_services_company_word_boundary_no_false_positive():
    cand = _base_candidate()
    cand["career_history"] = [
        {
            "company": "Schlumberger",
            "title": "ML Engineer",
            "description": "Applied ML",
            "start_date": "2019-01-01",
            "end_date": "2026-01-01",
            "duration_months": 84,
        }
    ]
    features = extract_candidate_features(cand)
    assert features["all_service"] is False


def test_no_clipping_ties_at_top():
    cand_one_bonus = _base_candidate()
    cand_one_bonus["profile"]["summary"] = "Evaluated ranking with NDCG and A/B test."
    cand_one_bonus["skills"].extend([
        {"name": "LoRA", "duration_months": 12, "proficiency": "advanced"},
        {"name": "XGBoost", "duration_months": 24, "proficiency": "advanced"},
        {"name": "Distributed Systems", "duration_months": 24, "proficiency": "advanced"},
    ])
    cand_one_bonus["redrob_signals"]["open_to_work_flag"] = True

    cand_three_bonuses = _base_candidate()
    cand_three_bonuses["profile"]["summary"] = "Evaluated ranking with NDCG and A/B test."
    cand_three_bonuses["skills"].extend([
        {"name": "LoRA", "duration_months": 12, "proficiency": "advanced"},
        {"name": "XGBoost", "duration_months": 24, "proficiency": "advanced"},
        {"name": "Distributed Systems", "duration_months": 24, "proficiency": "advanced"},
    ])
    cand_three_bonuses["redrob_signals"]["open_to_work_flag"] = True
    cand_three_bonuses["redrob_signals"]["github_activity_score"] = 85.0
    cand_three_bonuses["redrob_signals"]["saved_by_recruiters_30d"] = 5

    s1, _ = evaluate_candidate(cand_one_bonus)
    s2, _ = evaluate_candidate(cand_three_bonuses)
    assert s1 is not None and s2 is not None
    assert 0.0 < s1 < s2 <= 1.0


def test_single_source_of_truth_consistency():
    cand = _base_candidate()
    eval_score, _ = evaluate_candidate(cand)
    features = extract_candidate_features(cand)
    dyn_score = compute_dynamic_score(features)
    assert eval_score == dyn_score
