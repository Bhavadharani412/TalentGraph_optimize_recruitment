import os
import sys

import pytest
import yaml
from pydantic import ValidationError

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import ScoringConfig, load_scoring_config, reload_scoring_config
from scoring.scoring import evaluate_candidate


def _sample_candidate(**overrides):
    cand = {
        "candidate_id": "CAND_CFG_TEST",
        "profile": {
            "anonymized_name": "Config Test User",
            "headline": "AI Engineer",
            "summary": "Built dense retrieval systems evaluated with NDCG.",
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
            }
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


@pytest.fixture(autouse=True)
def _restore_default_config():
    """Ensure every test starts and ends with the repository's default scoring config."""
    reload_scoring_config()
    yield
    reload_scoring_config()


def test_scoring_adapts_when_config_file_modified(tmp_path):
    cand = _sample_candidate()
    baseline_score, _ = evaluate_candidate(cand, semantic_score=0.90)
    assert baseline_score is not None

    cfg_path = tmp_path / "custom_scoring.yaml"
    custom_cfg = {
        "hybrid": {
            "semantic_weight": 0.10,
            "rule_weight": 0.90,
        },
        "yoe": {
            "ideal_min": 10.0,
            "ideal_max": 12.0,
            "ideal_score": 1.0,
            "near_min": 9.0,
            "near_max": 13.0,
            "near_score": 0.8,
            "acceptable_min": 8.0,
            "acceptable_max": 14.0,
            "acceptable_score": 0.5,
            "fallback_score": 0.1,
        },
        "location": {
            "preferred_cities": ["bangalore"],
            "preferred_score": 1.0,
            "india_relocate_score": 0.3,
        },
    }
    cfg_path.write_text(yaml.safe_dump(custom_cfg), encoding="utf-8")

    reload_scoring_config(cfg_path)
    modified_score, _ = evaluate_candidate(cand, semantic_score=0.90)
    assert modified_score is not None
    assert modified_score < baseline_score


def test_penalty_multiplier_from_config_affects_score(tmp_path):
    cand = _sample_candidate(
        career_history=[
            {
                "company": "StartupA",
                "title": "AI Engineer",
                "start_date": "2025-01-01",
                "end_date": "2026-01-01",
                "duration_months": 12,
            },
            {
                "company": "StartupB",
                "title": "AI Engineer",
                "start_date": "2024-01-01",
                "end_date": "2025-01-01",
                "duration_months": 12,
            },
            {
                "company": "StartupC",
                "title": "AI Engineer",
                "start_date": "2023-01-01",
                "end_date": "2024-01-01",
                "duration_months": 12,
            },
        ]
    )
    cand["profile"]["years_of_experience"] = 4.0
    default_score, _ = evaluate_candidate(cand)
    assert default_score is not None

    cfg_path = tmp_path / "strict_penalty.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"penalties": {"title_chaser_multiplier": 0.25}}),
        encoding="utf-8",
    )
    reload_scoring_config(cfg_path)
    strict_score, _ = evaluate_candidate(cand)
    assert strict_score is not None
    assert strict_score < default_score


def test_partial_config_uses_sensible_defaults(tmp_path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text("", encoding="utf-8")
    cfg = load_scoring_config(cfg_path)
    assert cfg == ScoringConfig()
    assert cfg.hybrid.semantic_weight == 0.60
    assert cfg.factor_weights.as_tuple() == (0.25, 0.45, 0.15, 0.15)


def test_missing_explicit_config_raises():
    with pytest.raises(FileNotFoundError):
        load_scoring_config("non_existent_scoring_config.yaml")


def test_invalid_config_parameters_fail_validation(tmp_path):
    bad_hybrid = tmp_path / "bad_hybrid.yaml"
    bad_hybrid.write_text(
        yaml.safe_dump({"hybrid": {"semantic_weight": 0.7, "rule_weight": 0.7}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_scoring_config(bad_hybrid)

    bad_yoe = tmp_path / "bad_yoe.yaml"
    bad_yoe.write_text(
        yaml.safe_dump({"yoe": {"ideal_min": 10.0, "ideal_max": 5.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_scoring_config(bad_yoe)

    bad_weights = tmp_path / "bad_weights.yaml"
    bad_weights.write_text(
        yaml.safe_dump(
            {"factor_weights": {"experience": 0.0, "skills": 0.0, "location": 0.0, "behavioral": 0.0}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_scoring_config(bad_weights)
