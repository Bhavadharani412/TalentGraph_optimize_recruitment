import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from scoring.honeypot import is_honeypot


def _make_cand(company: str, start_date: str, end_date: str = "2024-01-01", dur_months: int = 24, yoe: float = 2.0):
    return {
        "candidate_id": "TEST_1",
        "profile": {"years_of_experience": yoe},
        "skills": [],
        "career_history": [
            {
                "company": company,
                "title": "Software Engineer",
                "description": "Built backend services in Python.",
                "start_date": start_date,
                "end_date": end_date,
                "duration_months": dur_months,
            }
        ],
    }


def test_honeypot_negative_motorola_solutions_not_matched_as_ola():
    cand = _make_cand("Motorola Solutions", "2005-01-01", "2007-01-01", dur_months=24, yoe=2.0)
    flagged, reason = is_honeypot(cand)
    assert flagged is False, f"Unexpected false positive: {reason}"


def test_honeypot_negative_credit_suisse_and_accredited_not_matched_as_cred():
    for comp in ("Credit Suisse", "Accredited Analytics", "InCred Finance"):
        cand = _make_cand(comp, "2014-01-01", "2016-01-01", dur_months=24, yoe=2.0)
        flagged, reason = is_honeypot(cand)
        assert flagged is False, f"Unexpected false positive for {comp}: {reason}"


def test_honeypot_positive_ola_before_foundation():
    cand = _make_cand("Ola Cabs", "2008-01-01", "2010-01-01", dur_months=24, yoe=2.0)
    flagged, reason = is_honeypot(cand)
    assert flagged is True
    assert "2008" in reason


def test_honeypot_positive_cred_before_foundation():
    cand = _make_cand("CRED", "2016-01-01", "2018-01-01", dur_months=24, yoe=2.0)
    flagged, reason = is_honeypot(cand)
    assert flagged is True
    assert "2016" in reason


def test_honeypot_negative_valid_post_foundation_dates():
    cand_ola = _make_cand("Ola", "2015-01-01", "2017-01-01", dur_months=24, yoe=2.0)
    cand_cred = _make_cand("CRED", "2020-01-01", "2022-01-01", dur_months=24, yoe=2.0)
    assert is_honeypot(cand_ola)[0] is False
    assert is_honeypot(cand_cred)[0] is False


def test_honeypot_positive_zero_duration_expert_skills():
    cand = {
        "profile": {"years_of_experience": 5.0},
        "skills": [
            {"name": "Python", "duration_months": 0, "proficiency": "expert"},
            {"name": "PyTorch", "duration_months": 0, "proficiency": "advanced"},
            {"name": "FAISS", "duration_months": 0, "proficiency": "expert"},
        ],
        "career_history": [{"company": "Acme", "duration_months": 60}],
    }
    flagged, _ = is_honeypot(cand)
    assert flagged is True


def test_honeypot_positive_devops_react_mismatch():
    cand = {
        "profile": {"years_of_experience": 3.0},
        "skills": [],
        "career_history": [
            {
                "company": "Acme",
                "title": "Senior DevOps Engineer",
                "description": "Built frontend components in React and CSS.",
                "start_date": "2021-01-01",
                "end_date": "2024-01-01",
                "duration_months": 36,
            }
        ],
    }
    flagged, reason = is_honeypot(cand)
    assert flagged is True
    assert "DevOps" in reason
