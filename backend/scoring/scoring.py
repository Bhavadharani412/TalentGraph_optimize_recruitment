"""Single source of truth for candidate scoring and reasoning generation."""

from typing import Any

from .features import extract_candidate_features
from .honeypot import is_honeypot
from .normalization import combine_and_normalize_score, normalize_weights

PREFERRED_CITIES = (
    "pune",
    "noida",
    "delhi",
    "ncr",
    "hyderabad",
    "mumbai",
    "gurgaon",
    "ghaziabad",
    "faridabad",
)
TIER1_EXTRA_CITIES = ("bangalore", "chennai", "kolkata")


def _compute_yoe_score(yoe: float) -> float:
    if 6.0 <= yoe <= 8.5:
        return 1.0
    if 5.0 <= yoe < 6.0 or 8.5 < yoe <= 9.5:
        return 0.8
    if 4.0 <= yoe < 5.0 or 9.5 < yoe <= 11.0:
        return 0.5
    return 0.1


def _compute_location_score(loc_lower: str, willing_to_relocate: int | bool) -> tuple[float, bool]:
    in_preferred = any(city in loc_lower for city in PREFERRED_CITIES)
    if in_preferred:
        return 1.0, True
    in_tier1 = any(city in loc_lower for city in TIER1_EXTRA_CITIES)
    if in_tier1:
        return (0.9 if willing_to_relocate else 0.7), False
    if "india" in loc_lower:
        return (0.7 if willing_to_relocate else 0.4), False
    return (0.2 if willing_to_relocate else 0.05), False


def _compute_behavioral_score(cand: dict[str, Any]) -> float:
    notice = cand["notice_period_days"]
    if notice <= 30:
        notice_mult = 1.0
    elif notice <= 45:
        notice_mult = 0.9
    elif notice <= 60:
        notice_mult = 0.8
    elif notice <= 90:
        notice_mult = 0.6
    else:
        notice_mult = 0.4

    days_since_active = cand["days_since_active"]
    if days_since_active is None:
        active_mult = 0.5
    elif days_since_active <= 30:
        active_mult = 1.0
    elif days_since_active <= 90:
        active_mult = 0.8
    elif days_since_active <= 180:
        active_mult = 0.6
    else:
        active_mult = 0.2

    resp_rate = cand["recruiter_response_rate"]
    if resp_rate >= 0.6:
        resp_mult = 1.0
    elif resp_rate >= 0.3:
        resp_mult = 0.8
    else:
        resp_mult = 0.5

    return notice_mult * active_mult * resp_mult


def compute_dynamic_score(
    cand: dict[str, Any],
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
) -> float | None:
    """Score a preprocessed candidate feature dict with normalized weights."""
    if cand["all_service"]:
        return None

    loc_lower = cand.get("loc_lower") or f"{cand.get('location', '')}, {cand.get('country', '')}".lower()
    loc_score, _ = _compute_location_score(loc_lower, cand["willing_to_relocate"])
    if loc_score <= 0.1:
        return None

    if not (cand["has_embeddings"] or cand["has_vector_db"] or cand["has_eval"]):
        return None

    yoe_score = _compute_yoe_score(cand["years_of_experience"])

    skill_score = 0.0
    if cand["has_embeddings"]:
        skill_score += 0.25
    if cand["has_vector_db"]:
        skill_score += 0.25
    if cand["has_python"]:
        skill_score += 0.15
    if cand["has_eval"]:
        skill_score += 0.20
    skill_score += min(0.15, cand["nice_matches"] * 0.05)

    behavioral_score = _compute_behavioral_score(cand)

    bonus = 0.0
    if cand["open_to_work_flag"]:
        bonus += 0.05
    if cand["github_activity_score"] > 40:
        bonus += 0.05
    if cand["saved_by_recruiters_30d"] > 2:
        bonus += 0.05

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)
    weighted_sum = (
        (yoe_score * nw_exp)
        + (skill_score * nw_skills)
        + (loc_score * nw_loc)
        + (behavioral_score * nw_beh)
    )
    penalty_product = (
        cand["title_chaser_penalty"]
        * cand["cv_speech_penalty"]
        * cand["langchain_penalty"]
        * cand["research_penalty"]
    )
    return combine_and_normalize_score(weighted_sum, bonus, penalty_product)


def generate_reasoning(features: dict[str, Any]) -> str:
    """Generate human-readable explanation for a candidate's baseline score."""
    current_title = features.get("current_title") or "AI Engineer"
    current_comp = features.get("current_company") or ""
    yoe = features["years_of_experience"]
    notice = features["notice_period_days"]

    techs = []
    if features["has_embeddings"]:
        techs.append("dense embedding retrieval")
    if features["has_vector_db"]:
        techs.append("vector database indexing")
    if features["has_eval"]:
        techs.append("ranking evaluation frameworks")

    tech_phrase = " and ".join(techs) if techs else "applied machine learning"
    background = (
        f"current {current_title} at {current_comp}"
        if current_comp
        else f"{current_title} with a product company background"
    )
    sentence1 = f"Candidate is a {background} with {yoe:.1f} years of experience specializing in {tech_phrase}."

    loc_lower = features.get("loc_lower", "")
    in_pref = any(city in loc_lower for city in PREFERRED_CITIES)
    pref_city_str = "preferred Pune/Noida region" if in_pref else "willing to relocate to a target hybrid office"
    notice_str = f"an immediate {notice}-day notice period" if notice <= 30 else f"a notice period of {notice} days"
    sentence2 = f"They are based in the {pref_city_str} with {notice_str}."
    return f"{sentence1} {sentence2}"


def evaluate_candidate(
    cand: dict[str, Any],
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
) -> tuple[float | None, str]:
    """Run honeypot check + feature extraction + scoring on a raw candidate dict."""
    honeypot, hp_reason = is_honeypot(cand)
    if honeypot:
        return None, f"Honeypot: {hp_reason}"

    features = extract_candidate_features(cand)
    if features["all_service"]:
        return None, "Only worked at consulting firms"

    loc_score, _ = _compute_location_score(features["loc_lower"], features["willing_to_relocate"])
    if loc_score <= 0.1:
        return None, "Outside India and unwilling to relocate"

    if not (features["has_embeddings"] or features["has_vector_db"] or features["has_eval"]):
        return None, "No core ML/retrieval/eval skills"

    score = compute_dynamic_score(features, w_exp=w_exp, w_skills=w_skills, w_loc=w_loc, w_beh=w_beh)
    reasoning = generate_reasoning(features)
    return score, reasoning
