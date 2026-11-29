"""Single source of truth for hybrid (60% semantic + 40% rule-based) candidate scoring."""

from typing import Any

from .embeddings import DEFAULT_JD_QUERY, build_candidate_text, embed_text, semantic_similarity_texts
from .features import extract_candidate_features
from .honeypot import is_honeypot
from .normalization import MAX_BONUS, combine_and_normalize_score, normalize_weights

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

SEMANTIC_WEIGHT = 0.60
RULE_WEIGHT = 0.40
SEMANTIC_QUALIFICATION_THRESHOLD = 0.35

_ENGINEERING_TITLE_KEYWORDS = (
    "engineer",
    "developer",
    "scientist",
    "researcher",
    "ml",
    "ai",
    "data",
    "architect",
)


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


def _is_engineering_title(title: str) -> bool:
    t = (title or "").lower()
    return any(k in t for k in _ENGINEERING_TITLE_KEYWORDS)


def compute_dynamic_score(
    cand: dict[str, Any],
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
    semantic_score: float | None = None,
    semantic_weight: float = SEMANTIC_WEIGHT,
) -> float | None:
    """Compute hybrid candidate score combining dense vector cosine similarity and 4-factor rule score."""
    if cand["all_service"]:
        return None

    loc_lower = cand.get("loc_lower") or f"{cand.get('location', '')}, {cand.get('country', '')}".lower()
    loc_score, _ = _compute_location_score(loc_lower, cand["willing_to_relocate"])
    if loc_score <= 0.1:
        return None

    sem_val = semantic_score if semantic_score is not None else cand.get("semantic_score")
    has_lexical_core = bool(cand["has_embeddings"] or cand["has_vector_db"] or cand["has_eval"])
    has_semantic_core = bool(
        cand.get("has_semantic_ml_equiv")
        and _is_engineering_title(cand.get("current_title", ""))
        and (sem_val is None or sem_val >= SEMANTIC_QUALIFICATION_THRESHOLD)
    )

    if not (has_lexical_core or has_semantic_core):
        return None

    yoe_score = _compute_yoe_score(cand["years_of_experience"])

    skill_score = 0.0
    if cand["has_embeddings"]:
        skill_score += 0.25
    elif has_semantic_core:
        skill_score += 0.20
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

    rule_normalized = combine_and_normalize_score(weighted_sum, bonus, 1.0, max_bonus=MAX_BONUS)

    if sem_val is not None:
        bounded_sem = max(0.0, min(1.0, float(sem_val)))
        sw = max(0.0, min(1.0, float(semantic_weight)))
        # Calibrate semantic similarity with multi-factor readiness (YOE, location, availability)
        calibrated_sem = min(1.0, bounded_sem * (0.4 + 0.9 * rule_normalized))
        hybrid_base = (sw * calibrated_sem) + ((1.0 - sw) * rule_normalized)
        return hybrid_base * max(0.0, min(1.0, penalty_product))

    return rule_normalized * max(0.0, min(1.0, penalty_product))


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
    if not techs and features.get("has_semantic_ml_equiv"):
        techs.append("recommendation and retrieval systems")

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
    semantic_score: float | None = None,
    jd_query: str | None = None,
) -> tuple[float | None, str]:
    """Run honeypot check + feature extraction + hybrid scoring on a raw candidate dict."""
    honeypot, hp_reason = is_honeypot(cand)
    if honeypot:
        return None, f"Honeypot: {hp_reason}"

    features = extract_candidate_features(cand)
    if features["all_service"]:
        return None, "Only worked at consulting firms"

    loc_score, _ = _compute_location_score(features["loc_lower"], features["willing_to_relocate"])
    if loc_score <= 0.1:
        return None, "Outside India and unwilling to relocate"

    if semantic_score is None and jd_query is not None:
        cand_text = build_candidate_text(cand)
        semantic_score = semantic_similarity_texts(jd_query or DEFAULT_JD_QUERY, cand_text)

    features["semantic_score"] = semantic_score
    score = compute_dynamic_score(
        features,
        w_exp=w_exp,
        w_skills=w_skills,
        w_loc=w_loc,
        w_beh=w_beh,
        semantic_score=semantic_score,
    )
    if score is None:
        return None, "No core ML/retrieval/eval skills"

    reasoning = generate_reasoning(features)
    return score, reasoning
