"""Single source of truth for hybrid (semantic + rule-based) candidate scoring."""

from typing import Any

from app.config import (
    BehavioralConfig,
    LocationConfig,
    ScoringConfig,
    YoeConfig,
    get_scoring_config,
)

from .embeddings import DEFAULT_JD_QUERY, build_candidate_text, semantic_similarity_texts
from .features import extract_candidate_features
from .honeypot import is_honeypot
from .normalization import combine_and_normalize_score, normalize_weights

_cfg = get_scoring_config()
PREFERRED_CITIES = _cfg.location.preferred_cities
TIER1_EXTRA_CITIES = _cfg.location.tier1_extra_cities

SEMANTIC_WEIGHT = _cfg.hybrid.semantic_weight
RULE_WEIGHT = _cfg.hybrid.rule_weight
SEMANTIC_QUALIFICATION_THRESHOLD = _cfg.hybrid.semantic_qualification_threshold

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


def _compute_yoe_score(yoe: float, yoe_cfg: YoeConfig | None = None) -> float:
    cfg = yoe_cfg or get_scoring_config().yoe
    if cfg.ideal_min <= yoe <= cfg.ideal_max:
        return cfg.ideal_score
    if cfg.near_min <= yoe <= cfg.near_max:
        return cfg.near_score
    if cfg.acceptable_min <= yoe <= cfg.acceptable_max:
        return cfg.acceptable_score
    return cfg.fallback_score


def _compute_location_score(
    loc_lower: str,
    willing_to_relocate: int | bool,
    loc_cfg: LocationConfig | None = None,
) -> tuple[float, bool]:
    cfg = loc_cfg or get_scoring_config().location
    in_preferred = any(city in loc_lower for city in cfg.preferred_cities)
    if in_preferred:
        return cfg.preferred_score, True
    in_tier1 = any(city in loc_lower for city in cfg.tier1_extra_cities)
    if in_tier1:
        return (cfg.tier1_relocate_score if willing_to_relocate else cfg.tier1_no_relocate_score), False
    if "india" in loc_lower:
        return (cfg.india_relocate_score if willing_to_relocate else cfg.india_no_relocate_score), False
    return (
        cfg.international_relocate_score if willing_to_relocate else cfg.international_no_relocate_score
    ), False


def _compute_behavioral_score(
    cand: dict[str, Any],
    beh_cfg: BehavioralConfig | None = None,
) -> float:
    cfg = beh_cfg or get_scoring_config().behavioral

    notice = cand["notice_period_days"]
    notice_mult = cfg.notice_period_fallback_multiplier
    for tier in sorted(cfg.notice_period_tiers, key=lambda t: t.max_days):
        if notice <= tier.max_days:
            notice_mult = tier.multiplier
            break

    days_since_active = cand["days_since_active"]
    if days_since_active is None:
        active_mult = cfg.days_since_active_missing_multiplier
    else:
        active_mult = cfg.days_since_active_fallback_multiplier
        for tier in sorted(cfg.days_since_active_tiers, key=lambda t: t.max_days):
            if days_since_active <= tier.max_days:
                active_mult = tier.multiplier
                break

    resp_rate = cand["recruiter_response_rate"]
    resp_mult = cfg.recruiter_response_fallback_multiplier
    for tier in sorted(cfg.recruiter_response_tiers, key=lambda t: t.min_rate, reverse=True):
        if resp_rate >= tier.min_rate:
            resp_mult = tier.multiplier
            break

    return notice_mult * active_mult * resp_mult


def _is_engineering_title(title: str) -> bool:
    t = (title or "").lower()
    return any(k in t for k in _ENGINEERING_TITLE_KEYWORDS)


def compute_dynamic_score(
    cand: dict[str, Any],
    w_exp: float | None = None,
    w_skills: float | None = None,
    w_loc: float | None = None,
    w_beh: float | None = None,
    semantic_score: float | None = None,
    semantic_weight: float | None = None,
    config: ScoringConfig | None = None,
) -> float | None:
    """Compute hybrid candidate score combining dense vector cosine similarity and 4-factor rule score."""
    if cand["all_service"]:
        return None

    cfg = config or get_scoring_config()

    loc_lower = cand.get("loc_lower") or f"{cand.get('location', '')}, {cand.get('country', '')}".lower()
    loc_score, _ = _compute_location_score(loc_lower, cand["willing_to_relocate"], cfg.location)
    if loc_score <= cfg.location.min_location_score:
        return None

    sem_val = semantic_score if semantic_score is not None else cand.get("semantic_score")
    has_lexical_core = bool(cand["has_embeddings"] or cand["has_vector_db"] or cand["has_eval"])
    has_semantic_core = bool(
        cand.get("has_semantic_ml_equiv")
        and _is_engineering_title(cand.get("current_title", ""))
        and (sem_val is None or sem_val >= cfg.hybrid.semantic_qualification_threshold)
    )

    if not (has_lexical_core or has_semantic_core):
        return None

    yoe_score = _compute_yoe_score(cand["years_of_experience"], cfg.yoe)

    skills_cfg = cfg.skills
    skill_score = 0.0
    if cand["has_embeddings"]:
        skill_score += skills_cfg.embeddings_score
    elif has_semantic_core:
        skill_score += skills_cfg.semantic_core_fallback_score
    if cand["has_vector_db"]:
        skill_score += skills_cfg.vector_db_score
    if cand["has_python"]:
        skill_score += skills_cfg.python_score
    if cand["has_eval"]:
        skill_score += skills_cfg.eval_score
    skill_score += min(skills_cfg.nice_to_have_max, cand["nice_matches"] * skills_cfg.nice_to_have_per_match)

    behavioral_score = _compute_behavioral_score(cand, cfg.behavioral)

    bonuses_cfg = cfg.bonuses
    bonus = 0.0
    if cand["open_to_work_flag"]:
        bonus += bonuses_cfg.open_to_work
    if cand["github_activity_score"] > bonuses_cfg.github_activity_threshold:
        bonus += bonuses_cfg.github_activity
    if cand["saved_by_recruiters_30d"] > bonuses_cfg.saved_by_recruiters_threshold:
        bonus += bonuses_cfg.saved_by_recruiters

    fw = cfg.factor_weights
    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(
        fw.experience if w_exp is None else w_exp,
        fw.skills if w_skills is None else w_skills,
        fw.location if w_loc is None else w_loc,
        fw.behavioral if w_beh is None else w_beh,
        default_weights=fw.as_tuple(),
    )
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

    rule_normalized = combine_and_normalize_score(
        weighted_sum, bonus, 1.0, max_bonus=bonuses_cfg.max_bonus
    )

    if sem_val is not None:
        bounded_sem = max(0.0, min(1.0, float(sem_val)))
        resolved_sw = cfg.hybrid.semantic_weight if semantic_weight is None else semantic_weight
        sw = max(0.0, min(1.0, float(resolved_sw)))
        # Calibrate semantic similarity with multi-factor readiness (YOE, location, availability)
        calibrated_sem = min(
            1.0,
            bounded_sem * (cfg.hybrid.calibration_base + cfg.hybrid.calibration_scale * rule_normalized),
        )
        hybrid_base = (sw * calibrated_sem) + ((1.0 - sw) * rule_normalized)
        return hybrid_base * max(0.0, min(1.0, penalty_product))

    return rule_normalized * max(0.0, min(1.0, penalty_product))


def generate_reasoning(
    features: dict[str, Any],
    loc_cfg: LocationConfig | None = None,
) -> str:
    """Generate human-readable explanation for a candidate's baseline score."""
    cfg = loc_cfg or get_scoring_config().location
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
    in_pref = any(city in loc_lower for city in cfg.preferred_cities)
    pref_city_str = "preferred Pune/Noida region" if in_pref else "willing to relocate to a target hybrid office"
    notice_str = f"an immediate {notice}-day notice period" if notice <= 30 else f"a notice period of {notice} days"
    sentence2 = f"They are based in the {pref_city_str} with {notice_str}."
    return f"{sentence1} {sentence2}"


def evaluate_candidate(
    cand: dict[str, Any],
    w_exp: float | None = None,
    w_skills: float | None = None,
    w_loc: float | None = None,
    w_beh: float | None = None,
    semantic_score: float | None = None,
    jd_query: str | None = None,
    config: ScoringConfig | None = None,
) -> tuple[float | None, str]:
    """Run honeypot check + feature extraction + hybrid scoring on a raw candidate dict."""
    cfg = config or get_scoring_config()
    honeypot, hp_reason = is_honeypot(cand)
    if honeypot:
        return None, f"Honeypot: {hp_reason}"

    features = extract_candidate_features(cand, config=cfg)
    if features["all_service"]:
        return None, "Only worked at consulting firms"

    loc_score, _ = _compute_location_score(
        features["loc_lower"], features["willing_to_relocate"], cfg.location
    )
    if loc_score <= cfg.location.min_location_score:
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
        config=cfg,
    )
    if score is None:
        return None, "No core ML/retrieval/eval skills"

    reasoning = generate_reasoning(features, cfg.location)
    return score, reasoning
