"""Shared feature extraction for candidate ingestion and runtime scoring."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from backend.core.config_loader import JDConfig, ScoringConfig, get_jd_config, get_scoring_config

logger = logging.getLogger(__name__)

_jd_init = get_jd_config()
SERVICES_COMPANIES: set[str] = set(_jd_init.services_companies)
EMBEDDINGS_SKILLS = frozenset(_jd_init.skills_taxonomy.embeddings)
VECTOR_DB_SKILLS = frozenset(_jd_init.skills_taxonomy.vector_db)
EVAL_KEYWORDS = list(_jd_init.skills_taxonomy.eval_keywords)
NICE_TO_HAVES = list(_jd_init.skills_taxonomy.nice_to_haves)
CV_SPEECH_SKILLS = frozenset(_jd_init.skills_taxonomy.cv_speech)
NLP_IR_SKILLS = frozenset(_jd_init.skills_taxonomy.nlp_ir)
PRE_LLM_ML_SKILLS = frozenset(_jd_init.skills_taxonomy.pre_llm_ml)

_PRE_LLM_TEXT_PATTERN = re.compile(
    r"(?<!\w)(?:scikit-learn|xgboost|pytorch|tensorflow)(?!\w)",
    re.IGNORECASE,
)

_COMPILED_CACHE: dict[tuple[str, ...], re.Pattern[str]] = {}
_NICE_CACHE: dict[tuple[str, ...], list[tuple[str, re.Pattern[str]]]] = {}


def _compile_union(terms: tuple[str, ...]) -> re.Pattern[str]:
    cached = _COMPILED_CACHE.get(terms)
    if cached is not None:
        return cached
    ordered = sorted(terms, key=len, reverse=True)
    pat = re.compile("|".join(rf"(?<!\w){re.escape(t)}(?!\w)" for t in ordered), re.IGNORECASE)
    _COMPILED_CACHE[terms] = pat
    return pat


def _compile_nice(terms: tuple[str, ...]) -> list[tuple[str, re.Pattern[str]]]:
    cached = _NICE_CACHE.get(terms)
    if cached is not None:
        return cached
    pats = [(sk, re.compile(rf"(?<!\w){re.escape(sk)}(?!\w)", re.IGNORECASE)) for sk in terms]
    _NICE_CACHE[terms] = pats
    return pats


def parse_date(date_str: str | None) -> datetime | None:
    """Parse YYYY-MM-DD date string; returns None on missing or invalid input."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        logger.debug("Could not parse date %r: %s", date_str, exc)
        return None


def extract_candidate_features(
    cand: dict[str, Any],
    *,
    is_honeypot: int = 0,
    honeypot_reason: str | None = None,
    base_score: float = 0.0,
    base_reasoning: str = "",
    config: ScoringConfig | None = None,
    jd_config: JDConfig | None = None,
) -> dict[str, Any]:
    """Extract normalized scoring features from a raw candidate JSON record."""
    cfg = config or get_scoring_config()
    jd = jd_config or get_jd_config()
    penalties = cfg.penalties
    tax = jd.skills_taxonomy

    profile = cand.get("profile", {})
    skills = cand.get("skills", [])
    history = cand.get("career_history", [])
    signals = cand.get("redrob_signals", {})

    yoe = float(profile.get("years_of_experience", 0.0) or 0.0)
    skill_names = {s["name"].lower() for s in skills if s.get("name")}

    has_embeddings = bool(skill_names & frozenset(tax.embeddings))
    has_vector_db = bool(skill_names & frozenset(tax.vector_db))
    has_python = "python" in skill_names
    has_semantic_ml_equiv = bool(skill_names & frozenset(tax.semantic_ml_equiv))

    text_parts = [profile.get("summary") or "", profile.get("headline") or ""]
    text_parts.extend((j.get("description") or "") for j in history)
    full_text_lower = " ".join(text_parts).lower()

    eval_pattern = _compile_union(tax.eval_keywords)
    has_eval = (
        (
            "ndcg" in full_text_lower
            or "mrr" in full_text_lower
            or "map" in full_text_lower
            or "test" in full_text_lower
            or "eval" in full_text_lower
        )
        and bool(eval_pattern.search(full_text_lower))
    )

    nice_matches = sum(
        1
        for sk, pat in _compile_nice(tax.nice_to_haves)
        if sk in skill_names or (sk in full_text_lower and pat.search(full_text_lower))
    )

    services_set = set(jd.services_companies)
    services_pattern = _compile_union(jd.services_companies)
    all_service = True
    has_product = False
    company_durations = []
    for j in history:
        comp_lower = (j.get("company") or "").strip().lower()
        dur = j.get("duration_months", 0) or 0
        is_service = comp_lower in services_set or (
            any(sc in comp_lower for sc in services_set)
            and bool(services_pattern.search(comp_lower))
        )
        if not is_service:
            all_service = False
            has_product = True
        company_durations.append(dur)

    avg_duration = sum(company_durations) / len(company_durations) if company_durations else 0.0
    title_chaser_penalty = (
        penalties.title_chaser_multiplier
        if (
            len(company_durations) >= penalties.title_chaser_min_jobs
            and avg_duration < penalties.title_chaser_max_avg_months
        )
        else 1.0
    )

    has_cv_speech = bool(skill_names & frozenset(tax.cv_speech))
    has_nlp_ir = bool(skill_names & frozenset(tax.nlp_ir)) or has_embeddings or has_vector_db
    cv_speech_penalty = penalties.cv_speech_multiplier if (has_cv_speech and not has_nlp_ir) else 1.0

    has_langchain_rag = bool(skill_names & {"langchain", "rag"})
    has_pre_llm_ml = bool(skill_names & frozenset(tax.pre_llm_ml)) or (
        yoe > 4.0
        and any(k in full_text_lower for k in ("scikit-learn", "xgboost", "pytorch", "tensorflow"))
        and bool(_PRE_LLM_TEXT_PATTERN.search(full_text_lower))
    )
    langchain_penalty = penalties.langchain_multiplier if (has_langchain_rag and not has_pre_llm_ml) else 1.0

    current_title = (profile.get("current_title") or "").lower()
    is_pure_research = any(
        kw in current_title for kw in ("researcher", "scientist", "academic", "postdoc")
    ) and not any(kw in current_title for kw in ("engineer", "developer", "lead", "manager"))
    research_penalty = penalties.research_multiplier if is_pure_research else 1.0

    last_active = parse_date(signals.get("last_active_date"))
    days_since_active = (cfg.ref_datetime - last_active).days if last_active else None

    location = profile.get("location") or ""
    country = profile.get("country") or ""

    return {
        "candidate_id": cand.get("candidate_id"),
        "name": profile.get("anonymized_name") or "",
        "headline": profile.get("headline") or "",
        "current_title": profile.get("current_title") or "",
        "current_company": profile.get("current_company") or "",
        "years_of_experience": yoe,
        "location": location,
        "country": country,
        "loc_lower": f"{location}, {country}".lower(),
        "is_honeypot": is_honeypot,
        "honeypot_reason": honeypot_reason,
        "base_score": base_score,
        "base_reasoning": base_reasoning,
        "notice_period_days": signals.get("notice_period_days", 90),
        "willing_to_relocate": 1 if signals.get("willing_to_relocate") else 0,
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0) or 0.0,
        "github_activity_score": signals.get("github_activity_score", -1.0),
        "days_since_active": days_since_active,
        "open_to_work_flag": 1 if signals.get("open_to_work_flag") else 0,
        "saved_by_recruiters_30d": signals.get("saved_by_recruiters_30d", 0) or 0,
        "has_embeddings": has_embeddings,
        "has_vector_db": has_vector_db,
        "has_python": has_python,
        "has_eval": has_eval,
        "has_semantic_ml_equiv": has_semantic_ml_equiv,
        "nice_matches": nice_matches,
        "has_product": has_product,
        "all_service": all_service,
        "title_chaser_penalty": title_chaser_penalty,
        "cv_speech_penalty": cv_speech_penalty,
        "langchain_penalty": langchain_penalty,
        "research_penalty": research_penalty,
        "skills_list": [s["name"].lower() for s in skills if s.get("name")],
        "search_text": (
            f"{profile.get('anonymized_name') or ''} "
            f"{profile.get('headline') or ''} "
            f"{profile.get('current_title') or ''} "
            f"{profile.get('current_company') or ''}"
        ).lower(),
    }
