"""Shared feature extraction for candidate ingestion and runtime scoring."""

import logging
import re
from datetime import datetime
from typing import Any

from app.config import ScoringConfig, get_scoring_config

logger = logging.getLogger(__name__)

REF_DATE = datetime(2026, 6, 28)

SERVICES_COMPANIES: set[str] = {
    "infosys",
    "wipro",
    "tcs",
    "tata consultancy services",
    "capgemini",
    "hcl",
    "mindtree",
    "accenture",
    "cognizant",
    "tech mahindra",
    "mphasis",
    "genpact",
    "genpact ai",
}

_SERVICES_PATTERN = re.compile(
    "|".join(rf"(?<!\w){re.escape(sc)}(?!\w)" for sc in sorted(SERVICES_COMPANIES, key=len, reverse=True)),
    re.IGNORECASE,
)

EMBEDDINGS_SKILLS = frozenset({
    "sentence transformers",
    "embeddings",
    "semantic search",
    "vector search",
    "vector representations",
})

VECTOR_DB_SKILLS = frozenset({
    "pinecone",
    "faiss",
    "weaviate",
    "milvus",
    "qdrant",
    "pgvector",
    "elasticsearch",
    "opensearch",
})

EVAL_KEYWORDS = [
    "ndcg",
    "mrr",
    "map",
    "a/b test",
    "ab test",
    "offline evaluation",
    "evaluation framework",
]

# Word-boundary regex prevents "map" from matching "roadmap", "heatmap", "sitemap", etc.
_EVAL_PATTERN = re.compile(
    "|".join(rf"(?<!\w){re.escape(kw)}(?!\w)" for kw in EVAL_KEYWORDS),
    re.IGNORECASE,
)

NICE_TO_HAVES = [
    "lora",
    "qlora",
    "peft",
    "xgboost",
    "learning-to-rank",
    "distributed systems",
    "inference optimization",
]
_NICE_PATTERNS = [
    (sk, re.compile(rf"(?<!\w){re.escape(sk)}(?!\w)", re.IGNORECASE))
    for sk in NICE_TO_HAVES
]

CV_SPEECH_SKILLS = frozenset({
    "computer vision",
    "image classification",
    "yolo",
    "speech recognition",
    "tts",
    "diffusion models",
})

NLP_IR_SKILLS = frozenset({"nlp", "information retrieval", "semantic search", "rag"})

PRE_LLM_ML_SKILLS = frozenset({
    "machine learning",
    "deep learning",
    "nlp",
    "sentence transformers",
    "tensorflow",
    "pytorch",
    "scikit-learn",
})

_PRE_LLM_TEXT_PATTERN = re.compile(
    r"(?<!\w)(?:scikit-learn|xgboost|pytorch|tensorflow)(?!\w)",
    re.IGNORECASE,
)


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
) -> dict[str, Any]:
    """Extract normalized scoring features from a raw candidate JSON record."""
    cfg = config or get_scoring_config()
    penalties = cfg.penalties
    profile = cand.get("profile", {})
    skills = cand.get("skills", [])
    history = cand.get("career_history", [])
    signals = cand.get("redrob_signals", {})

    yoe = float(profile.get("years_of_experience", 0.0) or 0.0)
    skill_names = {s["name"].lower() for s in skills if s.get("name")}

    has_embeddings = bool(skill_names & EMBEDDINGS_SKILLS)
    has_vector_db = bool(skill_names & VECTOR_DB_SKILLS)
    has_python = "python" in skill_names
    has_semantic_ml_equiv = bool(
        skill_names
        & {
            "recommendation systems",
            "haystack",
            "rag",
            "information retrieval",
            "fine-tuning llms",
            "hugging face transformers",
        }
    )

    text_parts = [profile.get("summary") or "", profile.get("headline") or ""]
    text_parts.extend((j.get("description") or "") for j in history)
    full_text_lower = " ".join(text_parts).lower()

    # Fast C-level substring pre-checks before running word-boundary regexes.
    has_eval = (
        ("ndcg" in full_text_lower or "mrr" in full_text_lower or "map" in full_text_lower or "test" in full_text_lower or "eval" in full_text_lower)
        and bool(_EVAL_PATTERN.search(full_text_lower))
    )
    nice_matches = sum(
        1
        for sk, pat in _NICE_PATTERNS
        if sk in skill_names or (sk in full_text_lower and pat.search(full_text_lower))
    )

    all_service = True
    has_product = False
    company_durations = []
    for j in history:
        comp_lower = (j.get("company") or "").strip().lower()
        dur = j.get("duration_months", 0) or 0
        is_service = comp_lower in SERVICES_COMPANIES or (
            any(sc in comp_lower for sc in SERVICES_COMPANIES)
            and bool(_SERVICES_PATTERN.search(comp_lower))
        )
        if not is_service:
            all_service = False
            has_product = True
        company_durations.append(dur)

    avg_duration = sum(company_durations) / len(company_durations) if company_durations else 0.0
    title_chaser_penalty = (
        penalties.title_chaser_multiplier
        if (len(company_durations) >= penalties.title_chaser_min_jobs and avg_duration < penalties.title_chaser_max_avg_months)
        else 1.0
    )

    has_cv_speech = bool(skill_names & CV_SPEECH_SKILLS)
    has_nlp_ir = bool(skill_names & NLP_IR_SKILLS) or has_embeddings or has_vector_db
    cv_speech_penalty = penalties.cv_speech_multiplier if (has_cv_speech and not has_nlp_ir) else 1.0

    has_langchain_rag = bool(skill_names & {"langchain", "rag"})
    has_pre_llm_ml = bool(skill_names & PRE_LLM_ML_SKILLS) or (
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
    days_since_active = (REF_DATE - last_active).days if last_active else None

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
