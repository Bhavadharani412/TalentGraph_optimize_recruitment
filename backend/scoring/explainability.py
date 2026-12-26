"""LLM-as-a-Judge structured candidate explainability powered by local Ollama (qwen2.5:7b).

Kept strictly outside the core ranking loop so 100k CPU ranking latency is unaffected.
Includes Pydantic schema validation, sliding-window rate limiting, top-K gating,
in-memory caching, and deterministic fallback to templated reasoning.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from .embeddings import DEFAULT_JD_QUERY
from .scoring import generate_reasoning

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30.0"))
DEFAULT_TOP_K_LIMIT = int(os.getenv("LLM_EXPLAIN_TOP_K", "20"))
DEFAULT_RATE_LIMIT_MAX_CALLS = int(os.getenv("LLM_RATE_LIMIT_MAX_CALLS", "10"))
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("LLM_RATE_LIMIT_WINDOW_SECONDS", "60.0"))


class StructuredReasoning(BaseModel):
    """Strict JSON schema for LLM-generated or fallback candidate explanations."""

    match_strengths: list[str] = Field(
        ...,
        min_length=1,
        description="Evidence-backed candidate strengths aligned with the job requirements.",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Required or preferred job qualifications not evidenced in the profile.",
    )
    trajectory_analysis: str = Field(
        ...,
        min_length=1,
        description="Grounded analysis of career progression, tenure stability, and role alignment.",
    )

    @field_validator("match_strengths", "missing_skills", mode="before")
    @classmethod
    def _clean_string_list(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("Expected a list of strings")
        cleaned = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
        return cleaned

    @field_validator("trajectory_analysis")
    @classmethod
    def _non_empty_trajectory(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("trajectory_analysis must be non-empty")
        return cleaned


class ReasoningResult(BaseModel):
    """API response envelope combining structured reasoning and deterministic fallback."""

    candidate_id: str
    source: Literal["llm", "fallback"]
    model: str | None = None
    reasoning: StructuredReasoning
    fallback_reasoning: str
    cached: bool = False
    rate_limited: bool = False
    fallback_reason: str | None = None


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter for on-demand LLM calls."""

    def __init__(
        self,
        max_calls: int = DEFAULT_RATE_LIMIT_MAX_CALLS,
        window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
    ) -> None:
        self.max_calls = max(1, int(max_calls))
        self.window_seconds = max(0.1, float(window_seconds))
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._lock:
            cutoff = current - self.window_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_calls:
                return False
            self._timestamps.append(current)
            return True

    def reset(self) -> None:
        with self._lock:
            self._timestamps.clear()


_DEFAULT_RATE_LIMITER = SlidingWindowRateLimiter()
_REASONING_CACHE: dict[tuple[str, str], ReasoningResult] = {}
_CACHE_LOCK = threading.Lock()


def clear_reasoning_cache() -> None:
    """Clear cached LLM explanations (useful in tests or after config changes)."""
    with _CACHE_LOCK:
        _REASONING_CACHE.clear()


def build_fallback_structured_reasoning(features: dict[str, Any]) -> StructuredReasoning:
    """Construct deterministic, grounded structured reasoning from extracted features."""
    strengths: list[str] = []
    missing: list[str] = []

    if features.get("has_embeddings"):
        strengths.append("Verified experience with dense embeddings and semantic search.")
    elif features.get("has_semantic_ml_equiv"):
        strengths.append("Transferable retrieval and recommendation systems experience.")
    else:
        missing.append("Dense embeddings / semantic search")

    if features.get("has_vector_db"):
        strengths.append("Hands-on vector database indexing experience.")
    else:
        missing.append("Vector databases (e.g. FAISS, Pinecone, Qdrant, Milvus)")

    if features.get("has_python"):
        strengths.append("Python engineering proficiency.")
    else:
        missing.append("Python proficiency")

    if features.get("has_eval"):
        strengths.append("Experience with ranking evaluation frameworks (NDCG/MRR/MAP/A/B testing).")
    else:
        missing.append("Ranking evaluation frameworks (NDCG, MRR, A/B testing)")

    if features.get("has_product"):
        strengths.append("Product company engineering background.")

    if not strengths:
        title = features.get("current_title") or "Technical"
        yoe = float(features.get("years_of_experience", 0.0) or 0.0)
        strengths.append(f"{yoe:.1f} years of experience as {title}.")

    yoe = float(features.get("years_of_experience", 0.0) or 0.0)
    current_title = features.get("current_title") or "Engineer"
    current_comp = features.get("current_company") or "current employer"
    notice = features.get("notice_period_days", 90)

    notes: list[str] = [
        f"Currently {current_title} at {current_comp} with {yoe:.1f} years of total experience and a {notice}-day notice period."
    ]
    if features.get("title_chaser_penalty", 1.0) < 1.0:
        notes.append("Short average tenure across recent roles triggered the tenure-stability penalty.")
    if features.get("research_penalty", 1.0) < 1.0:
        notes.append("Current title indicates a primarily research-focused rather than production-engineering track.")
    if features.get("cv_speech_penalty", 1.0) < 1.0:
        notes.append("Skill profile leans toward computer vision or speech without core NLP/retrieval signals.")
    if features.get("langchain_penalty", 1.0) < 1.0:
        notes.append("Profile emphasizes LangChain/RAG tooling without documented foundational ML frameworks.")

    return StructuredReasoning(
        match_strengths=strengths,
        missing_skills=missing,
        trajectory_analysis=" ".join(notes),
    )


def build_judge_prompts(
    cand: dict[str, Any],
    features: dict[str, Any],
    jd_query: str = DEFAULT_JD_QUERY,
    score: float | None = None,
) -> tuple[str, str]:
    """Build grounded system and user prompts for the LLM-as-a-Judge call."""
    system_prompt = (
        "You are a technical recruiting evaluator acting as an LLM-as-a-Judge. "
        "Your job is to produce a concise, evidence-backed structured assessment of a candidate "
        "against the provided job requirements.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Only cite skills, companies, roles, dates, and metrics explicitly present in the candidate data.\n"
        "2. Never invent qualifications, employers, degrees, or experience.\n"
        "3. Return ONLY valid JSON matching this exact schema:\n"
        '{"match_strengths": ["string", ...], "missing_skills": ["string", ...], "trajectory_analysis": "string"}\n'
        "4. Keep match_strengths to 2-4 concise bullet strings, missing_skills to 0-4 concise strings, "
        "and trajectory_analysis to 2-3 sentences."
    )

    profile = cand.get("profile", {})
    skills = [
        {
            "name": s.get("name"),
            "proficiency": s.get("proficiency"),
            "duration_months": s.get("duration_months"),
        }
        for s in cand.get("skills", [])
        if s.get("name")
    ]
    history = [
        {
            "company": j.get("company"),
            "title": j.get("title"),
            "duration_months": j.get("duration_months"),
            "start_date": j.get("start_date"),
            "end_date": j.get("end_date"),
            "description": (j.get("description") or "")[:300],
        }
        for j in cand.get("career_history", [])
    ]

    payload = {
        "job_requirements": jd_query,
        "candidate_profile": {
            "current_title": profile.get("current_title"),
            "current_company": profile.get("current_company"),
            "years_of_experience": profile.get("years_of_experience"),
            "location": profile.get("location"),
            "country": profile.get("country"),
            "headline": profile.get("headline"),
            "summary": (profile.get("summary") or "")[:500],
        },
        "skills": skills,
        "career_history": history,
        "scoring_signals": {
            "hybrid_score": round(score, 4) if score is not None else None,
            "semantic_score": (
                round(float(features["semantic_score"]), 4)
                if features.get("semantic_score") is not None
                else None
            ),
            "has_embeddings": bool(features.get("has_embeddings")),
            "has_vector_db": bool(features.get("has_vector_db")),
            "has_python": bool(features.get("has_python")),
            "has_eval": bool(features.get("has_eval")),
            "has_product": bool(features.get("has_product")),
            "notice_period_days": features.get("notice_period_days"),
            "willing_to_relocate": bool(features.get("willing_to_relocate")),
            "penalties": {
                "title_chaser": features.get("title_chaser_penalty", 1.0),
                "cv_speech": features.get("cv_speech_penalty", 1.0),
                "langchain": features.get("langchain_penalty", 1.0),
                "research": features.get("research_penalty", 1.0),
            },
        },
    }

    user_prompt = (
        "Evaluate the following candidate strictly from the JSON data below and respond with JSON only:\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    return system_prompt, user_prompt


def call_ollama_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
) -> str:
    """Call local Ollama /api/chat endpoint with JSON format enforcement."""
    url = f"{base_url.rstrip('/')}/api/chat"
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_resp = resp.read().decode("utf-8")
    parsed = json.loads(raw_resp)
    content = parsed.get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama response missing message.content")
    return content


def generate_structured_reasoning(
    cand: dict[str, Any],
    features: dict[str, Any],
    *,
    jd_query: str | None = None,
    score: float | None = None,
    rank: int | None = None,
    top_k: int = DEFAULT_TOP_K_LIMIT,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    llm_caller: Callable[[str, str], str] | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> ReasoningResult:
    """Generate validated LLM structured reasoning for top-K candidates with deterministic fallback."""
    candidate_id = str(cand.get("candidate_id") or features.get("candidate_id") or "unknown")
    resolved_query = (jd_query or "").strip() or DEFAULT_JD_QUERY
    resolved_model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    resolved_base_url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    limiter = rate_limiter or _DEFAULT_RATE_LIMITER

    fallback_text = generate_reasoning(features)
    cache_key = (candidate_id, resolved_query)

    if use_cache and not force_refresh:
        with _CACHE_LOCK:
            cached_res = _REASONING_CACHE.get(cache_key)
        if cached_res is not None:
            return cached_res.model_copy(update={"cached": True})

    if features.get("is_honeypot"):
        return ReasoningResult(
            candidate_id=candidate_id,
            source="fallback",
            model=None,
            reasoning=build_fallback_structured_reasoning(features),
            fallback_reasoning=f"Excluded: Honeypot ({features.get('honeypot_reason')})",
            fallback_reason="Honeypot candidates are excluded from LLM reasoning.",
        )

    if rank is not None and rank > top_k:
        return ReasoningResult(
            candidate_id=candidate_id,
            source="fallback",
            model=None,
            reasoning=build_fallback_structured_reasoning(features),
            fallback_reasoning=fallback_text,
            fallback_reason=f"Candidate rank {rank} is outside the top-{top_k} LLM eligibility limit.",
        )

    if not limiter.allow():
        return ReasoningResult(
            candidate_id=candidate_id,
            source="fallback",
            model=None,
            reasoning=build_fallback_structured_reasoning(features),
            fallback_reasoning=fallback_text,
            rate_limited=True,
            fallback_reason="LLM reasoning rate limit exceeded; returned deterministic fallback.",
        )

    system_prompt, user_prompt = build_judge_prompts(
        cand, features, jd_query=resolved_query, score=score
    )

    try:
        if llm_caller is not None:
            raw_json = llm_caller(system_prompt, user_prompt)
        else:
            raw_json = call_ollama_chat(
                system_prompt,
                user_prompt,
                model=resolved_model,
                base_url=resolved_base_url,
                timeout=timeout,
            )
        structured = StructuredReasoning.model_validate_json(raw_json)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("Ollama unavailable for %s (%s): %s", candidate_id, resolved_model, exc)
        return ReasoningResult(
            candidate_id=candidate_id,
            source="fallback",
            model=resolved_model,
            reasoning=build_fallback_structured_reasoning(features),
            fallback_reasoning=fallback_text,
            fallback_reason=f"LLM unavailable: {exc}",
        )
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        logger.warning("Invalid LLM JSON/schema for %s (%s): %s", candidate_id, resolved_model, exc)
        return ReasoningResult(
            candidate_id=candidate_id,
            source="fallback",
            model=resolved_model,
            reasoning=build_fallback_structured_reasoning(features),
            fallback_reasoning=fallback_text,
            fallback_reason=f"Invalid LLM response: {exc}",
        )

    result = ReasoningResult(
        candidate_id=candidate_id,
        source="llm",
        model=resolved_model,
        reasoning=structured,
        fallback_reasoning=fallback_text,
        cached=False,
        rate_limited=False,
        fallback_reason=None,
    )
    if use_cache:
        with _CACHE_LOCK:
            _REASONING_CACHE[cache_key] = result
    return result
