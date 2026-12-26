"""Candidate search, dynamic ranking, dossier retrieval, LLM reasoning, and CSV export router."""

from __future__ import annotations

import csv
import heapq
import io

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.app.state import app_state
from backend.data.repository import get_candidate_raw_json
from backend.scoring.embeddings import embed_text
from backend.scoring.explainability import DEFAULT_TOP_K_LIMIT, generate_structured_reasoning
from backend.scoring.features import extract_candidate_features
from backend.scoring.metrics import (
    CACHE_HITS_TOTAL,
    CACHE_MISSES_TOTAL,
    CANDIDATES_SCORED_TOTAL,
    HONEYPOT_FLAGS_TOTAL,
)
from backend.scoring.normalization import normalize_weights
from backend.scoring.scoring import compute_dynamic_score

router = APIRouter(prefix="/api", tags=["candidates"])


@router.get("/candidates")
def list_candidates(
    page: int = 1,
    limit: int = 50,
    search: str = "",
    min_yoe: float = 0.0,
    max_yoe: float = 50.0,
    max_notice: int = 180,
    include_honeypots: bool = False,
    skill: str | None = None,
    location_pref: str | None = None,
    jd_query: str | None = None,
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
):
    cache = app_state.cache
    if not cache.is_loaded:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/candidates").inc()
        app_state.load_cache()
        if not cache.is_loaded:
            return {"total": 0, "page": page, "limit": limit, "candidates": []}
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/candidates").inc()

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    query_sims: np.ndarray | None = None
    if jd_query and jd_query.strip():
        q_vec = embed_text(jd_query.strip())
        query_sims = cache.faiss_index.score_all(q_vec)

    filtered = []
    search_lower = search.strip().lower()
    skill_lower = skill.strip().lower() if skill else None
    loc_lower = location_pref.strip().lower() if location_pref else None

    honeypots_encountered = 0
    scored_count = 0
    for idx, cand in enumerate(cache.candidates):
        if cand["is_honeypot"]:
            honeypots_encountered += 1
            if not include_honeypots:
                continue
        if not (min_yoe <= cand["years_of_experience"] <= max_yoe):
            continue
        if cand["notice_period_days"] > max_notice:
            continue
        if loc_lower and loc_lower not in cand["loc_lower"]:
            continue
        if skill_lower and skill_lower not in cand["skills_list"]:
            continue
        if search_lower and search_lower not in cand["search_text"]:
            continue

        sem_score = float(query_sims[idx]) if query_sims is not None else cand.get("semantic_score")

        if cand["is_honeypot"]:
            score = 0.0
            reasoning = f"Excluded: Honeypot ({cand['honeypot_reason']})"
        else:
            scored_count += 1
            score = compute_dynamic_score(
                cand, nw_exp, nw_skills, nw_loc, nw_beh, semantic_score=sem_score
            )
            if score is None:
                continue
            reasoning = cand["base_reasoning"]

        filtered.append(
            {
                "candidate_id": cand["candidate_id"],
                "name": cand["name"],
                "headline": cand["headline"],
                "years_of_experience": cand["years_of_experience"],
                "location": cand["location"],
                "current_company": cand["current_company"],
                "current_title": cand["current_title"],
                "notice_period_days": cand["notice_period_days"],
                "score": score,
                "semantic_score": round(sem_score, 4) if sem_score is not None else None,
                "reasoning": reasoning,
                "is_honeypot": cand["is_honeypot"],
                "honeypot_reason": cand["honeypot_reason"],
            }
        )

    if honeypots_encountered:
        HONEYPOT_FLAGS_TOTAL.labels(source="api_filter").inc(honeypots_encountered)
    if scored_count:
        CANDIDATES_SCORED_TOTAL.inc(scored_count)

    total = len(filtered)
    start_idx = max(0, (page - 1) * limit)
    end_idx = start_idx + limit

    if end_idx > 0 and end_idx * 4 < total:
        top_slice = heapq.nsmallest(
            end_idx,
            filtered,
            key=lambda x: (-round(x["score"], 4), x["candidate_id"]),
        )
        paginated = top_slice[start_idx:end_idx]
    else:
        filtered.sort(key=lambda x: (-round(x["score"], 4), x["candidate_id"]))
        paginated = filtered[start_idx:end_idx]

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "candidates": paginated,
    }


@router.get("/candidates/{candidate_id}")
def get_candidate_details(candidate_id: str):
    raw_cand = get_candidate_raw_json(app_state.db_path, candidate_id)
    if raw_cand is None:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return raw_cand


@router.api_route("/generate_reasoning/{candidate_id}", methods=["GET", "POST"])
def generate_candidate_reasoning_endpoint(
    candidate_id: str,
    jd_query: str | None = None,
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
    top_k: int = DEFAULT_TOP_K_LIMIT,
    force_refresh: bool = False,
):
    """On-demand LLM-as-a-Judge structured reasoning for top-K candidates with fallback."""
    cache = app_state.cache
    if not cache.is_loaded:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/generate_reasoning").inc()
        app_state.load_cache()
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/generate_reasoning").inc()

    raw_cand = get_candidate_raw_json(app_state.db_path, candidate_id)
    if raw_cand is None:
        raise HTTPException(status_code=404, detail="Candidate not found")

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    query_sims: np.ndarray | None = None
    if jd_query and jd_query.strip() and cache.faiss_index.size > 0:
        q_vec = embed_text(jd_query.strip())
        query_sims = cache.faiss_index.score_all(q_vec)

    resolved_top_k = max(1, min(int(top_k), 50))
    scored_pool: list[tuple[str, float]] = []
    target_features: dict | None = None
    target_score: float | None = None

    for idx, cand in enumerate(cache.candidates):
        sem_score = float(query_sims[idx]) if query_sims is not None else cand.get("semantic_score")
        if cand["candidate_id"] == candidate_id:
            target_features = dict(cand)
            target_features["semantic_score"] = sem_score
        if cand["is_honeypot"]:
            continue
        sc = compute_dynamic_score(
            cand, nw_exp, nw_skills, nw_loc, nw_beh, semantic_score=sem_score
        )
        if sc is None:
            continue
        scored_pool.append((cand["candidate_id"], sc))
        if cand["candidate_id"] == candidate_id:
            target_score = sc

    if target_features is None:
        target_features = extract_candidate_features(raw_cand)

    top_ranked = heapq.nsmallest(
        resolved_top_k,
        scored_pool,
        key=lambda x: (-round(x[1], 4), x[0]),
    )
    rank_map = {cid: pos for pos, (cid, _) in enumerate(top_ranked, 1)}
    candidate_rank = rank_map.get(candidate_id, resolved_top_k + 1)

    result = generate_structured_reasoning(
        raw_cand,
        target_features,
        jd_query=jd_query,
        score=target_score,
        rank=candidate_rank,
        top_k=resolved_top_k,
        force_refresh=force_refresh,
    )
    return result.model_dump()


@router.get("/export")
def export_csv(
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
):
    cache = app_state.cache
    if not cache.is_loaded:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/export").inc()
        app_state.load_cache()
        if not cache.is_loaded:
            return {"error": "No data loaded"}
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/export").inc()

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    results = []
    for cand in cache.candidates:
        if cand["is_honeypot"]:
            continue
        score = compute_dynamic_score(cand, nw_exp, nw_skills, nw_loc, nw_beh)
        if score is None:
            continue
        results.append(
            {
                "candidate_id": cand["candidate_id"],
                "score": score,
                "reasoning": cand["base_reasoning"],
            }
        )

    top_100 = heapq.nsmallest(
        100,
        results,
        key=lambda x: (-round(x["score"], 4), x["candidate_id"]),
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])

    for idx, item in enumerate(top_100, 1):
        writer.writerow(
            [
                item["candidate_id"],
                idx,
                round(item["score"], 4),
                item["reasoning"],
            ]
        )

    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=custom_submission.csv"},
    )
