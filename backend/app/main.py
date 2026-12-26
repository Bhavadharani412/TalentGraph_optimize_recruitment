import csv
import heapq
import io
import json
import logging
import os
import sqlite3
import sys

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import DB_PATH
from scoring.embeddings import (
    DEFAULT_JD_QUERY,
    EMBEDDING_DIM,
    FaissCandidateIndex,
    build_candidate_text,
    deserialize_embedding,
    embed_text,
    embed_texts,
)
from scoring.explainability import (
    DEFAULT_TOP_K_LIMIT,
    generate_structured_reasoning,
)
from scoring.features import extract_candidate_features
from scoring.metrics import (
    CACHE_HITS_TOTAL,
    CACHE_MISSES_TOTAL,
    CACHE_SIZE_GAUGE,
    CANDIDATES_SCORED_TOTAL,
    HONEYPOT_FLAGS_TOTAL,
    setup_observability,
)
from scoring.normalization import normalize_weights
from scoring.scoring import compute_dynamic_score

logger = logging.getLogger(__name__)

app = FastAPI(title="TalentGraph AI API", version="1.2.0")
setup_observability(app)

# Restrict CORS to explicit allowed origins instead of wildcard + credentials.
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

CANDIDATES_CACHE: list[dict] = []
FAISS_INDEX = FaissCandidateIndex(EMBEDDING_DIM)


def preprocess_candidates() -> None:
    global CANDIDATES_CACHE, FAISS_INDEX
    if not os.path.exists(DB_PATH):
        logger.warning("Database not found at %s! Please check your configuration.", DB_PATH)
        return

    logger.info("Loading database cache and 384-d FAISS vector index into memory...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidates'")
    if not cursor.fetchone():
        conn.close()
        logger.info("Candidates table does not exist; seeding from sample_candidates.json if available...")
        try:
            import scripts.ingest as ingest_mod

            repo_dir = os.path.dirname(BACKEND_DIR)
            sample_path = os.path.join(
                repo_dir,
                "[PUB] India_runs_data_and_ai_challenge",
                "India_runs_data_and_ai_challenge",
                "sample_candidates.json",
            )
            if os.path.exists(sample_path) and os.path.abspath(DB_PATH) == os.path.abspath(
                os.path.join(BACKEND_DIR, "database", "candidates.db")
            ):
                ingest_mod.main()
                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()
            else:
                logger.warning("Candidates table does not exist. Waiting for ingestion...")
                return
        except Exception as exc:
            logger.warning("Auto-seeding skipped: %s", exc)
            return

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidate_embeddings'")
    has_emb_table = bool(cursor.fetchone())

    if has_emb_table:
        cursor.execute(
            """
            SELECT c.candidate_id, c.is_honeypot, c.honeypot_reason, c.base_score, c.base_reasoning, c.raw_json, e.embedding
            FROM candidates c
            LEFT JOIN candidate_embeddings e ON c.candidate_id = e.candidate_id
            """
        )
    else:
        cursor.execute(
            "SELECT candidate_id, is_honeypot, honeypot_reason, base_score, base_reasoning, raw_json, NULL FROM candidates"
        )
    rows = cursor.fetchall()
    conn.close()

    temp_cache = []
    vectors: list[np.ndarray | None] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for cand_id, is_hp, hp_reason, b_score, b_reason, raw, emb_blob in rows:
        try:
            cand = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Skipping corrupt raw_json for candidate %s: %s", cand_id, exc)
            continue
        features = extract_candidate_features(
            cand,
            is_honeypot=is_hp,
            honeypot_reason=hp_reason,
            base_score=b_score,
            base_reasoning=b_reason,
        )
        vec = deserialize_embedding(emb_blob)
        idx = len(temp_cache)
        if vec is None:
            missing_indices.append(idx)
            missing_texts.append(build_candidate_text(cand))
        vectors.append(vec)
        temp_cache.append(features)

    if missing_texts:
        computed_vecs = embed_texts(missing_texts, enrich=False)
        for list_pos, cache_idx in enumerate(missing_indices):
            vectors[cache_idx] = computed_vecs[list_pos]

    if temp_cache:
        mat = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
        cids = [c["candidate_id"] for c in temp_cache]
        FAISS_INDEX.build(cids, mat)
        default_jd_vec = embed_text(DEFAULT_JD_QUERY)
        default_sims = FAISS_INDEX.score_all(default_jd_vec)
        for idx, item in enumerate(temp_cache):
            item["semantic_score"] = float(default_sims[idx])
    else:
        FAISS_INDEX.build([], np.zeros((0, EMBEDDING_DIM), dtype=np.float32))

    CANDIDATES_CACHE = temp_cache
    CACHE_SIZE_GAUGE.set(len(CANDIDATES_CACHE))
    logger.info("Cache and FAISS index loaded successfully: %d items.", len(CANDIDATES_CACHE))


def ensure_feedback_table() -> None:
    db_dir = os.path.dirname(DB_PATH)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        candidate_id TEXT PRIMARY KEY,
        rating TEXT,
        notes TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()


@app.on_event("startup")
def startup_event() -> None:
    ensure_feedback_table()
    preprocess_candidates()


@app.get("/")
def root_info():
    return {
        "service": "TalentGraph AI API",
        "version": "1.2.0",
        "status": "ok",
        "candidates_loaded": len(CANDIDATES_CACHE),
        "docs_url": "/docs",
        "endpoints": [
            "/api/stats",
            "/api/candidates",
            "/api/generate_reasoning/{candidate_id}",
            "/api/feedback",
            "/api/export",
            "/metrics",
        ],
    }


class FeedbackModel(BaseModel):
    candidate_id: str
    rating: str
    notes: str = ""


@app.post("/api/feedback")
def save_feedback(fb: FeedbackModel):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR REPLACE INTO feedback (candidate_id, rating, notes) VALUES (?, ?, ?)",
            (fb.candidate_id, fb.rating, fb.notes),
        )
        conn.commit()
    except sqlite3.Error as exc:
        logger.exception("Failed to save feedback for %s", fb.candidate_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        conn.close()
    return {"status": "success"}


@app.get("/api/feedback")
def get_all_feedback():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT candidate_id, rating, notes FROM feedback")
        rows = cursor.fetchall()
    finally:
        conn.close()
    return {r[0]: {"rating": r[1], "notes": r[2]} for r in rows}


@app.get("/api/stats")
def get_stats():
    if not CANDIDATES_CACHE:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/stats").inc()
        return {"loaded": False, "total": 0}

    CACHE_HITS_TOTAL.labels(endpoint="/api/stats").inc()
    total_cand = len(CANDIDATES_CACHE)
    honeypots = sum(1 for c in CANDIDATES_CACHE if c["is_honeypot"] == 1)
    valid_cands = total_cand - honeypots

    yoe_avg = (
        sum(c["years_of_experience"] for c in CANDIDATES_CACHE if not c["is_honeypot"])
        / max(1, valid_cands)
    )
    notice_avg = (
        sum(c["notice_period_days"] for c in CANDIDATES_CACHE if not c["is_honeypot"])
        / max(1, valid_cands)
    )

    locations: dict[str, int] = {}
    for c in CANDIDATES_CACHE:
        if not c["is_honeypot"]:
            loc = c["location"]
            locations[loc] = locations.get(loc, 0) + 1
    top_locations = sorted(locations.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "loaded": True,
        "total": total_cand,
        "honeypots": honeypots,
        "valid": valid_cands,
        "avg_yoe": round(yoe_avg, 2),
        "avg_notice": round(notice_avg, 1),
        "top_locations": [{"city": k, "count": v} for k, v in top_locations],
    }


@app.get("/api/candidates")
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
    if not CANDIDATES_CACHE:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/candidates").inc()
        preprocess_candidates()
        if not CANDIDATES_CACHE:
            return {"total": 0, "candidates": []}
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/candidates").inc()

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    query_sims: np.ndarray | None = None
    if jd_query and jd_query.strip():
        q_vec = embed_text(jd_query.strip())
        query_sims = FAISS_INDEX.score_all(q_vec)

    filtered = []
    search_lower = search.strip().lower()
    skill_lower = skill.strip().lower() if skill else None
    loc_lower = location_pref.strip().lower() if location_pref else None

    honeypots_encountered = 0
    scored_count = 0
    for idx, cand in enumerate(CANDIDATES_CACHE):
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

        filtered.append({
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
        })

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


@app.get("/api/candidates/{candidate_id}")
def get_candidate_details(candidate_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT raw_json FROM candidates WHERE candidate_id = ?", (candidate_id,))
        row = cursor.fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Candidate not found")

    return json.loads(row[0])


@app.api_route("/api/generate_reasoning/{candidate_id}", methods=["GET", "POST"])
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
    """On-demand LLM-as-a-Judge structured reasoning for top-K candidates with deterministic fallback."""
    if not CANDIDATES_CACHE:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/generate_reasoning").inc()
        preprocess_candidates()
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/generate_reasoning").inc()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT raw_json FROM candidates WHERE candidate_id = ?", (candidate_id,))
        row = cursor.fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Candidate not found")

    raw_cand = json.loads(row[0])
    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    query_sims: np.ndarray | None = None
    if jd_query and jd_query.strip() and FAISS_INDEX.size > 0:
        q_vec = embed_text(jd_query.strip())
        query_sims = FAISS_INDEX.score_all(q_vec)

    resolved_top_k = max(1, min(int(top_k), 50))
    scored_pool: list[tuple[str, float]] = []
    target_features: dict | None = None
    target_score: float | None = None

    for idx, cand in enumerate(CANDIDATES_CACHE):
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


@app.get("/api/export")
def export_csv(
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15,
):
    if not CANDIDATES_CACHE:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/export").inc()
        preprocess_candidates()
        if not CANDIDATES_CACHE:
            return {"error": "No data loaded"}
    else:
        CACHE_HITS_TOTAL.labels(endpoint="/api/export").inc()

    nw_exp, nw_skills, nw_loc, nw_beh = normalize_weights(w_exp, w_skills, w_loc, w_beh)

    results = []
    for cand in CANDIDATES_CACHE:
        if cand["is_honeypot"]:
            continue
        score = compute_dynamic_score(cand, nw_exp, nw_skills, nw_loc, nw_beh)
        if score is None:
            continue
        results.append({
            "candidate_id": cand["candidate_id"],
            "score": score,
            "reasoning": cand["base_reasoning"],
        })

    top_100 = heapq.nsmallest(
        100,
        results,
        key=lambda x: (-round(x["score"], 4), x["candidate_id"]),
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])

    for idx, item in enumerate(top_100, 1):
        writer.writerow([
            item["candidate_id"],
            idx,
            round(item["score"], 4),
            item["reasoning"],
        ])

    output.seek(0)

    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=custom_submission.csv"},
    )


if __name__ == "__main__":
    import uvicorn

    ensure_feedback_table()
    preprocess_candidates()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
