import csv
import heapq
import io
import json
import logging
import os
import sqlite3
import sys

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import DB_PATH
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


def preprocess_candidates() -> None:
    global CANDIDATES_CACHE
    if not os.path.exists(DB_PATH):
        logger.warning("Database not found at %s! Please check your configuration.", DB_PATH)
        return

    logger.info("Loading database cache into memory...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidates'")
    if not cursor.fetchone():
        logger.warning("Candidates table does not exist. Waiting for ingestion...")
        conn.close()
        return

    cursor.execute(
        "SELECT candidate_id, is_honeypot, honeypot_reason, base_score, base_reasoning, raw_json FROM candidates"
    )
    rows = cursor.fetchall()
    conn.close()

    temp_cache = []
    for cand_id, is_hp, hp_reason, b_score, b_reason, raw in rows:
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
        temp_cache.append(features)

    CANDIDATES_CACHE = temp_cache
    CACHE_SIZE_GAUGE.set(len(CANDIDATES_CACHE))
    logger.info("Cache loaded successfully: %d items.", len(CANDIDATES_CACHE))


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

    filtered = []
    search_lower = search.strip().lower()
    skill_lower = skill.strip().lower() if skill else None
    loc_lower = location_pref.strip().lower() if location_pref else None

    honeypots_encountered = 0
    scored_count = 0
    for cand in CANDIDATES_CACHE:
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

        if cand["is_honeypot"]:
            score = 0.0
            reasoning = f"Excluded: Honeypot ({cand['honeypot_reason']})"
        else:
            scored_count += 1
            score = compute_dynamic_score(cand, nw_exp, nw_skills, nw_loc, nw_beh)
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
