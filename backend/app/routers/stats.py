"""Pool statistics and dataset provenance router."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.state import app_state
from backend.core.settings import get_settings
from backend.scoring.metrics import CACHE_HITS_TOTAL, CACHE_MISSES_TOTAL

router = APIRouter(prefix="/api", tags=["stats"])


@router.get("/stats")
def get_stats():
    """Return candidate pool statistics and dataset provenance metadata."""
    cache = app_state.cache
    meta = cache.dataset_meta or {}
    configured_mode = get_settings().dataset_mode.value

    if not cache.is_loaded:
        CACHE_MISSES_TOTAL.labels(endpoint="/api/stats").inc()
        return {
            "loaded": False,
            "total": 0,
            "candidate_count": 0,
            "honeypots": 0,
            "valid": 0,
            "dataset_mode": meta.get("dataset_mode", configured_mode),
            "is_sample": meta.get("is_sample", configured_mode == "SAMPLE"),
            "ingested_at": meta.get("ingested_at"),
            "source_path": meta.get("source_path"),
        }

    CACHE_HITS_TOTAL.labels(endpoint="/api/stats").inc()
    candidates = cache.candidates
    total_cand = len(candidates)
    honeypots = sum(1 for c in candidates if c["is_honeypot"] == 1)
    valid_cands = total_cand - honeypots

    yoe_avg = (
        sum(c["years_of_experience"] for c in candidates if not c["is_honeypot"])
        / max(1, valid_cands)
    )
    notice_avg = (
        sum(c["notice_period_days"] for c in candidates if not c["is_honeypot"])
        / max(1, valid_cands)
    )

    locations: dict[str, int] = {}
    for c in candidates:
        if not c["is_honeypot"]:
            loc = c["location"]
            locations[loc] = locations.get(loc, 0) + 1
    top_locations = sorted(locations.items(), key=lambda x: x[1], reverse=True)[:5]

    dataset_mode = meta.get("dataset_mode", configured_mode)
    is_sample = bool(meta.get("is_sample", dataset_mode == "SAMPLE"))

    return {
        "loaded": True,
        "total": total_cand,
        "candidate_count": total_cand,
        "honeypots": honeypots,
        "valid": valid_cands,
        "avg_yoe": round(yoe_avg, 2),
        "avg_notice": round(notice_avg, 1),
        "top_locations": [{"city": k, "count": v} for k, v in top_locations],
        "dataset_mode": dataset_mode,
        "is_sample": is_sample,
        "ingested_at": meta.get("ingested_at"),
        "source_path": meta.get("source_path"),
    }
