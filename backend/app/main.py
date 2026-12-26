"""FastAPI application entrypoint for TalentGraph AI.

Startup loads an existing SQLite database into memory and NEVER triggers automatic
dataset ingestion. Run `python -m backend.scripts.ingest --mode SAMPLE|FULL` first.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routers import candidates, feedback, stats
from backend.app.state import app_state
from backend.core.logging import configure_logging
from backend.core.settings import get_settings
from backend.scoring.metrics import setup_observability


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    app_state.load_cache()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(title="TalentGraph AI API", version="2.0.0", lifespan=lifespan)
    setup_observability(application)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    application.include_router(stats.router)
    application.include_router(candidates.router)
    application.include_router(feedback.router)

    @application.get("/")
    def root_info():
        meta = app_state.cache.dataset_meta or {}
        return {
            "service": "TalentGraph AI API",
            "version": "2.0.0",
            "status": "ok",
            "candidates_loaded": len(app_state.cache.candidates),
            "dataset_mode": meta.get("dataset_mode"),
            "is_sample": meta.get("is_sample"),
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

    return application


app = create_app()
