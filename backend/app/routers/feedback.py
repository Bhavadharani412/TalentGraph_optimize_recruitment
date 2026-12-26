"""Recruiter feedback router."""

from __future__ import annotations

import logging
import sqlite3

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.state import app_state
from backend.data.repository import get_all_feedback, upsert_feedback

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["feedback"])


class FeedbackModel(BaseModel):
    candidate_id: str
    rating: str
    notes: str = ""


@router.post("/feedback")
def save_feedback(fb: FeedbackModel):
    try:
        upsert_feedback(app_state.db_path, fb.candidate_id, fb.rating, fb.notes)
    except sqlite3.Error as exc:
        logger.exception("Failed to save feedback for %s", fb.candidate_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "success"}


@router.get("/feedback")
def list_feedback():
    return get_all_feedback(app_state.db_path)
