"""Shared runtime application state (database path and in-memory candidate cache)."""

from __future__ import annotations

from pathlib import Path

from backend.core.settings import get_settings
from backend.data.cache import CandidateCache, candidate_cache
from backend.data.database import ensure_feedback_table


class AppState:
    """Mutable runtime state container to avoid module-level global monkeypatching."""

    def __init__(self, cache: CandidateCache) -> None:
        self.cache = cache
        self._db_path: Path | None = None

    @property
    def db_path(self) -> Path:
        if self._db_path is not None:
            return self._db_path
        return get_settings().resolved_database_path

    @db_path.setter
    def db_path(self, value: str | Path) -> None:
        self._db_path = Path(value)

    def reset_db_path(self) -> None:
        self._db_path = None

    def load_cache(self) -> int:
        ensure_feedback_table(self.db_path)
        return self.cache.load_from_db(self.db_path)


app_state = AppState(candidate_cache)
