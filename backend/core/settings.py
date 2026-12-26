"""Environment-driven application settings using Pydantic Settings and pathlib."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class DatasetMode(str, Enum):
    """Explicit dataset operating mode. FULL never silently falls back to SAMPLE."""

    FULL = "FULL"
    SAMPLE = "SAMPLE"


class AppSettings(BaseSettings):
    """Centralized runtime settings loaded from environment variables and optional .env."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dataset_mode: DatasetMode = Field(default=DatasetMode.SAMPLE)
    config_dir: Path = Field(default=Path("config"))
    raw_data_path: Path = Field(default=Path("data/raw/candidates.jsonl"))
    sample_data_path: Path = Field(default=Path("data/external/sample_candidates.json"))
    database_path: Path = Field(default=Path("data/processed/candidates.db"))

    scoring_config_path: Path | None = Field(default=None)
    jd_config_path: Path | None = Field(default=None)
    honeypot_config_path: Path | None = Field(default=None)
    logging_config_path: Path | None = Field(default=None)

    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")
    metrics_api_key: str | None = Field(default=None)

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5:7b")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_explain_top_k: int = Field(default=20, ge=1, le=100)
    llm_rate_limit_max_calls: int = Field(default=10, ge=1)
    llm_rate_limit_window_seconds: float = Field(default=60.0, gt=0.0)

    @field_validator("dataset_mode", mode="before")
    @classmethod
    def _normalize_dataset_mode(cls, value: str | DatasetMode) -> str | DatasetMode:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    def _resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_config_dir(self) -> Path:
        return self._resolve(self.config_dir)

    @property
    def resolved_raw_data_path(self) -> Path:
        return self._resolve(self.raw_data_path)

    @property
    def resolved_sample_data_path(self) -> Path:
        return self._resolve(self.sample_data_path)

    @property
    def resolved_database_path(self) -> Path:
        return self._resolve(self.database_path)

    @property
    def resolved_scoring_config_path(self) -> Path:
        if self.scoring_config_path is not None:
            return self._resolve(self.scoring_config_path)
        return self.resolved_config_dir / "scoring.yaml"

    @property
    def resolved_jd_config_path(self) -> Path:
        if self.jd_config_path is not None:
            return self._resolve(self.jd_config_path)
        return self.resolved_config_dir / "jd.yaml"

    @property
    def resolved_honeypot_config_path(self) -> Path:
        if self.honeypot_config_path is not None:
            return self._resolve(self.honeypot_config_path)
        return self.resolved_config_dir / "honeypot.yaml"

    @property
    def resolved_logging_config_path(self) -> Path:
        if self.logging_config_path is not None:
            return self._resolve(self.logging_config_path)
        return self.resolved_config_dir / "logging.yaml"

    @property
    def allowed_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


_settings: AppSettings | None = None


def get_settings() -> AppSettings:
    """Return cached AppSettings instance."""
    global _settings
    if _settings is None:
        _settings = AppSettings()
    return _settings


def reload_settings() -> AppSettings:
    """Reload AppSettings from current environment variables."""
    global _settings
    _settings = AppSettings()
    return _settings
