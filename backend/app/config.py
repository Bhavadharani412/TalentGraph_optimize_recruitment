import logging
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to candidates database (check challenge folder first, then local fallback)
CHALLENGE_DB_PATH = "d:/india-runs/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/candidates.db"
LOCAL_DB_PATH = os.path.join(BASE_DIR, "database", "candidates.db")

DB_PATH = CHALLENGE_DB_PATH if os.path.exists(CHALLENGE_DB_PATH) else LOCAL_DB_PATH
REF_DATE_STR = "2026-06-28"
DEFAULT_SCORING_CONFIG_PATH = os.path.join(BASE_DIR, "config", "scoring_config.yaml")


class HybridConfig(BaseModel):
    """Top-level hybrid semantic/rule blend and calibration settings."""

    semantic_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    rule_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    semantic_qualification_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    calibration_base: float = Field(default=0.40, ge=0.0, le=2.0)
    calibration_scale: float = Field(default=0.90, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _validate_weight_sum(self) -> "HybridConfig":
        if abs((self.semantic_weight + self.rule_weight) - 1.0) > 1e-6:
            raise ValueError(
                f"hybrid.semantic_weight ({self.semantic_weight}) + hybrid.rule_weight ({self.rule_weight}) must equal 1.0"
            )
        return self


class FactorWeightsConfig(BaseModel):
    """Rule-based 4-factor weights (normalized at runtime if needed)."""

    experience: float = Field(default=0.25, ge=0.0)
    skills: float = Field(default=0.45, ge=0.0)
    location: float = Field(default=0.15, ge=0.0)
    behavioral: float = Field(default=0.15, ge=0.0)

    @model_validator(mode="after")
    def _validate_positive_total(self) -> "FactorWeightsConfig":
        if (self.experience + self.skills + self.location + self.behavioral) <= 0.0:
            raise ValueError("At least one factor weight must be strictly positive")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.experience, self.skills, self.location, self.behavioral)


class BonusesConfig(BaseModel):
    """Additive bonus signals and cap."""

    max_bonus: float = Field(default=0.15, ge=0.0, le=1.0)
    open_to_work: float = Field(default=0.05, ge=0.0, le=1.0)
    github_activity_threshold: float = Field(default=40.0, ge=0.0)
    github_activity: float = Field(default=0.05, ge=0.0, le=1.0)
    saved_by_recruiters_threshold: int = Field(default=2, ge=0)
    saved_by_recruiters: float = Field(default=0.05, ge=0.0, le=1.0)


class YoeConfig(BaseModel):
    """Years-of-experience scoring boundaries and tier scores."""

    ideal_min: float = Field(default=6.0, ge=0.0)
    ideal_max: float = Field(default=8.5, ge=0.0)
    ideal_score: float = Field(default=1.0, ge=0.0, le=1.0)
    near_min: float = Field(default=5.0, ge=0.0)
    near_max: float = Field(default=9.5, ge=0.0)
    near_score: float = Field(default=0.8, ge=0.0, le=1.0)
    acceptable_min: float = Field(default=4.0, ge=0.0)
    acceptable_max: float = Field(default=11.0, ge=0.0)
    acceptable_score: float = Field(default=0.5, ge=0.0, le=1.0)
    fallback_score: float = Field(default=0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_boundaries(self) -> "YoeConfig":
        if not (
            self.acceptable_min
            <= self.near_min
            <= self.ideal_min
            <= self.ideal_max
            <= self.near_max
            <= self.acceptable_max
        ):
            raise ValueError(
                "YOE boundaries must satisfy acceptable_min <= near_min <= ideal_min <= ideal_max <= near_max <= acceptable_max"
            )
        return self


class LocationConfig(BaseModel):
    """City tiers and relocation multipliers."""

    preferred_cities: tuple[str, ...] = (
        "pune",
        "noida",
        "delhi",
        "ncr",
        "hyderabad",
        "mumbai",
        "gurgaon",
        "ghaziabad",
        "faridabad",
    )
    tier1_extra_cities: tuple[str, ...] = ("bangalore", "chennai", "kolkata")
    preferred_score: float = Field(default=1.0, ge=0.0, le=1.0)
    tier1_relocate_score: float = Field(default=0.9, ge=0.0, le=1.0)
    tier1_no_relocate_score: float = Field(default=0.7, ge=0.0, le=1.0)
    india_relocate_score: float = Field(default=0.7, ge=0.0, le=1.0)
    india_no_relocate_score: float = Field(default=0.4, ge=0.0, le=1.0)
    international_relocate_score: float = Field(default=0.2, ge=0.0, le=1.0)
    international_no_relocate_score: float = Field(default=0.05, ge=0.0, le=1.0)
    min_location_score: float = Field(default=0.1, ge=0.0, le=1.0)


class SkillsConfig(BaseModel):
    """Skill match weights and nice-to-have cap."""

    embeddings_score: float = Field(default=0.25, ge=0.0, le=1.0)
    semantic_core_fallback_score: float = Field(default=0.20, ge=0.0, le=1.0)
    vector_db_score: float = Field(default=0.25, ge=0.0, le=1.0)
    python_score: float = Field(default=0.15, ge=0.0, le=1.0)
    eval_score: float = Field(default=0.20, ge=0.0, le=1.0)
    nice_to_have_per_match: float = Field(default=0.05, ge=0.0, le=1.0)
    nice_to_have_max: float = Field(default=0.15, ge=0.0, le=1.0)


class MaxDaysTier(BaseModel):
    max_days: int = Field(..., ge=0)
    multiplier: float = Field(..., ge=0.0, le=1.0)


class MinRateTier(BaseModel):
    min_rate: float = Field(..., ge=0.0, le=1.0)
    multiplier: float = Field(..., ge=0.0, le=1.0)


class BehavioralConfig(BaseModel):
    """Notice period, activity recency, and recruiter response rate tiers."""

    notice_period_tiers: list[MaxDaysTier] = Field(
        default_factory=lambda: [
            MaxDaysTier(max_days=30, multiplier=1.0),
            MaxDaysTier(max_days=45, multiplier=0.9),
            MaxDaysTier(max_days=60, multiplier=0.8),
            MaxDaysTier(max_days=90, multiplier=0.6),
        ]
    )
    notice_period_fallback_multiplier: float = Field(default=0.4, ge=0.0, le=1.0)
    days_since_active_missing_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)
    days_since_active_tiers: list[MaxDaysTier] = Field(
        default_factory=lambda: [
            MaxDaysTier(max_days=30, multiplier=1.0),
            MaxDaysTier(max_days=90, multiplier=0.8),
            MaxDaysTier(max_days=180, multiplier=0.6),
        ]
    )
    days_since_active_fallback_multiplier: float = Field(default=0.2, ge=0.0, le=1.0)
    recruiter_response_tiers: list[MinRateTier] = Field(
        default_factory=lambda: [
            MinRateTier(min_rate=0.6, multiplier=1.0),
            MinRateTier(min_rate=0.3, multiplier=0.8),
        ]
    )
    recruiter_response_fallback_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)


class PenaltiesConfig(BaseModel):
    """Penalty multipliers applied to candidates matching negative heuristics."""

    title_chaser_min_jobs: int = Field(default=3, ge=1)
    title_chaser_max_avg_months: float = Field(default=18.0, ge=0.0)
    title_chaser_multiplier: float = Field(default=0.7, ge=0.0, le=1.0)
    cv_speech_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)
    langchain_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)
    research_multiplier: float = Field(default=0.5, ge=0.0, le=1.0)


class ScoringConfig(BaseModel):
    """Root validated configuration for TalentGraph candidate scoring."""

    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    factor_weights: FactorWeightsConfig = Field(default_factory=FactorWeightsConfig)
    bonuses: BonusesConfig = Field(default_factory=BonusesConfig)
    yoe: YoeConfig = Field(default_factory=YoeConfig)
    location: LocationConfig = Field(default_factory=LocationConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    behavioral: BehavioralConfig = Field(default_factory=BehavioralConfig)
    penalties: PenaltiesConfig = Field(default_factory=PenaltiesConfig)


def load_scoring_config(config_path: str | Path | None = None) -> ScoringConfig:
    """Load and validate scoring configuration from YAML, falling back to defaults if default path is absent."""
    resolved_path = Path(config_path or os.getenv("SCORING_CONFIG_PATH") or DEFAULT_SCORING_CONFIG_PATH)

    if not resolved_path.exists():
        if config_path is not None:
            raise FileNotFoundError(f"Scoring config file not found: {resolved_path}")
        logger.warning("Scoring config file not found at %s; using built-in defaults.", resolved_path)
        return ScoringConfig()

    with resolved_path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    if raw_data is None:
        return ScoringConfig()
    if not isinstance(raw_data, dict):
        raise ValueError(f"Scoring config root must be a YAML mapping, got {type(raw_data).__name__}")

    return ScoringConfig.model_validate(raw_data)


_scoring_config: ScoringConfig | None = None


def get_scoring_config() -> ScoringConfig:
    """Return the cached ScoringConfig, loading it on first access."""
    global _scoring_config
    if _scoring_config is None:
        _scoring_config = load_scoring_config()
    return _scoring_config


def reload_scoring_config(config_path: str | Path | None = None) -> ScoringConfig:
    """Reload and cache ScoringConfig from disk (or a custom path)."""
    global _scoring_config
    _scoring_config = load_scoring_config(config_path)
    return _scoring_config
