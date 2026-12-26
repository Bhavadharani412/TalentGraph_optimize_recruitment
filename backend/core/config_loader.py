"""Pydantic-validated YAML configuration loaders for scoring, JD, and honeypot configs."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .settings import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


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

    ref_date: str = Field(default="2026-06-28")
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    factor_weights: FactorWeightsConfig = Field(default_factory=FactorWeightsConfig)
    bonuses: BonusesConfig = Field(default_factory=BonusesConfig)
    yoe: YoeConfig = Field(default_factory=YoeConfig)
    location: LocationConfig = Field(default_factory=LocationConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    behavioral: BehavioralConfig = Field(default_factory=BehavioralConfig)
    penalties: PenaltiesConfig = Field(default_factory=PenaltiesConfig)

    @field_validator("ref_date")
    @classmethod
    def _validate_ref_date(cls, value: str) -> str:
        datetime.strptime(value, "%Y-%m-%d")
        return value

    @property
    def ref_datetime(self) -> datetime:
        return datetime.strptime(self.ref_date, "%Y-%m-%d")


class DomainExpansionRule(BaseModel):
    pattern: str
    description: str


class SkillsTaxonomyConfig(BaseModel):
    embeddings: tuple[str, ...] = (
        "sentence transformers",
        "embeddings",
        "semantic search",
        "vector search",
        "vector representations",
    )
    vector_db: tuple[str, ...] = (
        "pinecone",
        "faiss",
        "weaviate",
        "milvus",
        "qdrant",
        "pgvector",
        "elasticsearch",
        "opensearch",
    )
    eval_keywords: tuple[str, ...] = (
        "ndcg",
        "mrr",
        "map",
        "a/b test",
        "ab test",
        "offline evaluation",
        "evaluation framework",
    )
    nice_to_haves: tuple[str, ...] = (
        "lora",
        "qlora",
        "peft",
        "xgboost",
        "learning-to-rank",
        "distributed systems",
        "inference optimization",
    )
    semantic_ml_equiv: tuple[str, ...] = (
        "recommendation systems",
        "haystack",
        "rag",
        "information retrieval",
        "fine-tuning llms",
        "hugging face transformers",
    )
    cv_speech: tuple[str, ...] = (
        "computer vision",
        "image classification",
        "yolo",
        "speech recognition",
        "tts",
        "diffusion models",
    )
    nlp_ir: tuple[str, ...] = ("nlp", "information retrieval", "semantic search", "rag")
    pre_llm_ml: tuple[str, ...] = (
        "machine learning",
        "deep learning",
        "nlp",
        "sentence transformers",
        "tensorflow",
        "pytorch",
        "scikit-learn",
    )


class JDConfig(BaseModel):
    """Job description, embedding model, skill taxonomy, and domain expansions."""

    role_title: str = "Senior AI Engineer"
    organization: str = "Redrob AI"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, ge=1)
    default_jd_query: str = (
        "Senior AI Engineer building production dense embeddings retrieval, vector databases, "
        "hybrid search, recommendation systems, information retrieval, ranking evaluation frameworks "
        "with NDCG, MRR, MAP and A/B testing, deep learning frameworks PyTorch and TensorFlow, "
        "and LLM fine-tuning in Python."
    )
    engineering_title_keywords: tuple[str, ...] = (
        "engineer",
        "developer",
        "scientist",
        "researcher",
        "ml",
        "ai",
        "data",
        "architect",
    )
    services_companies: tuple[str, ...] = (
        "infosys",
        "wipro",
        "tcs",
        "tata consultancy services",
        "capgemini",
        "hcl",
        "mindtree",
        "accenture",
        "cognizant",
        "tech mahindra",
        "mphasis",
        "genpact",
        "genpact ai",
    )
    skills_taxonomy: SkillsTaxonomyConfig = Field(default_factory=SkillsTaxonomyConfig)
    domain_expansions: list[DomainExpansionRule] = Field(default_factory=list)


class HoneypotConfig(BaseModel):
    """Thresholds and startup foundation-year table for honeypot detection."""

    zero_duration_expert_limit: int = Field(default=3, ge=1)
    skill_duration_buffer_months: int = Field(default=24, ge=0)
    job_duration_mismatch_months: int = Field(default=12, ge=0)
    yoe_discrepancy_years: float = Field(default=3.0, ge=0.0)
    foundation_years: dict[str, int] = Field(
        default_factory=lambda: {
            "sarvam ai": 2023,
            "krutrim": 2023,
            "rephrase.ai": 2019,
            "cred": 2018,
            "glance": 2019,
            "observe.ai": 2017,
            "aganitha": 2017,
            "saarthi.ai": 2017,
            "niramai": 2016,
            "wysa": 2015,
            "swiggy": 2014,
            "razorpay": 2014,
            "unacademy": 2015,
            "pharmeasy": 2015,
            "upgrad": 2015,
            "phonepe": 2015,
            "meesho": 2015,
            "nykaa": 2012,
            "byju's": 2011,
            "ola": 2010,
            "paytm": 2010,
            "freshworks": 2010,
            "zomato": 2008,
            "dream11": 2008,
            "policybazaar": 2008,
            "inmobi": 2007,
        }
    )


def _load_yaml_model(
    model_cls: type[T],
    default_path: Path,
    config_path: str | Path | None = None,
) -> T:
    resolved_path = Path(config_path) if config_path is not None else default_path
    if not resolved_path.exists():
        if config_path is not None:
            raise FileNotFoundError(f"Config file not found: {resolved_path}")
        logger.warning("Config file not found at %s; using built-in defaults.", resolved_path)
        return model_cls()

    with resolved_path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    if raw_data is None:
        return model_cls()
    if not isinstance(raw_data, dict):
        raise ValueError(f"Config root must be a YAML mapping, got {type(raw_data).__name__}")

    return model_cls.model_validate(raw_data)


def load_scoring_config(config_path: str | Path | None = None) -> ScoringConfig:
    return _load_yaml_model(
        ScoringConfig,
        default_path=get_settings().resolved_scoring_config_path,
        config_path=config_path,
    )


def load_jd_config(config_path: str | Path | None = None) -> JDConfig:
    return _load_yaml_model(
        JDConfig,
        default_path=get_settings().resolved_jd_config_path,
        config_path=config_path,
    )


def load_honeypot_config(config_path: str | Path | None = None) -> HoneypotConfig:
    return _load_yaml_model(
        HoneypotConfig,
        default_path=get_settings().resolved_honeypot_config_path,
        config_path=config_path,
    )


_scoring_config: ScoringConfig | None = None
_jd_config: JDConfig | None = None
_honeypot_config: HoneypotConfig | None = None


def get_scoring_config() -> ScoringConfig:
    global _scoring_config
    if _scoring_config is None:
        _scoring_config = load_scoring_config()
    return _scoring_config


def reload_scoring_config(config_path: str | Path | None = None) -> ScoringConfig:
    global _scoring_config
    _scoring_config = load_scoring_config(config_path)
    return _scoring_config


def get_jd_config() -> JDConfig:
    global _jd_config
    if _jd_config is None:
        _jd_config = load_jd_config()
    return _jd_config


def reload_jd_config(config_path: str | Path | None = None) -> JDConfig:
    global _jd_config
    _jd_config = load_jd_config(config_path)
    return _jd_config


def get_honeypot_config() -> HoneypotConfig:
    global _honeypot_config
    if _honeypot_config is None:
        _honeypot_config = load_honeypot_config()
    return _honeypot_config


def reload_honeypot_config(config_path: str | Path | None = None) -> HoneypotConfig:
    global _honeypot_config
    _honeypot_config = load_honeypot_config(config_path)
    return _honeypot_config


def reload_all_configs() -> None:
    reload_scoring_config()
    reload_jd_config()
    reload_honeypot_config()
