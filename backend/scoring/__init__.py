"""Unified candidate scoring, feature extraction, normalization, honeypot detection, and metrics."""

from .features import SERVICES_COMPANIES, extract_candidate_features, parse_date
from .honeypot import FOUNDATION_YEARS, is_honeypot
from .metrics import (
    CACHE_HITS_TOTAL,
    CACHE_MISSES_TOTAL,
    CACHE_SIZE_GAUGE,
    CANDIDATES_SCORED_TOTAL,
    HONEYPOT_FLAGS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    setup_observability,
)
from .normalization import MAX_BONUS, combine_and_normalize_score, normalize_weights
from .scoring import compute_dynamic_score, evaluate_candidate, generate_reasoning

__all__ = [
    "CACHE_HITS_TOTAL",
    "CACHE_MISSES_TOTAL",
    "CACHE_SIZE_GAUGE",
    "CANDIDATES_SCORED_TOTAL",
    "FOUNDATION_YEARS",
    "HONEYPOT_FLAGS_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "MAX_BONUS",
    "SERVICES_COMPANIES",
    "combine_and_normalize_score",
    "compute_dynamic_score",
    "evaluate_candidate",
    "extract_candidate_features",
    "generate_reasoning",
    "is_honeypot",
    "normalize_weights",
    "parse_date",
    "setup_observability",
]
