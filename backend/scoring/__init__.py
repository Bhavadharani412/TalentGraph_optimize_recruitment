"""Unified candidate scoring, feature extraction, normalization, and honeypot detection."""

from .features import SERVICES_COMPANIES, extract_candidate_features, parse_date
from .honeypot import FOUNDATION_YEARS, is_honeypot
from .normalization import MAX_BONUS, combine_and_normalize_score, normalize_weights
from .scoring import compute_dynamic_score, evaluate_candidate, generate_reasoning

__all__ = [
    "FOUNDATION_YEARS",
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
]
