"""Unified candidate scoring, dense embeddings, FAISS search, normalization, honeypot detection, and metrics."""

from .embeddings import (
    DEFAULT_JD_QUERY,
    EMBEDDING_DIM,
    MODEL_NAME,
    FaissCandidateIndex,
    build_candidate_text,
    cosine_similarity,
    deserialize_embedding,
    embed_text,
    embed_texts,
    enrich_technical_text,
    get_embedding_model,
    semantic_similarity_texts,
    serialize_embedding,
)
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
from .scoring import (
    RULE_WEIGHT,
    SEMANTIC_WEIGHT,
    compute_dynamic_score,
    evaluate_candidate,
    generate_reasoning,
)

__all__ = [
    "CACHE_HITS_TOTAL",
    "CACHE_MISSES_TOTAL",
    "CACHE_SIZE_GAUGE",
    "CANDIDATES_SCORED_TOTAL",
    "DEFAULT_JD_QUERY",
    "EMBEDDING_DIM",
    "FOUNDATION_YEARS",
    "FaissCandidateIndex",
    "HONEYPOT_FLAGS_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "MAX_BONUS",
    "MODEL_NAME",
    "RULE_WEIGHT",
    "SEMANTIC_WEIGHT",
    "SERVICES_COMPANIES",
    "build_candidate_text",
    "combine_and_normalize_score",
    "compute_dynamic_score",
    "cosine_similarity",
    "deserialize_embedding",
    "embed_text",
    "embed_texts",
    "enrich_technical_text",
    "evaluate_candidate",
    "extract_candidate_features",
    "generate_reasoning",
    "get_embedding_model",
    "is_honeypot",
    "normalize_weights",
    "parse_date",
    "semantic_similarity_texts",
    "serialize_embedding",
    "setup_observability",
]
