"""Mathematically consistent weight and score normalization without top-end clipping ties."""

from app.config import get_scoring_config

_cfg = get_scoring_config()
DEFAULT_WEIGHTS = _cfg.factor_weights.as_tuple()
MAX_BONUS = _cfg.bonuses.max_bonus


def normalize_weights(
    w_exp: float,
    w_skills: float,
    w_loc: float,
    w_beh: float,
    default_weights: tuple[float, float, float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Normalize non-negative factor weights so they sum to 1.0."""
    weights = [max(0.0, float(w)) for w in (w_exp, w_skills, w_loc, w_beh)]
    total = sum(weights)
    if total <= 0.0:
        if default_weights is not None:
            return default_weights
        return get_scoring_config().factor_weights.as_tuple()
    return tuple(w / total for w in weights)  # type: ignore[return-value]


def combine_and_normalize_score(
    weighted_sum: float,
    bonus: float,
    penalty_product: float,
    max_bonus: float | None = None,
) -> float:
    """Combine weighted factors, bounded bonus, and penalties into [0.0, 1.0].

    Dividing `(weighted_sum + bonus)` by `(1.0 + max_bonus)` keeps the pre-penalty
    score strictly within `[0.0, 1.0]` without hard-clipping values above `1.0`,
    preserving rank order and avoiding artificial ties among top candidates.
    """
    resolved_max_bonus = get_scoring_config().bonuses.max_bonus if max_bonus is None else max_bonus
    bounded_weighted = max(0.0, min(1.0, weighted_sum))
    bounded_bonus = max(0.0, min(resolved_max_bonus, bonus))
    normalized_base = (bounded_weighted + bounded_bonus) / (1.0 + resolved_max_bonus)
    bounded_penalty = max(0.0, min(1.0, penalty_product))
    return normalized_base * bounded_penalty
