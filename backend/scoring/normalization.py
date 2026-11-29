"""Mathematically consistent weight and score normalization without top-end clipping ties."""

DEFAULT_WEIGHTS = (0.25, 0.45, 0.15, 0.15)
MAX_BONUS = 0.15  # 3 binary bonus signals * 0.05 each


def normalize_weights(
    w_exp: float, w_skills: float, w_loc: float, w_beh: float
) -> tuple[float, float, float, float]:
    """Normalize non-negative factor weights so they sum to 1.0."""
    weights = [max(0.0, float(w)) for w in (w_exp, w_skills, w_loc, w_beh)]
    total = sum(weights)
    if total <= 0.0:
        return DEFAULT_WEIGHTS
    return tuple(w / total for w in weights)  # type: ignore[return-value]


def combine_and_normalize_score(
    weighted_sum: float,
    bonus: float,
    penalty_product: float,
    max_bonus: float = MAX_BONUS,
) -> float:
    """Combine weighted factors, bounded bonus, and penalties into [0.0, 1.0].

    Dividing `(weighted_sum + bonus)` by `(1.0 + max_bonus)` keeps the pre-penalty
    score strictly within `[0.0, 1.0]` without hard-clipping values above `1.0`,
    preserving rank order and avoiding artificial ties among top candidates.
    """
    bounded_weighted = max(0.0, min(1.0, weighted_sum))
    bounded_bonus = max(0.0, min(max_bonus, bonus))
    normalized_base = (bounded_weighted + bounded_bonus) / (1.0 + max_bonus)
    bounded_penalty = max(0.0, min(1.0, penalty_product))
    return normalized_base * bounded_penalty
