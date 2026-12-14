"""Percentiles and bootstrap intervals, without numpy."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default method)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return float(ordered[low])
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def bootstrap_ci(
    items: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    n: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of `statistic` over resamples of `items`."""
    if not items:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    size = len(items)
    estimates = sorted(
        statistic([items[rng.randrange(size)] for _ in range(size)]) for _ in range(n)
    )
    tail = (1 - level) / 2 * 100
    return (percentile(estimates, tail), percentile(estimates, 100 - tail))
