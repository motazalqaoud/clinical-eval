"""Statistics that say how far to trust an evaluation score.

Everything here works on per-item scores in [0, 1] (1 = correct). Binary scores are
the common case, but partial credit works too.

- ``bootstrap_ci``: percentile bootstrap interval for the mean score.
- ``seed_summary``: spread of the overall score across repeated runs (seeds).
- ``paired_bootstrap``: interval for the difference between two systems scored on
  the same items, resampling items so the pairing is kept.
- ``mcnemar_exact``: exact test for two systems with binary scores on the same items.
- ``mdd_unpaired`` / ``mdd_paired``: the smallest true difference the suite can detect
  with the given significance level and power. On a small suite this number is large,
  and saying so is part of the result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_Z = NormalDist()


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float = 0.95

    def __str__(self) -> str:
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _as_array(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("expected a non-empty 1-D sequence of per-item scores")
    return arr


def bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    *,
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for the mean of per-item scores."""
    arr = _as_array(scores)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return Interval(float(arr.mean()), float(low), float(high), level)


@dataclass(frozen=True)
class SeedSummary:
    mean: float
    std: float
    min: float
    max: float
    n_seeds: int


def seed_summary(per_seed_scores: Sequence[float] | np.ndarray) -> SeedSummary:
    """Spread of overall scores across repeated runs with different seeds."""
    arr = _as_array(per_seed_scores)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return SeedSummary(float(arr.mean()), std, float(arr.min()), float(arr.max()), int(arr.size))


@dataclass(frozen=True)
class PairedResult:
    diff: Interval  # mean(a) - mean(b)
    p_value: float  # two-sided bootstrap p-value for "no difference"
    n_items: int


def paired_bootstrap(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 0,
) -> PairedResult:
    """Interval and p-value for mean(a) - mean(b) on the same items."""
    xa, xb = _as_array(a), _as_array(b)
    if xa.size != xb.size:
        raise ValueError("paired comparison needs the same items for both systems")
    d = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    observed = float(d.mean())
    # Shift the bootstrap distribution to the null (mean 0) and count as-extreme values.
    centred = boots - observed
    p = float((np.abs(centred) >= abs(observed)).mean())
    return PairedResult(Interval(observed, float(low), float(high), level), p, int(d.size))


def mcnemar_exact(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> tuple[int, int, float]:
    """Exact McNemar test for binary scores. Returns (a_only, b_only, two-sided p)."""
    xa, xb = _as_array(a), _as_array(b)
    if xa.size != xb.size:
        raise ValueError("paired comparison needs the same items for both systems")
    if not (np.isin(xa, (0.0, 1.0)).all() and np.isin(xb, (0.0, 1.0)).all()):
        raise ValueError("McNemar needs binary (0/1) scores")
    a_only = int(((xa == 1) & (xb == 0)).sum())
    b_only = int(((xa == 0) & (xb == 1)).sum())
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return a_only, b_only, min(1.0, 2 * tail)


def _z(alpha: float, power: float) -> float:
    return _Z.inv_cdf(1 - alpha / 2) + _Z.inv_cdf(power)


def mdd_unpaired(n: int, p: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest detectable difference between two accuracies near ``p``, each on ``n``
    independent items (normal approximation)."""
    if n <= 0 or not 0 <= p <= 1:
        raise ValueError("need n > 0 and 0 <= p <= 1")
    return _z(alpha, power) * math.sqrt(2 * p * (1 - p) / n)


def mdd_paired(n: int, discordant_rate: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest detectable difference when both systems answer the same ``n`` items and
    a fraction ``discordant_rate`` of items get different outcomes (one right, one wrong).
    Pairing helps a lot when the systems agree on most items."""
    if n <= 0 or not 0 <= discordant_rate <= 1:
        raise ValueError("need n > 0 and 0 <= discordant_rate <= 1")
    return _z(alpha, power) * math.sqrt(discordant_rate / n)


def items_needed(mdd: float, p: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items per system needed (unpaired) to detect a difference of ``mdd`` near ``p``."""
    if mdd <= 0:
        raise ValueError("mdd must be positive")
    return math.ceil(2 * p * (1 - p) * (_z(alpha, power) / mdd) ** 2)
