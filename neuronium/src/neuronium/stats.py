"""Honest numbers from few runs: bounds, not ratios.

Three successes in three runs do not make a reliable method: at 95% confidence its failure rate can still be as
high as 63% (exact, one-sided); about 29 clean runs in a row are needed before "fails less than 10% of the time"
holds. Promotion, threshold calibration and comparisons therefore read the lower bound, never the bare ratio.

* ``wilson(k, n)`` — the Wilson score interval (good coverage at small n, never outside [0, 1]);
* ``exact_lower(k, n)`` / ``exact_upper(k, n)`` — one-sided Clopper–Pearson bounds (exact, conservative);
* ``runs_needed(max_failure)`` — clean runs in a row before a failure rate below ``max_failure`` is shown.
"""
from __future__ import annotations

import math

Z95 = 1.959963984540054  # two-sided 95%
Z90 = 1.6448536269514722  # two-sided 90% = one-sided 95%


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials; (0, 1) when there are no trials."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _tail_at_least(k: int, n: int, p: float) -> float:
    """P(X ≥ k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, total)


def exact_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """The one-sided Clopper–Pearson lower bound on the success rate: the smallest p with P(X ≥ k | p) ≥ alpha."""
    if n <= 0 or k <= 0:
        return 0.0
    if k == n:
        return alpha ** (1 / n)
    lo, hi = 0.0, k / n
    for _ in range(60):
        mid = (lo + hi) / 2
        if _tail_at_least(k, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def exact_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """The one-sided Clopper–Pearson upper bound on the success rate."""
    if n <= 0:
        return 1.0
    return 1.0 - exact_lower(n - k, n, alpha)


def runs_needed(max_failure: float, alpha: float = 0.05) -> int:
    """Clean runs in a row before "the failure rate is below ``max_failure``" holds at confidence 1 − alpha."""
    return math.ceil(math.log(alpha) / math.log(1 - max_failure))
