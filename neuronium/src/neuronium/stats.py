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


# -- trust: what a record of successes says, in one word ------------------------------------------------------
def trust(k: float, n: int, *, target: float = 0.8, z: float = Z95) -> dict[str, object]:
    """A label for k successes in n runs against a target success rate:

    * ``untested`` — no runs;
    * ``proven`` — the Wilson lower bound clears the target;
    * ``failing`` — the upper bound is below it;
    * ``unproven`` — the interval still straddles it; ``more`` says how many further runs at the observed rate
      would settle it (None when the observed rate is below the target)."""
    if n <= 0:
        return {"label": "untested", "n": 0, "ok": 0, "lower": 0.0, "upper": 1.0, "more": None, "target": target}
    lo, hi = wilson(k, n, z)
    label = "proven" if lo >= target else "failing" if hi < target else "unproven"
    more = None
    if label == "unproven" and k / n > target:
        rate = k / n
        for extra in range(1, 5000):
            m = n + extra
            if wilson(rate * m, m, z)[0] >= target:
                more = extra
                break
    return {"label": label, "n": n, "ok": round(k, 3), "lower": round(lo, 3), "upper": round(hi, 3), "more": more,
            "target": target}


# -- paired comparisons: the same cases, before and after ------------------------------------------------------
def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test (ties dropped): the chance of a split at least this uneven if neither side
    is better. Equivalent to the exact McNemar test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = _tail_at_least(max(wins, losses), n, 0.5)
    return min(1.0, 2 * tail)


def bootstrap_mean_diff(a: list[float], b: list[float], *, iters: int = 2000, seed: int = 0,
                        level: float = 0.95) -> tuple[float, float, float]:
    """The mean of the paired differences b − a with a percentile bootstrap interval (deterministic seed)."""
    import random

    diffs = [y - x for x, y in zip(a, b)]
    if not diffs:
        return 0.0, 0.0, 0.0
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(iters))
    lo = means[int((1 - level) / 2 * iters)]
    hi = means[min(iters - 1, int((1 + level) / 2 * iters))]
    return round(mean, 4), round(lo, 4), round(hi, 4)


def bootstrap_mean(values: list[float], *, iters: int = 2000, seed: int = 0,
                   level: float = 0.95) -> tuple[float, float, float]:
    """A mean with a percentile bootstrap interval."""
    return bootstrap_mean_diff([0.0] * len(values), values, iters=iters, seed=seed, level=level)


def two_proportions(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float, float]:
    """The difference p2 − p1 of two success rates with Newcombe's hybrid score interval (from Wilson's)."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, -1.0, 1.0
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return round(d, 4), round(lo, 4), round(hi, 4)
