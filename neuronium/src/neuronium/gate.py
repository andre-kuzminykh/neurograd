"""The gate's yardstick: how a candidate is compared with what runs now, the same way for every kind of change.

A learned skill edit (``learn/learner.py``) and a plug-in's artifact (``plugins.py``) are both admitted by
running the same eval cases twice — as things are, and with the change — and comparing:

* **no regression:** a case that passed fully before must still pass fully;
* **no drop** of the mean score beyond the tolerance;
* **no loss of coverage:** a candidate may not do better by making checks unrunnable. A score that rises while
  coverage falls is flagged as a gaming signal (ImpossibleBench, arXiv:2510.20270, measures exactly this kind
  of shortcut).

The comparison is **paired** — the same cases before and after — so it also reports wins, losses and ties per
case with an exact sign test, and, when the gate measured it, the **noise floor**: how much the baseline's own
score moves between two identical runs. A change smaller than the noise is flagged: it is not an improvement,
whatever the mean says.

``compare`` returns a verdict (``accepted``, ``rejected`` or ``unscored``), a reason in words, and the
numbers behind it. It never runs anything itself. ``split`` divides cases into a development set and a held-out
set, deterministically, so that a gate consulted again and again cannot be fitted to.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .stats import sign_test


def split(cases: list[dict[str, Any]], holdout: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(development, held-out) cases: a case's own ``split`` decides, else a hash of its id. Without enough cases
    for both, everything is development."""
    if holdout <= 0:
        return list(cases), []
    dev, held = [], []
    for c in cases:
        where = c.get("split")
        if where not in ("dev", "holdout"):
            h = int(hashlib.sha256(str(c.get("id") or c.get("task")).encode()).hexdigest()[:8], 16) % 1000
            where = "holdout" if h < holdout * 1000 else "dev"
        (held if where == "holdout" else dev).append(c)
    if not dev or not held:
        return list(cases), []
    return dev, held


def compare(base: dict[str, Any], cand: dict[str, Any], *, tolerance: float = 0.0,
            noise: float | None = None) -> dict[str, Any]:
    """Compare two reports of ``Evals.run_cases`` over the same cases (the baseline first)."""
    regressed = [b["id"] for b, c in zip(base["results"], cand["results"])
                 if (b["score"] or 0) >= 1.0 and (c["score"] or 0) < 1.0]
    wins = sum(1 for b, c in zip(base["results"], cand["results"]) if (c["score"] or 0) > (b["score"] or 0) + 1e-9)
    losses = sum(1 for b, c in zip(base["results"], cand["results"]) if (c["score"] or 0) + 1e-9 < (b["score"] or 0))
    cov_b, cov_c = base.get("coverage"), cand.get("coverage")
    report: dict[str, Any] = {"cases": base.get("cases", len(base["results"])), "baseline": base["score"],
                              "candidate": cand["score"], "regressed": regressed,
                              "coverage": {"baseline": cov_b, "candidate": cov_c}, "flags": [],
                              "paired": {"wins": wins, "losses": losses,
                                         "ties": len(base["results"]) - wins - losses,
                                         "p": round(sign_test(wins, losses), 4)},
                              "noise": noise}
    lost = cov_b is not None and cov_c is not None and cov_c + 1e-9 < cov_b
    if lost and base["score"] is not None and cand["score"] is not None and cand["score"] > base["score"]:
        report["flags"].append("the score rose while fewer checks could run")
    if noise is not None and base["score"] is not None and cand["score"] is not None \
            and abs(cand["score"] - base["score"]) <= noise + 1e-9:
        report["flags"].append(f"the difference is within the noise floor ({noise:.2f})")
    if base["score"] is None or cand["score"] is None:
        return {**report, "verdict": "unscored", "reason": "the checks could not score (offline judge?)"}
    if regressed:
        return {**report, "verdict": "rejected", "reason": f"regressed on {len(regressed)} case(s) that passed before"}
    if cand["score"] + 1e-9 < base["score"] - tolerance:
        return {**report, "verdict": "rejected", "reason": f"score fell {base['score']:.2f} → {cand['score']:.2f}"}
    if lost:
        return {**report, "verdict": "rejected",
                "reason": f"coverage fell {cov_b:.2f} → {cov_c:.2f}: fewer checks could run with the change"}
    return {**report, "verdict": "accepted",
            "reason": f"validated: {base['score']:.2f} → {cand['score']:.2f} on {report['cases']} case(s)"}
