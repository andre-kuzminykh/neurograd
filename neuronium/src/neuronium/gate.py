"""The gate's yardstick: how a candidate is compared with what runs now, the same way for every kind of change.

A learned skill edit (``learn/learner.py``) and a plug-in's artifact (``plugins.py``) are both admitted by
running the same eval cases twice — as things are, and with the change — and comparing:

* **no regression:** a case that passed fully before must still pass fully;
* **no drop** of the mean score beyond the tolerance;
* **no loss of coverage:** a candidate may not do better by making checks unrunnable. A score that rises while
  coverage falls is flagged as a gaming signal (ImpossibleBench, arXiv:2510.20270, measures exactly this kind
  of shortcut).

``compare`` returns a verdict (``accepted``, ``rejected`` or ``unscored``), a reason in words, and the
numbers behind it. It never runs anything itself.
"""
from __future__ import annotations

from typing import Any


def compare(base: dict[str, Any], cand: dict[str, Any], *, tolerance: float = 0.0) -> dict[str, Any]:
    """Compare two reports of ``Evals.run_cases`` over the same cases (the baseline first)."""
    regressed = [b["id"] for b, c in zip(base["results"], cand["results"])
                 if (b["score"] or 0) >= 1.0 and (c["score"] or 0) < 1.0]
    cov_b, cov_c = base.get("coverage"), cand.get("coverage")
    report: dict[str, Any] = {"cases": base.get("cases", len(base["results"])), "baseline": base["score"],
                              "candidate": cand["score"], "regressed": regressed,
                              "coverage": {"baseline": cov_b, "candidate": cov_c}, "flags": []}
    lost = cov_b is not None and cov_c is not None and cov_c + 1e-9 < cov_b
    if lost and base["score"] is not None and cand["score"] is not None and cand["score"] > base["score"]:
        report["flags"].append("the score rose while fewer checks could run")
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
