"""From metrics to a data plan: where each Work Model falls short, and how many examples to make for it.

A metric is one measured slice of work: which Work Model, which slice (a task type, a skill, a checklist item, a
benchmark's domain), how many cases passed out of how many, and the rate wanted. Rows come from anywhere that
counts honestly: Neuronium's eval suites, a benchmark's results, people's verdicts in the decision journal
(``from_journal``), or the agreement of automated checklist verdicts with people's (``from_checklists``).

``plan`` turns the rows into a ``syntropy.plan/1``: per slice, the rate with its Wilson interval, a status, and a
share of the example budget. The rules are deliberately plain:

* **met** — the interval's lower bound clears the target: no examples; training there risks what works;
* **weak** — the rate is below the target and the cases are enough to say so: examples in proportion to the gap;
* **near** — the rate reaches the target but the lower bound does not: a small share, and more measuring;
* **unclear** — fewer than ``min_total`` cases: a small exploring share, and ``measure`` says how many cases more
  would make the slice readable. A plan never calls a slice weak on three cases.

The budget is split by the largest remainder, so the shares always add up to it and the same rows give the same
plan. Nothing here calls a model.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

from . import journal
from .roles import ROLES

PLAN = "syntropy.plan/1"
METRIC = "syntropy.metric/1"
STATUSES = ("weak", "unclear", "near", "met")


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of a rate; ``(0, 1)`` when nothing was counted."""
    if total <= 0:
        return 0.0, 1.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def metric(role: str, slice_: str, passed: int, total: int, *, target: float | None = None,
           source: str | None = None) -> dict[str, Any]:
    """One metric row, checked."""
    row = {"format": METRIC, "role": role, "slice": slice_, "passed": int(passed), "total": int(total)}
    if target is not None:
        row["target"] = float(target)
    if source:
        row["source"] = source
    problems = check_metric(row)
    if problems:
        raise ValueError("; ".join(problems))
    return row


def check_metric(row: Any) -> list[str]:
    if not isinstance(row, dict):
        return ["a metric is an object"]
    out = []
    if row.get("role") not in ROLES:
        out.append(f"role must be one of {', '.join(ROLES)}, not {row.get('role')!r}")
    if not str(row.get("slice") or "").strip():
        out.append("a metric names its slice")
    passed, total = row.get("passed"), row.get("total")
    if not (isinstance(passed, int) and isinstance(total, int)) or isinstance(passed, bool) or isinstance(total, bool):
        out.append("passed and total are whole numbers")
    elif not 0 <= passed <= total:
        out.append(f"passed ({passed}) must be within 0 and total ({total})")
    if "target" in row and not (isinstance(row["target"], (int, float)) and 0 < float(row["target"]) <= 1):
        out.append("target is a rate within (0, 1]")
    return out


def from_journal(entries: Iterable[dict[str, Any]], *, role: str = "reflex", min_rating: float = 0.75,
                 source: str = "people's verdicts") -> list[dict[str, Any]]:
    """People's verdicts about results, per task type: an accept (rated at least ``min_rating``, or unrated) passed;
    a reject, an edit or a redo did not. A bare ``rate`` is a grade without a verdict and is not counted.

    A verdict is about a whole run, so it cannot say which Work Model was at fault; ``role`` says whom to charge
    (the executor by default, whose answer people saw)."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for e in journal.learnable(entries):
        action = e.get("action")
        if action == "rate":
            continue
        ok = action == "accept" and journal.wanted_answer(e, min_rating) is not None
        if action == "accept" and not ok and e.get("output") is None:
            continue  # an accept with nothing accepted says nothing about quality
        c = counts[str(e.get("task_type") or "untyped")]
        c[0] += ok
        c[1] += 1
    return [metric(role, s, p, t, source=source) for s, (p, t) in sorted(counts.items())]


def from_checklists(entries: Iterable[dict[str, Any]], *, source: str = "judge against people") -> list[dict[str, Any]]:
    """How often an automated checklist verdict (``by: judge``) agreed with a person's (``by: person``) on the same
    item of the same result: instinct's metric, per item. Only items both decided, yes or no, are counted."""
    judged: dict[tuple[str, str], str] = {}
    people: dict[tuple[str, str], str] = {}
    texts: dict[str, str] = {}
    for e in journal.effective(entries):
        items = ((e.get("checklist") or {}).get("items")) or []
        target = str((e.get("target") or {}).get("id") or e.get("run_id") or "")
        for item in items:
            if item.get("verdict") not in ("yes", "no"):
                continue
            key = (target, str(item["id"]))
            texts[str(item["id"])] = str(item.get("text") or item["id"])
            if item.get("by") == "judge":
                judged[key] = item["verdict"]
            elif item.get("by") == "person" and e.get("origin") == "human":
                people[key] = item["verdict"]
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for key in judged.keys() & people.keys():
        c = counts[key[1]]
        c[0] += judged[key] == people[key]
        c[1] += 1
    return [metric("instinct", f"checklist:{texts[i]}", p, t, source=source) for i, (p, t) in sorted(counts.items())]


def plan(rows: Iterable[dict[str, Any]], *, budget: int = 1000, target: float = 0.9, min_total: int = 20,
         explore: float = 0.05, z: float = 1.96) -> dict[str, Any]:
    """Metric rows → a ``syntropy.plan/1``: per slice its rate, interval, status and share of ``budget`` examples.

    ``target`` is the default rate wanted (a row's own ``target`` wins); ``explore`` is the share a slice that is
    near or unclear gets relative to a weak slice's weight at the same rate. Rows for the same role and slice are
    added together first."""
    if budget < 0:
        raise ValueError("budget must not be negative")
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        problems = check_metric(row)
        if problems:
            raise ValueError(f"bad metric {row!r}: " + "; ".join(problems))
        key = (row["role"], str(row["slice"]))
        m = merged.setdefault(key, {"role": key[0], "slice": key[1], "passed": 0, "total": 0, "sources": [],
                                    "target": float(row.get("target", target))})
        m["passed"] += row["passed"]
        m["total"] += row["total"]
        if row.get("source") and row["source"] not in m["sources"]:
            m["sources"].append(row["source"])
        if "target" in row:
            m["target"] = float(row["target"])
    items = []
    for m in merged.values():
        n, k, want = m["total"], m["passed"], m["target"]
        rate = k / n if n else 0.0
        low, high = wilson(k, n, z)
        if n < min_total:
            status, weight = "unclear", explore * max(want - rate, want / 2)
        elif low >= want:
            status, weight = "met", 0.0
        elif rate >= want:
            status, weight = "near", explore * (want - low)
        else:
            status, weight = "weak", want - rate
        items.append({**m, "rate": round(rate, 4), "low": round(low, 4), "high": round(high, 4), "status": status,
                      "weight": weight, "measure": max(0, min_total - n)})
    shares = _largest_remainder([it["weight"] for it in items], budget)
    for it, share in zip(items, shares):
        it["examples"] = share
        it["why"] = _why(it)
        del it["weight"]
    items.sort(key=lambda it: (STATUSES.index(it["status"]), -it["examples"], it["role"], it["slice"]))
    by_role = {r: sum(it["examples"] for it in items if it["role"] == r) for r in ROLES}
    return {"format": PLAN, "budget": budget, "target": target, "min_total": min_total, "items": items,
            "by_role": by_role, "measure": [{"role": it["role"], "slice": it["slice"], "cases": it["measure"]}
                                            for it in items if it["measure"]]}


def _largest_remainder(weights: list[float], budget: int) -> list[int]:
    total = sum(weights)
    if total <= 0 or budget == 0:
        return [0] * len(weights)
    raw = [w / total * budget for w in weights]
    out = [int(math.floor(x)) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))
    for i in order[:budget - sum(out)]:
        out[i] += 1
    return out


def _why(it: dict[str, Any]) -> str:
    head = (f"{it['passed']} of {it['total']} ({it['rate']:.0%}, interval {it['low']:.0%}–{it['high']:.0%}) "
            f"against {it['target']:.0%}")
    if it["status"] == "met":
        return head + ": met, no examples"
    if it["status"] == "unclear":
        return head + f": too few cases to tell; measure {it['measure']} more, a small exploring share meanwhile"
    if it["status"] == "near":
        return head + ": at the target, but the interval reaches below it; a small share"
    return head + ": below the target"
