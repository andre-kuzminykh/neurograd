"""Measuring a Work Model on people's held-out examples, with code and no judge.

``eval.jsonl`` (written by ``build``) holds people's examples that no training saw: a conversation whose last turn
is the answer people wanted. ``score`` asks a model (anything with the teacher's ``sample`` method: a served model
through ``OpenAICompatTeacher``, or a local one) for its answer to each, and decides it with a verifier made from
the answer people wanted:

* a record that carries its own ``verify`` is checked with it;
* an expected answer with tool calls → the same calls with the same arguments (``tool_calls``);
* an expected label from the closed set of the role's labels in the file (yes/no, allow/hold …) → ``choice``;
* an expected answer that is one number → ``numeric``;
* anything else — free text — is **unscored**: only a person (or a judge, which Syntropy does not use) can say
  whether two texts mean the same, and an unscored example never counts as passed or failed.

``compare(base, trained)`` pairs the two runs example by example: wins, losses, ties, and an exact sign test on the
pairs that differ. A trained model is better only when it wins more pairs than it loses and the test says the
difference is unlikely to be chance; on a few dozen examples it usually cannot say, and the result says so.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable

from . import verify
from .needs import wilson

_ONE_NUMBER = re.compile(r"^\s*[-+]?\d[\d\s,.]*\s*$")


def expected(record: dict[str, Any], labels: Iterable[str] = ()) -> dict[str, Any] | None:
    """The verifier a held-out example is scored with, or ``None`` when it can only be judged."""
    if record.get("verify"):
        return record["verify"]
    msgs = record.get("messages") or []
    if not msgs or msgs[-1].get("role") != "assistant":
        return None
    want = msgs[-1]
    calls = verify.as_message(want)["tool_calls"]
    if calls:
        return {"kind": "tool_calls", "expect": calls}
    content = str(want.get("content") or "").strip()
    options = sorted(set(labels))
    first = content.splitlines()[0].strip().lower() if content else ""
    if options and first in options:
        return {"kind": "choice", "options": options, "expect": first}
    if content and _ONE_NUMBER.match(content):
        found = verify._numbers(content)
        if len(found) == 1:
            return {"kind": "numeric", "expect": found[0]}
    return None


def labels_of(records: list[dict[str, Any]], *, max_labels: int = 8) -> list[str]:
    """The closed set of labels a decision model's examples answer with: first lines that are one word and recur.
    Empty when the answers are not labels."""
    firsts = Counter()
    for r in records:
        msgs = r.get("messages") or []
        if msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
            line = str(msgs[-1].get("content") or "").strip().splitlines()
            if line and re.fullmatch(r"[\w-]+", line[0].strip()):
                firsts[line[0].strip().lower()] += 1
    common = [w for w, n in firsts.most_common(max_labels) if n >= 2]
    return common if len(common) >= 2 else []


def score(model: Any, records: Iterable[dict[str, Any]], *, limit: int | None = None, seed: int = 0,
          labels: Iterable[str] | None = None) -> dict[str, Any]:
    """Ask ``model`` for one answer to each held-out example and decide it. ``model.sample(messages, tools=,
    n=1, seed=)`` returns a list with one message. ``labels`` is the closed set of a decision model's answers;
    by default it is read from the examples themselves (``labels_of``), which cannot see a label they lack."""
    rows = list(records)[:limit] if limit else list(records)
    labels = list(labels) if labels is not None else labels_of(rows)
    results = []
    for i, r in enumerate(rows):
        spec = expected(r, labels)
        prompt = (r.get("messages") or [])[:-1]
        if spec is None or not prompt:
            results.append({"i": i, "ok": None, "why": "unscored: free text"})
            continue
        try:
            got = (model.sample(prompt, tools=r.get("tools"), n=1, seed=seed + i) or [""])[0]
            res = verify.check(spec, got)
        except Exception as exc:  # a failed call is a failed answer, and says why
            res = {"ok": False, "why": f"error: {type(exc).__name__}: {str(exc)[:200]}"}
        results.append({"i": i, **res})
    return summarize(results)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r["ok"] is not None]
    passed = sum(1 for r in scored if r["ok"])
    low, high = wilson(passed, len(scored))
    return {"examples": len(results), "scored": len(scored), "passed": passed,
            "rate": round(passed / len(scored), 4) if scored else None, "low": round(low, 4), "high": round(high, 4),
            "unscored": len(results) - len(scored), "results": results}


def compare(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    """Pair two runs on the same examples: wins, losses, ties and an exact two-sided sign test."""
    a = {r["i"]: r["ok"] for r in base["results"]}
    b = {r["i"]: r["ok"] for r in trained["results"]}
    both = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    wins = sum(1 for i in both if b[i] and not a[i])
    losses = sum(1 for i in both if a[i] and not b[i])
    p = sign_test(wins, losses)
    if not both:  # "no difference" would read as a result; nothing was measured
        verdict = ("nothing scored: every example is free text, or its answer is not one of a closed set of "
                   "labels (give the labels)")
    elif wins + losses == 0:
        verdict = "no difference on the scored examples"
    elif p < 0.05 and wins > losses:
        verdict = "better"
    elif p < 0.05 and losses > wins:
        verdict = "worse"
    else:
        verdict = "cannot tell: the difference may be chance"
    return {"pairs": len(both), "wins": wins, "losses": losses, "ties": len(both) - wins - losses,
            "p": round(p, 4), "verdict": verdict, "base": _brief(base), "trained": _brief(trained)}


def sign_test(wins: int, losses: int) -> float:
    """The exact two-sided binomial sign test's p-value for ``wins`` against ``losses`` (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _brief(run: dict[str, Any]) -> dict[str, Any]:
    return {k: run[k] for k in ("scored", "passed", "rate", "low", "high", "unscored")}
