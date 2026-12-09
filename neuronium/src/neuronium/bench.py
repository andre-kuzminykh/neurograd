"""Benchmarks: the same cases under several harness variants, reported with intervals, not bare means.

    report = Bench(engine).run("smoke", arms={"base": {}, "got": {"strategy": "got"}}, repeat=2)

Every arm runs every case ``repeat`` times. The report gives, per arm, the mean score with a bootstrap interval
and the pass rate with a Wilson interval; per arm against the first, the paired difference with its interval,
wins, losses and an exact sign test. Each case is classified:

* ``solid`` — every arm passes it every time;
* ``tuning`` — some arms pass it and others fail: the harness decides;
* ``flaky`` — the same arm both passes and fails it: noise, not a difference;
* ``capability`` — no arm ever passes it: a better model, a tool or a skill is needed, not another knob;
* ``unscored`` — its checks could not run.

Models are **pinned**: the report names the model behind each role, and a report whose models differ from the
suite's previous bench says so — scores from different models are not compared. With the **response cache** on
(the default), identical requests in the same repeat get the same answer for every arm (common random numbers:
the arms differ only where they ask differently), and a rerun of the bench costs nothing and changes nothing.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from .models.cache import CachedModel
from .stats import bootstrap_mean, bootstrap_mean_diff, sign_test, wilson
from .store import loads
from .util import clip, new_id, now

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine

ROLES = ("worker", "planner", "critic", "learner")


class Bench:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        engine.store.execute("CREATE TABLE IF NOT EXISTS benches (id TEXT PRIMARY KEY, suite TEXT, report TEXT, "
                             "created TEXT)")

    def models(self) -> dict[str, str]:
        out = {}
        for role in ROLES:
            try:
                out[role] = self.engine.router.for_role(role).name
            except ValueError as exc:
                out[role] = f"unavailable: {exc}"
        return out

    def run(self, suite: str | list[dict[str, Any]], *, arms: dict[str, dict[str, Any]] | None = None,
            repeat: int = 1, cache: bool = True) -> dict[str, Any]:
        e = self.engine
        cases = e.evals.load(suite) if isinstance(suite, str) else list(suite)
        name = suite if isinstance(suite, str) else "cases"
        if not cases:
            raise ValueError("no cases to run")
        arms = arms or {"base": {}}
        repeat = max(1, int(repeat))
        bid = new_id("bench")
        caches: list[CachedModel] = []
        scores: dict[str, dict[str, list[float | None]]] = {a: {} for a in arms}
        tokens: dict[str, list[int]] = {a: [] for a in arms}
        coverage: dict[str, list[float]] = {a: [] for a in arms}
        runs: dict[str, list[str]] = {a: [] for a in arms}
        try:
            for r in range(repeat):
                if cache:  # one namespace per repeat: shared by the arms (common random numbers), fixed across reruns
                    e.router.unwrap()
                    e.router.wrap = self._cacher(caches, f"rep{r}")
                for arm, harness in arms.items():
                    for case in cases:
                        res = e.evals.run_case(case, extra=dict(harness))
                        scores[arm].setdefault(str(res["id"]), []).append(res["score"])
                        runs[arm].append(res["run_id"])
                        tokens[arm].append(self._tokens(res["run_id"]))
                        if res.get("coverage") is not None:
                            coverage[arm].append(res["coverage"])
        finally:
            e.router.unwrap()
        report = self._report(bid, name, cases, arms, scores, tokens, coverage, repeat)
        report["cache"] = {"on": cache, "hits": sum(c.hits for c in caches), "misses": sum(c.misses for c in caches)}
        report["runs"] = runs
        last = e.store.one("SELECT report FROM benches WHERE suite=? ORDER BY created DESC, rowid DESC LIMIT 1",
                           [name])
        if last:
            before = (loads(last["report"], {}) or {}).get("models")
            if before and before != report["models"]:
                report["warnings"].append(f"the models changed since the last bench of {name!r} ({before} → "
                                          f"{report['models']}): its scores are not comparable with these")
        e.store.insert("benches", {"id": bid, "suite": name, "report": report, "created": now()})
        return report

    def _cacher(self, caches: list[CachedModel], namespace: str) -> Any:
        def wrap(model: Any) -> CachedModel:
            cached = CachedModel(model, self.engine.store, namespace=namespace)
            caches.append(cached)
            return cached
        return wrap

    def _tokens(self, run_id: str) -> int:
        row = self.engine.store.one("SELECT SUM(tokens) AS t FROM runs WHERE id=? OR root_id=?", [run_id, run_id])
        return int((row or {}).get("t") or 0)

    def _report(self, bid: str, name: str, cases: list[dict[str, Any]], arms: dict[str, dict[str, Any]],
                scores: dict[str, dict[str, list[float | None]]], tokens: dict[str, list[int]],
                coverage: dict[str, list[float]], repeat: int) -> dict[str, Any]:
        ids = [str(c.get("id")) for c in cases]
        per_arm: dict[str, Any] = {}
        for arm in arms:
            flat = [s for cid in ids for s in scores[arm].get(cid, []) if s is not None]
            passed = sum(1 for s in flat if s >= 1.0)
            mean, lo, hi = bootstrap_mean(flat) if flat else (None, None, None)
            plo, phi = wilson(passed, len(flat))
            per_arm[arm] = {"harness": arms[arm], "score": mean, "ci": [lo, hi], "pass": passed, "of": len(flat),
                            "pass_ci": [round(plo, 3), round(phi, 3)],
                            "unscored": sum(1 for cid in ids for s in scores[arm].get(cid, []) if s is None),
                            "coverage": round(sum(coverage[arm]) / len(coverage[arm]), 3) if coverage[arm] else None,
                            "tokens": round(sum(tokens[arm]) / len(tokens[arm])) if tokens[arm] else 0}
        first = next(iter(arms))
        versus = {}
        for arm in list(arms)[1:]:
            a, b = [], []
            for cid in ids:  # the case's mean over repeats, paired across arms
                x = [s for s in scores[first].get(cid, []) if s is not None]
                y = [s for s in scores[arm].get(cid, []) if s is not None]
                if x and y:
                    a.append(sum(x) / len(x))
                    b.append(sum(y) / len(y))
            d, lo, hi = bootstrap_mean_diff(a, b)
            wins = sum(1 for x, y in zip(a, b) if y > x + 1e-9)
            losses = sum(1 for x, y in zip(a, b) if y + 1e-9 < x)
            versus[arm] = {"base": first, "diff": d, "ci": [lo, hi], "wins": wins, "losses": losses,
                           "ties": len(a) - wins - losses, "p": round(sign_test(wins, losses), 4),
                           "verdict": "better" if lo > 0 else "worse" if hi < 0 else "no clear difference"}
        detail = []
        for c in cases:
            cid = str(c.get("id"))
            got = {arm: scores[arm].get(cid, []) for arm in arms}
            detail.append({"id": cid, "task": clip(str(c.get("task", "")), 160), "scores": got,
                           "class": classify(got)})
        return {"id": bid, "suite": name, "cases": len(cases), "repeat": repeat, "models": self.models(),
                "arms": per_arm, "versus": versus, "detail": detail,
                "classes": dict(Counter(d["class"] for d in detail)), "warnings": []}

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.engine.store.query("SELECT id, suite, created FROM benches ORDER BY created DESC, rowid DESC "
                                       "LIMIT ?", [limit])
        return rows

    def get(self, bid: str) -> dict[str, Any] | None:
        row = self.engine.store.one("SELECT report FROM benches WHERE id=?", [bid])
        return loads(row["report"], {}) if row else None


def classify(scores: dict[str, list[float | None]]) -> str:
    """solid, tuning, flaky, capability or unscored — from every arm's scores on one case."""
    scored = {arm: [s for s in v if s is not None] for arm, v in scores.items()}
    if not any(scored.values()):
        return "unscored"
    passes = {arm: [s >= 1.0 for s in v] for arm, v in scored.items() if v}
    if all(all(p) for p in passes.values()):
        return "solid"
    if not any(any(p) for p in passes.values()):
        return "capability"
    if any(any(p) and not all(p) for p in passes.values()):
        return "flaky"
    return "tuning"
