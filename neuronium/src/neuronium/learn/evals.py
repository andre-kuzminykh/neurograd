"""Evaluation suites: the yardstick a change must pass before it is kept.

A suite is a JSON-lines file in ``.neuronium/evals/``; one case per line::

    {"id": "c1", "task": "…", "checks": [{"type": "contains", "value": "Lisbon"}], "skill": "…", "task_type": "…"}

Checks: ``contains``, ``not_contains``, ``regex``, ``equals``, ``json_field`` (``path`` + ``value``),
``min_len``, ``max_len``, ``similar`` (``value`` + ``min``, lexical), ``judge`` (``criteria``, model-graded —
skipped offline, never counted as a pass). A case's score is the share of ALL its checks that passed: a check
that could not run counts against it, and the share that ran is reported as its *coverage*. A correction a person gives becomes a case here, so every lesson
learned from feedback is also a regression test. The learner never edits existing cases: the yardstick is
kept outside of what the system optimizes.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from .. import prompts
from .._version import __version__
from ..skills.expr import MISSING, lookup
from ..util import as_text, canonical_json, clip, extract_json, new_id, short_hash, similarity

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..skills.ir import SkillGraph

FEEDBACK_SUITE = "feedback"
# a graph made of these reads nothing but its input, its skills and its models: its result on a case can be reused
REUSABLE_OPS = {"llm", "code", "skill"}


class Evals:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine

    @property
    def folder(self) -> Path:
        return self.engine.workspace.evals_dir

    def suites(self) -> list[str]:
        if not self.folder.is_dir():
            return []
        return sorted(p.stem for p in self.folder.glob("*.jsonl"))

    def load(self, suite: str) -> list[dict[str, Any]]:
        path = self._path(suite)
        if not path.exists():
            raise FileNotFoundError(f"no eval suite {suite!r} at {path}")
        cases = []
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{n}: not JSON: {exc}") from exc
            case.setdefault("id", f"{suite}-{n}")
            case["suite"] = suite
            cases.append(case)
        return cases

    def add_case(self, suite: str, case: dict[str, Any]) -> dict[str, Any]:
        if not case.get("task") or not case.get("checks"):
            raise ValueError("an eval case needs a task and at least one check")
        case = {"id": case.get("id") or new_id("case"), **case}
        path = self._path(suite)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")
        return case

    def forget(self, run_ids: Iterable[str]) -> int:
        """Removes the cases learned from these runs (their ``source``): they hold the words of whoever asked, who asked
        to be forgotten (NG-1345). Returns how many."""
        gone, n = set(run_ids), 0
        for suite in self.suites() if gone else ():
            path, kept = self._path(suite), []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    source = json.loads(line).get("source")
                except (ValueError, AttributeError):
                    source = None
                if source in gone:
                    n += 1
                else:
                    kept.append(line)
            path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        return n

    def cases_for(self, *, skill: str | None = None, task_type: str | None = None,
                  exclude_source: str | None = None) -> list[dict[str, Any]]:
        out = []
        for suite in self.suites():
            for case in self.load(suite):
                if exclude_source and case.get("source") == exclude_source:
                    continue
                if skill and case.get("skill") == skill:
                    out.append(case)
                elif task_type and not case.get("skill") and case.get("task_type") == task_type:
                    out.append(case)
        return out

    # -- running -------------------------------------------------------------------------------------------
    def check(self, case: dict[str, Any], output: Any) -> tuple[float | None, list[dict[str, Any]]]:
        text = as_text(output)
        details = []
        for chk in case.get("checks") or []:
            ok, note = self._one(chk, text, case)
            details.append({"type": chk.get("type"), "ok": ok, "note": note})
        ran = [d for d in details if d["ok"] is not None]
        if not ran:
            return None, details
        # a check that could not run is not a pass, and leaving it out of the denominator would let a change
        # raise its score by making checks unrunnable; how many ran is reported as the coverage
        return round(sum(1 for d in ran if d["ok"]) / len(details), 3), details

    def _one(self, chk: dict[str, Any], text: str, case: dict[str, Any]) -> tuple[bool | None, str]:
        kind = chk.get("type")
        value = chk.get("value", "")
        low = text.lower()
        try:
            if kind == "contains":
                return str(value).lower() in low, ""
            if kind == "not_contains":
                return str(value).lower() not in low, ""
            if kind == "regex":
                return re.search(str(value), text, re.M) is not None, ""
            if kind == "equals":
                return " ".join(low.split()) == " ".join(str(value).lower().split()), ""
            if kind == "min_len":
                return len(text) >= int(value), f"{len(text)} chars"
            if kind == "max_len":
                return len(text) <= int(value), f"{len(text)} chars"
            if kind == "similar":
                s = similarity(text, str(value))
                return s >= float(chk.get("min", 0.5)), f"similarity {s:.2f}"
            if kind == "json_field":
                data = extract_json(text)
                path = str(chk.get("path", ""))
                got = lookup({"d": data}, "d", path)
                if got is MISSING:
                    return False, f"{path} is missing"
                return as_text(got) == as_text(value), f"{path} = {clip(as_text(got), 80)}"
            if kind == "judge":
                return self._judge(case, text, str(chk.get("criteria") or value))
        except (ValueError, re.error) as exc:
            return False, f"check error: {exc}"
        return None, f"unknown check type {kind!r}"

    def _judge(self, case: dict[str, Any], text: str, criteria: str) -> tuple[bool | None, str]:
        e = self.engine
        ctx = e.open_run(f"judge: {clip(case.get('task', ''), 80)}", kind="eval.judge", record=False)
        try:
            if ctx.offline("eval.judge"):
                e.close_run(ctx, "skipped", error="no model to judge with")
                return None, "skipped offline"
            data = ctx.ask_json("eval.judge", *prompts.judge(case.get("task", ""), clip(text, 8000), criteria))
            e.close_run(ctx, "ok", output=data)
            return bool(data.get("pass")), str(data.get("reason") or "")
        except Exception as exc:
            e.close_run(ctx, "failed", error=str(exc))
            return None, f"judge failed: {exc}"

    def run_case(self, case: dict[str, Any], *, graph: "SkillGraph | None" = None, skill: str | None = None,
                 doc: str | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one case: as the named skill, or as a ``graph`` (with ``doc``, the documentation a skill version
        built from it would carry, so a candidate is judged as it would run). ``extra`` adds harness settings
        for the run (``_artifacts``: the plug-in artifacts to apply, for a gate's trial). The task is asked as if for
        the first time (``_unseen``): a case made of a person's correction would else find its answer in memory."""
        harness = {**(case.get("harness") or {}), "_unseen": str(case["task"]), **({"_skill_doc": doc} if doc else {}),
                   **(extra or {})}
        result = self.engine.run(case["task"], skill=skill or (None if graph is not None else case.get("skill")),
                                 graph=graph, record=False, kind="eval", harness=harness)
        score, details = self.check(case, result.output) if result.ok else (0.0, [{"ok": False, "note": result.error}])
        return {"id": case.get("id"), "task": clip(case["task"], 200), "score": score, "run_id": result.run_id,
                "output": clip(result.text(), 600), "details": details, "coverage": coverage(details)}

    def run_cases(self, cases: list[dict[str, Any]], *, graph: "SkillGraph | None" = None,
                  skill: str | None = None, doc: str | None = None) -> dict[str, Any]:
        return report_of([self.run_case(c, graph=graph, skill=skill, doc=doc) for c in cases])

    def baseline(self, cases: list[dict[str, Any]], *, graph: "SkillGraph", doc: str | None = None
                 ) -> dict[str, Any]:
        """The current version's results on a gate's cases, reused while nothing they depend on has changed
        (``learn.baseline_cache``, for ``learn.baseline_cache_hours``): every edit of one version is compared
        with the same baseline instead of paying for it again. A reused result says ``cached``; a run that failed
        is measured again next time; a graph that reads the world (a tool, a sub-agent, a person) is never reused.
        The reused sample is one draw: its chance errors are shared by every gate that reuses it (``noise_runs``
        measure afresh)."""
        e = self.engine
        cfg = e.workspace.config["learn"]
        stamp = self.stamp(graph, doc) if str(cfg.get("baseline_cache", True)).lower() not in ("false", "0", "off") \
            else None
        if stamp is None:
            return self.run_cases(cases, graph=graph, doc=doc)
        ttl = float(cfg.get("baseline_cache_hours", 24) or 0) * 3600
        results = []
        for case in cases:
            key = "evals.baseline:" + short_hash(canonical_json(
                [stamp, {k: case.get(k) for k in ("id", "task", "checks", "harness", "inputs", "task_type")}]), 32)
            try:
                hit = json.loads(e.store.get_meta(key) or "null")
            except ValueError:
                hit = None
            if isinstance(hit, dict) and time.time() - float(hit.get("at") or 0) < ttl:
                results.append({**hit["result"], "cached": True})
                continue
            res = self.run_case(case, graph=graph, doc=doc)
            if (e.runs.get(res["run_id"]) or {}).get("status") == "ok":
                e.store.set_meta(key, canonical_json({"at": time.time(), "result": res}))
            results.append(res)
        return report_of(results)

    def stamp(self, graph: "SkillGraph", doc: str | None) -> str | None:
        """What a graph's result on a case depends on, hashed: the graph, its documentation, the skills it calls
        (each one's version and documentation, all the way down), the models and their settings, the harness, the
        active plug-in artifacts, the code ops and the engine's version. None when the graph reads the world."""
        e = self.engine
        skills: dict[str, Any] = {}
        todo = [graph]
        while todo:
            g = todo.pop()
            every = list(g.every())
            if {op.kind for op in every} - REUSABLE_OPS:
                return None
            for op in every:
                if op.kind == "skill" and op.skill and op.skill not in skills:
                    sk = e.skills.get(op.skill)
                    skills[op.skill] = [sk.version, sk.status, short_hash(sk.doc or "")] if sk else None
                    if sk is not None:
                        todo.append(sk.skill_graph())
        cfg = e.workspace.config
        return short_hash(canonical_json({
            "graph": graph.to_dict(), "doc": doc or "", "skills": skills, "model": cfg.get("model"),
            "roles": cfg.get("roles"), "worker": e.model_name(), "harness": cfg.get("harness"),
            "artifacts": [[a["id"], short_hash(canonical_json(a.get("manifest") or {}))] for a in e.plugins.active()],
            "ops": e.ops.names(),
            "engine": __version__}), 32)

    def run_cases_with(self, cases: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
        """Run cases as they come (their own skill or none) with extra harness settings on every run."""
        results = [self.run_case(c, extra=extra) for c in cases]
        return report_of(results)

    def run_suite(self, suite: str) -> dict[str, Any]:
        report = self.run_cases(self.load(suite))
        report["suite"] = suite
        return report

    def _path(self, suite: str) -> Path:
        name = re.sub(r"[^\w.-]", "_", suite)
        return self.folder / (name if name.endswith(".jsonl") else name + ".jsonl")


def report_of(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r["score"] for r in results if r["score"] is not None]
    covered = [r["coverage"] for r in results if r["coverage"] is not None]
    return {"cases": len(results), "scored": len(scored),
            "score": round(sum(scored) / len(scored), 3) if scored else None,
            "coverage": round(sum(covered) / len(covered), 3) if covered else None, "results": results}


def coverage(details: list[dict[str, Any]]) -> float | None:
    """The share of a case's checks that could run (None for a case with no checks)."""
    if not details:
        return None
    return round(sum(1 for d in details if d.get("ok") is not None) / len(details), 3)
