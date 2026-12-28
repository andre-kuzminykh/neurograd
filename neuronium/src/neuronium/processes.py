"""Static processes: a business process pinned to one version of a skill, changed only through shadow runs and a
person's approval, healed from its own failures.

A dynamic run lets the agent choose and re-plan; a **process** does not: every run executes the same pinned skill
graph, so it behaves the same until someone decides otherwise. Its versions move through

    draft → shadow → active → retired          (or → rejected)

* a **draft** names a skill version (a person's proposal, or a heal proposal);
* a **shadow** version runs next to the active one on the same inputs every time the process runs. Its output is
  never delivered, and no tool of it that would change anything (a file, a system, the engine's own memory) is
  called: it gets a dry-run answer instead, and nothing it does counts in the skill's record. The pairs are
  compared: wins, losses, ties, each version's rate with its interval;
* **approval** promotes a shadow version once it has ``processes.min_shadow`` pairs and loses no more pairs than it
  wins (a person may force it); the old active version is retired, and **rollback** brings it back.

A run neither repairs nor re-plans its graph (``processes.repair`` turns repairs back on): a step that fails fails
the run, and the change that would fix it arrives as a version, through shadow and approval.

**Drift.** The success rate of the active version's latest ``window`` runs is compared with its earlier runs
(Newcombe's interval of the difference); an interval wholly below zero is drift.

**Healing.** A process that fails gets a heal proposal: a newer version of its skill (the learner made one after
feedback, through its own gate) becomes a draft in shadow. With no newer version, the failed runs are listed with
what is needed — a person's verdict on one, from which the learner can propose an edit. Nothing about a process
changes without a journal entry; nothing is promoted without a person, unless they say so in the config.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .skills.flow import UNSAID
from .skills.ir import MissingInputs, SkillGraph
from .skills.remembered import Remembered
from .stats import sign_test, two_proportions, wilson
from .util import clip, new_id, now

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine
    from .n8n import Brought

TABLES = """
CREATE TABLE IF NOT EXISTS processes (name TEXT PRIMARY KEY, skill TEXT, description TEXT, created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS process_versions (
    name TEXT, version INTEGER, skill_version INTEGER, status TEXT, origin TEXT, reason TEXT, created TEXT,
    decided TEXT, replaced INTEGER, PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS process_runs (
    id TEXT PRIMARY KEY, name TEXT, version INTEGER, role TEXT, run_id TEXT, pair TEXT, ok INTEGER, score REAL,
    error TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS process_runs_name ON process_runs(name, version);
"""
STATUSES = ("draft", "shadow", "active", "retired", "rejected")
HAND = "hand"  # the source of a skill whose steps a person laid out (``Skill.by_hand``)
LIMITS = ("max_total_ops", "max_llm_calls", "max_seconds", "max_foreach", "max_rows")  # what a run may spend


@dataclass
class Laid:
    """The steps a person gives, read: the ``graph``, the ``problems`` that keep it from being laid out, and what became of
    the nodes when it was a workflow of another tool."""

    plan: Any
    graph: SkillGraph
    problems: list[str] = field(default_factory=list)
    brought: "Brought | None" = None


def _misfits(graph: SkillGraph, tools: Any) -> list[str]:
    """What the steps call their tools with that those do not take, and what they need and are not given: said when a process
    is laid out, and not in the middle of its first run."""
    out = []
    for op in graph.every():
        tool = tools.get(op.tool) if op.kind == "tool" else None
        takes = ((tool.parameters or {}).get("properties") or {}) if tool is not None else {}
        if not takes or not isinstance(op.args, dict):
            continue
        lacks = [k for k in tool.parameters.get("required") or [] if k not in op.args]
        extra = [k for k in op.args if k not in takes] if tool.source in ("builtin", "app") else []
        out += [f"{op.label()}: {tool.name} is not given {', '.join(lacks)}"] if lacks else []
        out += [f"{op.label()}: {tool.name} takes no {', '.join(extra)}; it takes {', '.join(takes)}"] if extra else []
    return out


class Processes:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        engine.store.db.executescript(TABLES)
        self.remembered = Remembered(engine.store)  # from run to run: the rows that were had, what programs wrote down

    @property
    def cfg(self) -> dict[str, Any]:
        return self.engine.workspace.config.get("processes") or {}

    # -- reading -----------------------------------------------------------------------------------------------
    def get(self, name: str) -> dict[str, Any] | None:
        row = self.engine.store.one("SELECT * FROM processes WHERE name=?", [name])
        if row is None:
            return None
        row["versions"] = self.versions(name)
        row["active"] = next((v["version"] for v in row["versions"] if v["status"] == "active"), None)
        row["shadow"] = next((v["version"] for v in row["versions"] if v["status"] == "shadow"), None)
        return row

    def need(self, name: str) -> dict[str, Any]:
        proc = self.get(name)
        if proc is None:
            raise KeyError(f"no process {name!r}")
        return proc

    def by_hand(self, name: str) -> bool:
        """Whether a person laid out the steps of its active version."""
        proc = self.need(name)
        sk = self.engine.skills.get(proc["skill"], self.version(name, proc["active"])["skill_version"]) if proc["active"] else None
        return sk is not None and sk.by_hand

    def list(self) -> list[dict[str, Any]]:
        return [self.get(r["name"]) for r in self.engine.store.query("SELECT name FROM processes ORDER BY name")]  # type: ignore[misc]

    def versions(self, name: str) -> list[dict[str, Any]]:
        rows = self.engine.store.query("SELECT * FROM process_versions WHERE name=? ORDER BY version", [name])
        for v in rows:
            v["runs"], v["ok"] = self._count(name, v["version"])
            lo, hi = wilson(v["ok"], v["runs"])
            v["rate"] = round(v["ok"] / v["runs"], 3) if v["runs"] else None
            v["ci"] = [round(lo, 3), round(hi, 3)]
        return rows

    def version(self, name: str, version: int) -> dict[str, Any]:
        v = next((x for x in self.versions(name) if x["version"] == int(version)), None)
        if v is None:
            raise KeyError(f"process {name} has no version {version}")
        return v

    def runs(self, name: str, version: int | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        """The newest ``limit`` runs, oldest first (drift compares the latest runs with the ones before them)."""
        sql, params = "SELECT * FROM process_runs WHERE name=?", [name]
        if version is not None:
            sql, params = sql + " AND version=?", params + [int(version)]
        return self.engine.store.query(sql + " ORDER BY ts DESC, rowid DESC LIMIT ?", params + [int(limit)])[::-1]

    def _count(self, name: str, version: int) -> tuple[int, int]:
        row = self.engine.store.one("SELECT COUNT(*) AS n, SUM(ok) AS k FROM process_runs WHERE name=? AND version=?",
                                    [name, version]) or {}
        return int(row.get("n") or 0), int(row.get("k") or 0)

    # -- changing ----------------------------------------------------------------------------------------------
    def create(self, name: str, skill: str, *, skill_version: int | None = None, description: str = "",
               reason: str = "") -> dict[str, Any]:
        """A process pinned to a skill version (the skill's current one by default); version 1 is active."""
        name = str(name).strip()
        if not name:
            raise ValueError("a process needs a name")
        if self.get(name) is not None:
            raise ValueError(f"process {name!r} exists; propose a new version instead")
        sk = self._skill(skill, skill_version)
        ts = now()
        self.engine.store.insert("processes", {"name": name, "skill": sk.name, "description": description or sk.description,
                                               "created": ts, "updated": ts})
        self._add(name, sk.version, "active", "person", reason or f"pinned {sk.name} v{sk.version}", decided=ts)
        self.engine.journal.write("decide", "process", name, version=1,
                                  reason=reason or f"a process pinned to {sk.name} v{sk.version}")
        return self.need(name)

    def read(self, plan: Any) -> Laid:
        """The steps a person gives: as a plan file has them (docs/BY-HAND.md), or a workflow of n8n, which is brought over
        (docs/N8N.md). Nothing is kept, and nothing is run."""
        from . import n8n

        brought = n8n.bring(plan) if n8n.is_workflow(plan) else None
        plan = plan if brought is None else brought.plan
        graph, e = SkillGraph.from_plan(plan), self.engine
        graph.by_hand = True
        return Laid(plan, graph, graph.doubts + graph.validate(tools=[t.name for t in e.tools.list()], code=e.ops.names(),
                                                               skills=[s.name for s in e.skills.list()]) + _misfits(graph, e.tools), brought)

    def lay_out(self, name: str, plan: Any, *, description: str = "", source: str = "", reason: str = "",
                shadow: bool = True) -> dict[str, Any]:
        """A process whose steps a person laid out (``read``). A name that is new makes the process, with version 1 active;
        one that is there gets these steps as its next version, in shadow beside the active one unless ``shadow`` is False.
        ``ValueError`` says what of the steps cannot be. ``brought``: what became of the nodes of a workflow of n8n."""
        name, e = str(name).strip(), self.engine
        laid = self.read(plan)
        plan, graph, brought = laid.plan, laid.graph, laid.brought
        if laid.problems:
            raise ValueError(f"{name}: " + "; ".join(laid.problems[:8]))
        source = source or (HAND if brought is None else f"{HAND}:n8n")
        reason = reason or ("laid out by hand" if brought is None else f"brought over from n8n: {brought.line()}")
        proc = self.get(name) if name else None
        skill = proc["skill"] if proc else name
        said = description or str((plan.get("description") if isinstance(plan, dict) else "") or "") or (
            brought.name if brought is not None else "")
        if proc is None and e.skills.get(skill) is not None:
            raise ValueError(f"a skill named {skill!r} is there already; name the process otherwise")
        kept = e.skills.get(skill)
        sk = e.skills.add(skill, graph, description=said or (kept.description if kept else name), source=source)
        if proc is None:
            self.create(name, skill, skill_version=sk.version, description=said, reason=reason)
        else:
            self.propose(name, sk.version, reason=reason, shadow=shadow)
        return {**self.need(name), **({} if brought is None else {"brought": self.told_of(brought)})}

    def told_of(self, brought: "Brought") -> dict[str, Any]:
        """What became of the nodes of a workflow that was brought over, as data and as a text to read (``report``)."""
        return {**brought.to_dict(plan=False), "report": brought.report(self.connected())}

    def connected(self) -> list[str]:
        """The names of the services that the settings know how to reach: connections and servers of tools."""
        config = self.engine.workspace.config
        return [*(config.get("connections") or {}), *(config.get("mcp_servers") or {})]

    def propose(self, name: str, skill_version: int | None = None, *, origin: str = "person", reason: str = "",
                shadow: bool = True) -> dict[str, Any]:
        """A new draft version on a skill version (the skill's current one by default); in shadow at once unless
        ``shadow`` is False."""
        proc = self.need(name)
        sk = self._skill(proc["skill"], skill_version)
        if any(v["skill_version"] == sk.version and v["status"] in ("draft", "shadow", "active")
               for v in proc["versions"]):
            raise ValueError(f"{proc['skill']} v{sk.version} is already a live version of {name}")
        v = self._add(name, sk.version, "draft", origin, reason or f"try {proc['skill']} v{sk.version}")
        self.engine.journal.write("decide", "process", name, version=v, actor=None if origin == "person" else
                                  {"kind": "agent", "id": "healer"},
                                  reason=reason or f"proposed {proc['skill']} v{sk.version}", data={"origin": origin})
        if shadow:
            self._to_shadow(name, v)  # the proposal's entry above covers it
        return self.version(name, v)

    def shadow(self, name: str, version: int, *, reason: str = "") -> dict[str, Any]:
        """Run a draft version in shadow from now on (an earlier shadow goes back to draft); journaled."""
        was = self._to_shadow(name, version)
        self.engine.journal.write("decide", "process", name, version=int(version),
                                  reason=reason or f"v{version} runs in shadow" + (f" instead of v{was}" if was else ""),
                                  data={"shadow": int(version), "previous_shadow": was})
        return self.version(name, version)

    def _to_shadow(self, name: str, version: int) -> int | None:
        v = self.version(name, version)
        if v["status"] not in ("draft", "shadow"):
            raise ValueError(f"{name} v{version} is {v['status']}; only a draft can go into shadow")
        was = self.need(name)["shadow"]
        self.engine.store.execute("UPDATE process_versions SET status='draft' WHERE name=? AND status='shadow'", [name])
        self._status(name, version, "shadow")
        return was if was != int(version) else None

    def approve(self, name: str, version: int, *, force: bool = False, reason: str = "") -> dict[str, Any]:
        """Promote a shadow version: enough pairs, no more lost than won — or a person's override (``force``)."""
        v = self.version(name, version)
        if v["status"] not in ("shadow", "draft"):
            raise ValueError(f"{name} v{version} is {v['status']}")
        cmp = self.compare(name, version)
        if not force:
            if v["status"] != "shadow":
                raise ValueError(f"{name} v{version} has not run in shadow; shadow it first or force it")
            if not cmp["ready"]:
                raise ValueError(cmp["verdict"])
        old = self.need(name)["active"]
        if old is not None:
            self._status(name, old, "retired")
        self._status(name, version, "active")
        self.engine.store.execute("UPDATE process_versions SET replaced=? WHERE name=? AND version=?",
                                  [old, name, int(version)])  # what a rollback goes back to
        self.engine.journal.write("promote", "process", name, version=int(version),
                                  reason=reason or ("approved without enough shadow runs" if force and not cmp["ready"]
                                                    else cmp["verdict"]),
                                  data={"previous": old, "compare": cmp, "forced": bool(force)})
        return self.need(name)

    def reject(self, name: str, version: int, *, reason: str = "") -> dict[str, Any]:
        v = self.version(name, version)
        if v["status"] in ("active", "retired"):
            raise ValueError(f"{name} v{version} is {v['status']}; roll it back instead")
        self._status(name, version, "rejected")
        self.engine.journal.write("reject", "process", name, version=int(version), reason=reason or "rejected")
        return self.need(name)

    def rollback(self, name: str, *, reason: str = "") -> dict[str, Any]:
        """The active version is retired and the one it replaced is active again (a second rollback goes back
        further, never forward to the version just rolled back)."""
        proc = self.need(name)
        current = proc["active"]
        if current is None:
            raise ValueError(f"{name} has no active version")
        back = self.version(name, current).get("replaced")
        if back is None:
            raise ValueError(f"{name} has no earlier version to go back to: v{current} replaced none")
        self._status(name, current, "retired")
        self._status(name, int(back), "active")
        self.engine.journal.write("rollback", "process", name, version=int(back),
                                  reason=reason or f"back to v{back}", data={"from": current})
        return self.need(name)

    # -- running -------------------------------------------------------------------------------------------------
    def run(self, name: str, task: str, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run the active version; the shadow version, if any, runs on the same task and inputs next to it. A call
        without an input the active version reads is refused (``MissingInputs``) before either version runs. One that
        works on what it is given, or on what its first step gets, needs no words: its name is its task."""
        proc = self.need(name)
        task = str(task or "").strip()
        if not task:
            task, inputs = proc["name"], {**(inputs or {}), UNSAID: True}
        if proc["active"] is None:
            raise ValueError(f"{name} has no active version")
        active = self.version(name, proc["active"])
        sk = self.engine.skills.get(proc["skill"], active["skill_version"])
        missing = sk.skill_graph().missing({"task": task, **(inputs or {})}) if sk is not None else []
        if missing:  # the caller's mistake, not the version's: no run of either version is counted
            raise MissingInputs(f"process {name!r} (skill {proc['skill']!r} v{active['skill_version']})", missing)
        res = self._run(proc, active, task, inputs, role="active")
        out: dict[str, Any] = {"process": name, "version": active["version"], "result": res}
        if proc["shadow"] is not None:
            shadow = self.version(name, proc["shadow"])
            out["shadow"] = self._run(proc, shadow, task, inputs, role="shadow", pair=res["run_id"])
            out["shadow_version"] = shadow["version"]
        return out

    def _run(self, proc: dict[str, Any], v: dict[str, Any], task: str, inputs: dict[str, Any] | None, *, role: str,
             pair: str | None = None) -> dict[str, Any]:
        harness: dict[str, Any] = {"_skill_version": v["skill_version"], "_process": f"{proc['name']}@{v['version']}"}
        harness.update(self.limits())
        if not self.cfg.get("repair", False):  # static: the pinned graph runs as it is; a failure fails
            harness.update({"max_edits": 0, "max_replans": 0})
        if role == "shadow":
            # (nor is it shown what the active version answered; what the process remembers it finds as that one did)
            harness.update({"_shadow": True, "_unseen": task, "_beside": pair})
        result = self.engine.run(task, skill=proc["skill"], inputs=inputs, harness=harness, kind="process",
                                 record=role == "active")
        self._ran(proc["name"], v["version"], role, result, pair)
        return {"run_id": result.run_id, "status": result.status, "ok": result.passed, "score": result.score,
                "output": result.output, "error": result.error or None}

    def limits(self) -> dict[str, float]:
        """What one run of a process may spend: its own limits (``processes.max_…``), or the harness's where larger."""
        harness = self.engine.workspace.config["harness"]
        return {k: max(self.cfg[k], harness.get(k) or 0) for k in LIMITS if self.cfg.get(k)}

    def _ran(self, name: str, version: int, role: str, result: Any, pair: str | None = None) -> None:
        self.engine.store.insert("process_runs", {
            "id": new_id("pr"), "name": name, "version": version, "role": role, "run_id": result.run_id, "pair": pair,
            "ok": int(result.passed), "score": result.score, "error": clip(result.error or "", 300) or None, "ts": now()})

    def ended(self, process: str, result: Any) -> None:
        """A run of a process (``name@version``) that had stopped went on and ended (``Engine.resume``): it counts once,
        by this end."""
        name, _, version = process.rpartition("@")
        changed = self.engine.store.execute(
            "UPDATE process_runs SET ok=?, score=?, error=?, ts=? WHERE run_id=?",
            [int(result.passed), result.score, clip(result.error or "", 300) or None, now(), result.run_id])
        if not changed.rowcount:
            self._ran(name, int(version), "active", result)

    # -- measuring -----------------------------------------------------------------------------------------------
    def compare(self, name: str, version: int) -> dict[str, Any]:
        """A shadow version against the active runs it was paired with: wins, losses, ties, and each side's rate."""
        pairs = []
        for r in self.runs(name, version):
            if r["role"] != "shadow" or not r["pair"]:
                continue
            other = self.engine.store.one("SELECT ok FROM process_runs WHERE run_id=?", [r["pair"]])
            if other is not None:
                pairs.append((bool(other["ok"]), bool(r["ok"])))
        wins = sum(1 for a, s in pairs if s and not a)
        losses = sum(1 for a, s in pairs if a and not s)
        n = len(pairs)
        need = int(self.cfg.get("min_shadow", 5))
        rates = {}
        for side, k in (("active", sum(1 for a, _ in pairs if a)), ("shadow", sum(1 for _, s in pairs if s))):
            lo, hi = wilson(k, n)
            rates[side] = {"ok": k, "rate": round(k / n, 3) if n else None, "ci": [round(lo, 3), round(hi, 3)]}
        p = sign_test(wins, losses)
        ready = n >= need and losses <= wins
        if n < need:
            verdict = f"{n} of {need} shadow pairs so far: not enough to decide"
        elif losses > wins:
            verdict = f"the shadow version lost {losses} pair(s) and won {wins}: keep the active one"
        else:
            verdict = (f"the shadow version won {wins} and lost {losses} of {n} pairs (sign test p={p:.3f})"
                       + ("; it is no worse" if wins == losses else "; it is better" if p < 0.05 else ""))
        return {"pairs": n, "wins": wins, "losses": losses, "ties": n - wins - losses, "p": round(p, 4),
                "rates": rates, "need": need, "ready": ready, "verdict": verdict}

    def drift(self, name: str, *, window: int | None = None) -> dict[str, Any]:
        """Whether the active version's latest runs succeed less often than its earlier runs did."""
        proc = self.need(name)
        w = int(window or self.cfg.get("drift_window", 10))
        rows = [r for r in self.runs(name, proc["active"]) if r["role"] == "active"] if proc["active"] else []
        recent, earlier = rows[-w:], rows[:-w]
        if len(recent) < w or len(earlier) < w:
            return {"drift": None, "reason": f"{len(rows)} run(s): {2 * w} are needed to compare {w} with {w}",
                    "runs": len(rows)}
        k1, k2 = sum(r["ok"] for r in earlier), sum(r["ok"] for r in recent)
        diff, lo, hi = two_proportions(k1, len(earlier), k2, len(recent))
        drift = hi < 0
        return {"drift": drift, "runs": len(rows), "earlier": {"n": len(earlier), "ok": k1},
                "recent": {"n": len(recent), "ok": k2}, "diff": round(diff, 3), "diff_ci": [round(lo, 3), round(hi, 3)],
                "reason": (f"the last {w} runs succeed {k2}/{w}, earlier {k1}/{len(earlier)}: "
                           + ("worse beyond chance" if drift else "no change beyond chance"))}

    def heal(self, name: str) -> dict[str, Any]:
        """A heal proposal for a process that fails: a newer version of its skill goes into shadow. Without one,
        what is needed is said: a person's verdict on a failed run, from which the learner may propose an edit."""
        proc = self.need(name)
        failed = [r for r in self.runs(name, proc["active"]) if r["role"] == "active" and not r["ok"]] \
            if proc["active"] is not None else []
        active = self.version(name, proc["active"]) if proc["active"] is not None else None
        # every skill version this process already had: live, rejected, or retired (replaced, or rolled back)
        taken = {v["skill_version"] for v in proc["versions"]}
        newer = [s for s in self.engine.skills.versions(proc["skill"])
                 if active and s.version > active["skill_version"] and s.version not in taken and s.status != "retired"]
        if newer:
            sk = max(newer, key=lambda s: s.version)
            why = ((f"{len(failed)} failed run(s); " if failed else "")
                   + f"{proc['skill']} has v{sk.version}, newer than the pinned v{active['skill_version']}"
                   + (f" ({clip(sk.doc.splitlines()[-1], 160)})" if sk.doc else ""))
            v = self.propose(name, sk.version, origin="heal", reason=why)
            return {"proposed": v["version"], "skill_version": sk.version, "reason": why, "failed": len(failed)}
        if not failed:
            return {"proposed": None, "reason": "nothing to heal: the active version has not failed", "failed": 0}
        rated = {r["run_id"] for r in self.engine.store.query(
            "SELECT DISTINCT run_id FROM feedback WHERE run_id IN (%s)" % ",".join("?" * len(failed)),
            [r["run_id"] for r in failed])} if failed else set()
        return {"proposed": None, "failed": len(failed), "rated": len(rated),
                "reason": (f"{len(failed)} failed run(s), {len(rated)} with a person's verdict; no newer version of "
                           f"{proc['skill']} yet — " + ("the learner works from the verdicts (`neuronium learn`), then "
                                                        "heal again" if rated else
                                                        f"say what was wrong with one (`neuronium bad {failed[-1]['run_id']} "
                                                        "--comment …`) so the learner can propose an edit")),
                "runs": [r["run_id"] for r in failed[-5:]]}

    # -- helpers -------------------------------------------------------------------------------------------------
    def _skill(self, skill: str, version: int | None) -> Any:
        sk = self.engine.skills.get(skill, int(version) if version else None)
        if sk is None:
            raise KeyError(f"no skill {skill!r}" + (f" version {version}" if version else ""))
        return sk

    def _add(self, name: str, skill_version: int, status: str, origin: str, reason: str, *,
             decided: str | None = None) -> int:
        row = self.engine.store.one("SELECT MAX(version) AS v FROM process_versions WHERE name=?", [name]) or {}
        v = int(row.get("v") or 0) + 1
        self.engine.store.insert("process_versions", {"name": name, "version": v, "skill_version": skill_version,
                                                      "status": status, "origin": origin, "reason": clip(reason, 400),
                                                      "created": now(), "decided": decided})
        self.engine.store.execute("UPDATE processes SET updated=? WHERE name=?", [now(), name])
        return v

    def _status(self, name: str, version: int, status: str) -> None:
        self.engine.store.execute("UPDATE process_versions SET status=?, decided=? WHERE name=? AND version=?",
                                  [status, now(), name, int(version)])
        self.engine.store.execute("UPDATE processes SET updated=? WHERE name=?", [now(), name])

