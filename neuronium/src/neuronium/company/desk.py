"""An AI employee at work (NG-1304…1307, NG-1311, NG-1312, NG-1317): the engine it works in, what a run of it may do and
for whom, and a person's yes to an action.

Each employee has a workspace of its own under the company's (``.neuronium/staff/<id>``): its memory, skills, runs and
journal are a file of its own, so nothing of one is found by another. What is shared is shared on purpose: the models
of the company's config, the documents its ``reads`` name (looked up through ``company_search``, never copied), the
company's skills it was given. Inside one employee, what a person writes is theirs: a run knows whose it is
(``harness._person``), and notes, episodes, cases and files of somebody else are not there for it.

Every call of a tool passes ``Desk.gate`` before the engine's own permissions: ``access.decide`` with the employee and
the person as they are at that moment, not as they were when the run began. A yes is asked through ``approvals``, a
table every process of the company reads, so the one who may give it can be in another channel than the one who asked.
"""
from __future__ import annotations

import contextlib
import copy
import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping

from .. import prompts
from ..journal import VERDICTS
from ..learn.memory import reward_of
from ..models.router import apart
from ..store import loads
from ..tools.base import No, Tool, ToolCtx, schema
from ..tools.builtin import PEOPLE_DIR, _safe, hide_secrets
from ..tools.mcp import tool_name
from ..tools.policy import MODES, Policy
from ..transcript import CARRIED, sweep
from ..util import canonical_json, clip, new_id, now
from ..workspace import Workspace
from . import words
from .access import ASKER, SAFE, Action, Decision, Employee, Person, decide, limits_of, offered
from .db import private_folder
from .directory import Refused, _age
from .prefs import Preferences
from .staff import KITS, kept_form

if TYPE_CHECKING:  # pragma: no cover
    from ..agent import Result
    from ..engine import Engine

OWN = "own"  # the workspace's own agent, as an employee of whoever may use the workspace itself
WAIT = 1800.0  # seconds an action waits for a person's yes (company.approval_timeout)
POLL = 0.4  # seconds between looks at an approval another process may have answered
ARGS_SHOWN = 1200  # characters of one argument that a person reads before they allow a call
APART = ("channels", "server", "desktop", "plugins", "loop_hooks", "resume", "identity", "company")  # not theirs
ASIDE = "removed-"  # the memory of an employee that was removed: a name no new employee is given


@dataclass
class Work:
    """One run of an employee for a person. ``scope``: whose memory and files it works with: the person's id when they
    write to it alone, the place's when others read along (so nothing private is told in a shared channel)."""

    run_id: str
    employee: str
    person: str
    surface: str = ""
    chat: str = ""
    scope: str = ""
    trial: bool = False
    engine: Any = field(default=None, repr=False)


@dataclass
class Gate:
    """What the tools ask of the company about one call (``tools.base.ToolRegistry.gate``)."""

    verdict: str
    reason: str = "ok"
    by: tuple[str, ...] = ()
    why: str = ""


class Answered(ValueError):
    """An action that no longer waits for an answer. ``row``: how it ended."""

    def __init__(self, row: Mapping[str, Any]) -> None:
        self.row = dict(row)
        super().__init__(f"{row.get('id')} is no longer waiting: {row.get('status')}")


class Yes:
    """The approver of an employee's engine."""

    def __init__(self, desk: "Desk", engine: "Engine") -> None:
        self.desk, self.engine = desk, engine

    def __call__(self, req: dict[str, Any]) -> Any:
        return self.desk.ask_people(self.engine, req)

    @property
    def answers_questions(self) -> bool:
        """Whether a question of the employee's reaches somebody: not where all there is here is a terminal with nobody at
        it (``employee run`` in a script). Regression: a small model asked it for the date, and was told "no answer"."""
        surfaces = self.desk.surfaces
        return not surfaces or any(getattr(s, "answers_questions", True) for s in surfaces)

    def withdraw(self, question_id: str) -> None:
        self.desk.withdraw(question_id)


class Desk(Preferences):
    def _at_work(self) -> None:
        self._engines: dict[str, tuple[str, "Engine"]] = {}
        self._old: list["Engine"] = []  # engines of an earlier version of an employee, closed when their runs end
        self._making = threading.RLock()
        self.live: dict[str, Work] = {}  # the runs going in this process, by the id of each one's root
        self._roots: dict[str, str] = {}
        self._teaching: dict[int, Work] = {}  # an engine that learns from a verdict now → whose verdict it is
        self._asked: dict[str, threading.Event] = {}  # an approval that waits here → set when it is answered here
        self._questions: dict[str, str] = {}  # a run's question → its line in ``approvals``
        self.surfaces: list[Any] = []  # what shows approvals to people in this process (``opened``, ``closed``)
        self.on_engine: list[Callable[[Employee, "Engine"], None]] = []  # what a channel adds to an employee's engine
        # a channel that keeps talk of its own (the own agent's chat in Telegram): it deletes a person's when they ask to be
        # forgotten, and says which runs were theirs and how many files ({"runs": [ids], "files": n})
        self.on_forget: list[Callable[[Person], Mapping[str, Any]]] = []

    # == the engine of an employee =================================================================================
    def own_agent(self) -> Employee:
        """The workspace's own agent as an employee: for whoever may use the workspace itself, with all its tools, in
        the workspace's own permission mode."""
        permissions = self.engine.workspace.config["permissions"]
        mode = permissions.get("mode") or "ask"
        talk = tuple(f"role:{r.name}" for r in self.roles().values() if "workspace" in r.rights)
        return Employee(OWN, tools=("*",), deny=tuple(permissions.get("deny") or ()),
                        mode=mode if mode in MODES else "read-only", no_ask=tuple(permissions.get("allow") or ()),
                        talk=talk, approvers=(ASKER,), learns=True)

    def staffed(self, ref: str) -> Employee:
        """An employee by id or name, the workspace's own agent among them."""
        return self.own_agent() if ref == OWN else self.find_employee(ref)

    def home_of(self, eid: str) -> Path:
        return Path(self.engine.workspace.home) / "staff" / eid

    def engine_of(self, ref: str) -> "Engine":
        """The engine an employee works in: made when it is first needed, and made anew after the employee, or its model
        in the config, changed."""
        if ref == OWN:
            return self.engine
        e = self.find_employee(ref)
        shape = canonical_json([e.version, self.presets().get(e.model) if e.model else None])
        with self._making:
            held = self._engines.get(e.id)
            if held is not None and held[0] == shape:
                return held[1]
            engine = self._make(e)
            if held is not None:
                self._old.append(held[1])
            self._engines[e.id] = (shape, engine)
            self._close_old()
            return engine

    def equip(self, add: Callable[[Employee, "Engine"], None]) -> None:
        """What a channel adds to an employee's engine: to each that is open now, and to each that is made later."""
        with self._making:
            self.on_engine.append(add)
            for eid, (_, engine) in self._engines.items():
                add(self.find_employee(eid), engine)

    def _close_old(self) -> None:
        busy = {id(w.engine) for w in self.live.values()}
        for engine in [x for x in self._old if id(x) not in busy]:
            self._old.remove(engine)
            engine.close()

    def _make(self, e: Employee) -> "Engine":
        from ..engine import Engine

        main = self.engine
        folder = self.folder_of(e)
        folder.mkdir(parents=True, exist_ok=True)
        private_folder(self.home_of(e.id).parent)
        cfg = self._config(e)
        ws = Workspace(self.home_of(e.id), folder, config=cfg, env=main.workspace.env)
        # an override in the environment (NEURONIUM_MODEL…) is for the workspace's own agent; it is in ``cfg`` already
        # where this employee has the workspace's model
        ws.config["model"], ws.config["permissions"] = copy.deepcopy(cfg["model"]), copy.deepcopy(cfg["permissions"])
        engine = Engine(workspace=ws, model=main.router.override, models=main.router.fixed)
        engine.loop_hooks = main.loop_hooks  # the workspace's subscriptions watch an employee's tools too
        # connections are the workspace's: a right to sign in that a service changes is kept where everybody reads it
        engine.connections.share(main.connections)
        # the company's rules decide each call (the gate); the policy keeps what the workspace itself forbids
        engine.tools.policy = Policy("read-only" if cfg["permissions"]["mode"] == "read-only" else "auto", (),
                                     cfg["permissions"]["deny"])
        engine.tools.gate = lambda tool, args, ctx: self.gate(engine, tool, args, ctx)
        engine.approver = Yes(self, engine)
        if any(r != "records" for r in e.reads) and offered(e, "company_search"):
            engine.tools.add(self._company_search(e.id))
        for name in KITS["records"] if "records" in e.reads else ():  # the company's typed records, to read
            engine.tools.add(main.tools.get(name))
        self._give_skills(e, engine)
        for add in self.on_engine:
            add(e, engine)
        return engine

    def _config(self, e: Employee) -> dict[str, Any]:
        """The workspace's config as an employee has it: its model, its own tools' servers and APIs, no plug-ins, no
        desktop, no channels, no instructions files of a project that is not its own."""
        main = self.engine.workspace.config
        cfg: dict[str, Any] = copy.deepcopy({k: v for k, v in main.items() if k not in APART})
        cfg["harness"] = {**cfg.get("harness", {}), "instructions": []}
        if e.model:
            cfg["models"] = {**cfg.get("models", {}), **self.presets()}
            chosen, harness, roles = apart(cfg["models"].get(e.model, {"provider": "offline"}))
            base = cfg.get("model") or {}
            same = str(chosen.get("provider") or base.get("provider") or "") == str(base.get("provider") or "")
            cfg["model"] = {**base, **chosen} if same else chosen
            cfg["roles"] = {r: v for r, v in (cfg.get("roles") or {}).items()  # a role on another model is not its own
                            if isinstance(v, dict) and not {"provider", "name", "base_url", "api_key_env"} & set(v)}
            cfg["roles"].update(roles)  # (unless the model's own entry says so)
            cfg["harness"] = {**cfg["harness"], **harness, "instructions": []}
        permissions = main.get("permissions") or {}
        cfg["permissions"] = {"mode": "read-only" if permissions.get("mode") == "read-only" else "auto", "allow": [],
                              "deny": [*(permissions.get("deny") or []), *e.deny]}
        cfg["mcp_servers"] = {n: v for n, v in (cfg.get("mcp_servers") or {}).items()
                              if _wants(e, tool_name(n, ""))}
        cfg["apis"] = {n: v for n, v in (cfg.get("apis") or {}).items() if offered(e, f"api__{n}"[:64])}
        if not any(offered(e, t) for t in ("claude_code", "codex")):
            cfg["agents"] = {}
        cfg["learn"] = {**(cfg.get("learn") or {}), "auto_skills": e.learns and bool((cfg.get("learn") or {}).get(
            "auto_skills", True)), "on_feedback": "manual", "explore": False}
        cfg["identity"] = {"person": f"employee:{e.id}", "team": "", "company": (main.get("identity") or {}).get(
            "company") or ""}
        return cfg

    def presets(self) -> dict[str, dict[str, Any]]:
        """The config's ``models``: as they were read when this process began, with what was added to the file since
        (``neuronium employee model`` in a terminal, while the bot runs)."""
        known = self.engine.router.presets()
        path = Path(self.engine.workspace.home) / "config.json"
        try:
            saved = json.loads(path.read_text(encoding="utf-8")).get("models") or {}
        except (OSError, ValueError, AttributeError):
            saved = {}
        return {**known, **{k: dict(v) for k, v in saved.items() if isinstance(v, Mapping)}}

    def _company_search(self, eid: str) -> Tool:
        """The documents shared with an employee on purpose. It is asked for them by what they are, so it answers with
        passages of documents only: never a note, an episode or a file of another employee."""
        def run(args: dict[str, Any], t: ToolCtx) -> str:
            e, k = self.employee(eid), max(1, min(int(args.get("k") or 6), 20))
            hits: list[dict[str, Any]] = []
            for source in e.reads if e is not None else ():
                kind, _, value = source.partition(":")
                if kind == "records":
                    continue
                there = self.engine if kind == "company" else self.engine_of(value) if self.employee(value) else None
                if there is not None and there.has_memory():
                    hits += [{**h, "from": source} for h in there.search.hybrid(
                        str(args["query"]), k=k, types=("chunk",), within=value or None if kind == "company" else None)]
            hits = sorted(hits, key=lambda h: -float(h.get("score") or 0))[:k]
            t.found += [h.get("source") for h in hits]
            return "\n\n".join(f"[{i + 1}] ({h.get('source') or h['type']}) {clip(h['text'], 900)}"
                               for i, h in enumerate(hits)) or "nothing found in the company's documents"
        return Tool("company_search", "Search the company's documents that this employee may read; returns numbered "
                                      "passages with where each is from.",
                    schema({"query": "string", "k": "integer"}, ["query"]), run, "read", source="company")

    def _give_skills(self, e: Employee, engine: "Engine") -> None:
        """The company's skills an employee was given, as copies of its own: the method alone, without the tasks it was
        learned from (they are somebody's words)."""
        for name in e.skills:
            skill = self.engine.skills.get(name)
            if skill is None or skill.status == "retired":
                continue
            source = f"company:{skill.name}@{skill.version}"
            have = engine.skills.get(skill.name)
            if have is not None and (have.source == source or not have.source.startswith("company:")):
                continue
            kept = {k: v for k, v in skill.stats.items() if k in ("acceptance", "io")}
            engine.skills.add(skill.name, copy.deepcopy(skill.graph), description=skill.description,
                              doc=skill.doc if not skill.stats.get("examples") else "", status=skill.status,
                              source=source, meta={**kept, "examples": []})

    @staticmethod
    def _skills_off(e: Employee, engine: "Engine") -> list[str]:
        return [s.name for s in engine.skills.list() if s.source.startswith("company:") and s.name not in e.skills]

    # == a run ========================================================================================================
    def today(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    def used_today(self, pid: str, but: str = "") -> dict[str, int]:
        """What a person used since midnight, by this computer's clock: runs (without the run ``but``), and tokens
        (those of the runs going too)."""
        for work in [w for w in self.live.values() if w.person == pid]:
            self._count(work)
        row = self.db.one("SELECT COALESCE(SUM(kind='run' AND run_id != ?), 0) AS runs, COALESCE(SUM(tokens), 0) AS "
                          "tokens FROM work WHERE person=? AND day=?", [but, pid, self.today()]) or {}
        return {"runs": int(row.get("runs") or 0), "tokens": int(row.get("tokens") or 0)}

    def _count(self, work: Work) -> None:
        row = work.engine.store.one("SELECT COALESCE(SUM(tokens), 0) AS n FROM runs WHERE root_id=? OR id=?",
                                    [work.run_id, work.run_id])
        self.db.execute("UPDATE work SET tokens=? WHERE run_id=?", [int((row or {}).get("n") or 0), work.run_id])

    def count_tokens(self, who: Person, run_id: str, tokens: int) -> None:
        self.db.insert("work", {"run_id": run_id, "kind": "small", "employee": "", "person": who.id, "surface": "",
                                "chat": "", "scope": "", "day": self.today(), "started": now(), "ended": now(),
                                "status": "ok", "tokens": int(tokens)}, replace=True)

    def open_to(self, who: Person | None) -> list[Employee]:
        """The employees a person may talk to, those switched on."""
        roles = self.roles()
        return [e for e in self.employees() if decide(who, e, Action("talk"), roles=roles).ok]

    def would(self, who: Person | None, ref: str, tool: str = "", args: Mapping[str, Any] | None = None) -> Decision:
        """What would be decided if ``who`` gave this employee a task now, or if it called ``tool`` for them. It does
        nothing and leaves no line in the record: whoever manages access can look before somebody meets a no."""
        e = self.staffed(ref)
        used = self.used_today(who.id) if who is not None else {}
        d = decide(who, e, Action("run"), roles=self.roles(), used=used)
        if not d.ok or not tool:
            return d
        found = self.engine_of(e.id).tools.get(tool)
        if found is None:
            return Decision("deny", "tool_not_given", detail=tool)
        risk = found.risk_of(dict(args or {}))
        return decide(who, e, Action("tool", tool, risk, dict(args or {}), who.id if who else ""), roles=self.roles(),
                      used=used, people=self.who_may_allow())

    def begin(self, who: Person | None, ref: str, *, surface: str = "", chat: str = "", scope: str = "",
              run_id: str = "", trial: bool = False) -> Work:
        """Lets a run start, or raises ``Refused``: whether this person may give this employee a task now. The run is
        counted at once, so two messages of one moment cannot both be the last of the day (a run that goes on after a
        stop, by its ``run_id``, is not counted twice). An employee that is not open to somebody is, for them, not
        there."""
        try:
            e = self.staffed(ref)
        except KeyError:
            self.refuse(who, "run", Decision("deny", "no_employee"), surface=surface, target=str(ref)[:80])
            raise  # pragma: no cover - ``refuse`` raises
        used = self.used_today(who.id, run_id) if who is not None else {}
        d = decide(who, e, Action("run"), roles=self.roles(), used=used)
        if not d.ok:
            try:
                self.refuse(who, "run", d, surface=surface, target=e.id)
            except Refused:
                if d.reason == "not_open" and not self.may(who, "employees"):
                    raise Refused(Decision("deny", "no_employee"), "run") from None
                raise
        assert who is not None
        if e.model and e.model not in self.presets():  # never another model in silence
            raise ValueError(f"{e.name or e.id} works on the model {e.model!r}, which is not in the config's \"models\"")
        work = Work(run_id or new_id("run"), e.id, who.id, surface, chat, scope or who.id, trial, self.engine_of(e.id))
        limit = limits_of(who, self.roles().get(who.role)).get("runs_per_day", 0)
        taken = self.db.execute(
            "INSERT OR REPLACE INTO work (run_id, kind, employee, person, surface, chat, scope, day, started, status, "
            "tokens) SELECT ?,?,?,?,?,?,?,?,?,'running',0 WHERE ?=0 OR (SELECT COUNT(*) FROM work WHERE person=? AND "
            "day=? AND kind='run' AND run_id != ?) < ?",
            [work.run_id, "trial" if trial else "run", e.id, who.id, surface, chat, work.scope, self.today(), now(),
             limit, who.id, self.today(), work.run_id, limit])
        if taken.rowcount != 1:
            self.refuse(who, "run", Decision("deny", "limit_runs", detail=str(limit)), surface=surface, target=e.id)
        self.live[work.run_id] = work
        return work

    def carry_out(self, work: Work, task: str, *, harness: Mapping[str, Any] | None = None, resume: bool = False,
                  added: Iterable[str] = (), prepare: Callable[[], Mapping[str, Any]] | None = None, **given: Any
                  ) -> "Result":
        """The run ``begin`` let start, to its end. ``given``: what ``Engine.run`` takes (``context``, ``mode``,
        ``skill``…), and ``prepare`` gives more of it once the run is under way (a conversation summed up, a file
        fetched); ``harness``: private keys a channel adds; ``resume``: goes on with a stopped run of the same id."""
        engine = work.engine
        try:
            who, e = self.resolve(work.person), self.staffed(work.employee)
            if who is None:  # gone between the two
                raise Refused(Decision("deny", "unknown"), "run")
            settings = self.harness_for(work, who, e, harness)
            if resume:
                self._freshen(engine, work.run_id, settings)
                go = engine.continuation(work.run_id)
                for said in added:
                    engine.steer(work.run_id, str(said))
                return go()
            return engine.run(task, run_id=work.run_id, harness=settings, **given, **(prepare() if prepare else {}))
        finally:
            self._count(work)
            run = engine.runs.get(work.run_id) or {}
            self.db.update("work", {"run_id": work.run_id}, {"ended": now(), "status": run.get("status") or "failed"})
            with self._making:
                self.live.pop(work.run_id, None)
                for rid in [r for r, root in self._roots.items() if root == work.run_id]:
                    del self._roots[rid]
                self._close_old()

    def _freshen(self, engine: "Engine", run_id: str, settings: Mapping[str, Any]) -> None:
        """A stopped run goes on as things are now: what its person prefers, what the employee may use, what is left of
        the day; and what it asked before the stop is asked anew."""
        run = engine.runs.get(run_id)
        if run is None:
            return
        carried = loads(run.get("carried"), {}) or {}
        # what it spent before its process died is counted as it goes on (``Engine.spent``), and is in the day's sum too
        spent = engine.spent(run_id)["tokens"] if run["status"] in ("running", "interrupted") else 0
        cap = settings["max_total_tokens"]
        engine.runs.set(run_id, carried={**carried, **{k: v for k, v in settings.items() if k in CARRIED}},
                        harness={**(run.get("harness") or {}), "max_total_tokens": cap + int(spent) if cap else cap})
        self.db.execute("UPDATE approvals SET status='withdrawn', answered=? WHERE run_id=? AND status='waiting'",
                        [now(), run_id])

    def run(self, who: Person | None, ref: str, task: str, *, surface: str = "", chat: str = "", scope: str = "",
            run_id: str = "", **given: Any) -> "Result":
        """A task given to an employee by a person: ``begin`` and ``carry_out``."""
        if not str(task or "").strip():
            raise ValueError("an empty task")
        return self.carry_out(self.begin(who, ref, surface=surface, chat=chat, scope=scope, run_id=run_id), task,
                              **given)

    def harness_for(self, work: Work, who: Person, e: Employee, more: Mapping[str, Any] | None = None
                    ) -> dict[str, Any]:
        """What makes a run this employee's, for this person: who it is, what it may use, whose memory it sees, how the
        person likes answers, and what is left of their day."""
        engine, role = work.engine, self.roles().get(who.role)
        out: dict[str, Any] = {k: v for k, v in dict(more or {}).items() if k.startswith("_")}
        out["_preferences"] = self.wishes(who)
        limit = limits_of(who, role).get("tokens_per_day", 0)
        left = max(1, limit - self.used_today(who.id)["tokens"]) if limit else 0
        cap = int(engine.workspace.config["harness"].get("max_total_tokens") or 0)  # the workspace's own, for any run
        # (always said, so no variant of the harness is tried on an employee: ``Engine.run``)
        out["max_total_tokens"] = min(left or cap, cap or left)
        if e.id == OWN:
            return out
        teaches = e.learns and role is not None and "teach" in role.rights
        # (one whose risk is by its arguments is judged at each call, and so are the hundreds of an app's: ``gate``)
        off = [t.name for t in engine.tools.list() if t.source != "app" and (
               not offered(e, t.name) or (e.mode == "read-only" and t.risk not in SAFE and t.risk_for is None)
               or (t.name == "skill_propose" and not teaches))]
        out.update({"_person": work.scope, "_learns": teaches, "_permission_mode": e.mode,
                    "_instructions": prompts.employee(e.name, e.does, e.instructions),
                    "_tools_off": sorted({*off, *(out.get("_tools_off") or ())}),
                    "_skills_off": self._skills_off(e, engine),
                    "_sites": [p.partition(":")[2] for p in e.tools if p.startswith("http_get:")]})
        if work.trial:  # a comparison of models: nothing is done, nobody is asked, nothing is learned
            out.update({"_shadow": True, "_learns": False})
        return out

    def cancel(self, who: Person, run_id: str, *, surface: str = "") -> bool:
        """Stops a run going in this process: its own person may, and whoever sees everybody's work."""
        work = self.live.get(run_id)
        if work is None:
            return False
        if work.person != who.id:
            self.check(who, Action("runs"), surface=surface, target=f"run:{run_id}")
        return work.engine.cancel(run_id, "stopped by a person")

    # == may this call go ahead =========================================================================================
    def root_of(self, engine: "Engine", run_id: str | None) -> str:
        if not run_id:
            return ""
        if run_id in self.live:
            return run_id
        if run_id not in self._roots:
            self._roots[run_id] = str((engine.runs.get(run_id) or {}).get("root_id") or run_id)
        return self._roots[run_id]

    def gate(self, engine: "Engine", tool: Tool, args: Mapping[str, Any], ctx: Any) -> Gate | None:
        """The company's word on one call (NG-1312): who asked and what the employee is are read now, so a right that was
        taken away, or an employee that was switched off, counts from the next call on. A run no person began does
        nothing in an employee's engine (what it tries while it learns from a verdict only reads); in the workspace's
        own it is not the company's to judge (None)."""
        work = self.live.get(self.root_of(engine, getattr(ctx, "run_id", None)))
        if work is None and engine is self.engine:
            return None
        if work is None:
            work = self._teaching.get(id(engine)) if tool.risk_of(args) in SAFE else None
            if work is None:
                return Gate("deny", "unknown", why="nobody asked for this run")
        d = self.judge(work, tool, args)
        if not d.ok and d.verdict == "deny" and not work.trial:
            self.record(self.resolve(work.person), "tool", work.employee, surface=work.surface, verdict="deny",
                        reason=d.reason, data={"tool": tool.name, "about": d.detail})
        return Gate(d.verdict, d.reason, d.by, words.reason("en", d))

    def judge(self, work: Work, tool: Tool, args: Mapping[str, Any]) -> Decision:
        who = self.resolve(work.person)
        e = self.own_agent() if work.employee == OWN else self.employee(work.employee)
        roles = self.roles()
        role = roles.get(who.role) if who is not None else None
        if tool.name == "skill_propose" and e is not None and e.id != OWN and \
                not (e.learns and role is not None and "teach" in role.rights):
            return Decision("deny", "no_right", detail="teach")  # a skill is for everybody who asks this employee
        limited = who is not None and limits_of(who, role).get("tokens_per_day", 0)
        used = self.used_today(who.id) if who is not None and limited else {}
        risk = tool.risk_of(dict(args))
        d = decide(who, e, Action("tool", tool.name, risk, dict(args), work.person), roles=roles, used=used,
                   people=self.who_may_allow() if risk not in SAFE else ())
        budget = work.engine.live.get(work.run_id)
        if limited and budget is not None:  # another run of the same person may have spent since this one began
            budget.max_tokens = budget.tokens + max(1, limited - used["tokens"])
        return d

    def who_may_allow(self) -> list[Person]:
        """Everybody an action could be asked of: the people, and whoever sits at the workspace's computer."""
        return [*self.everyone(), Person(self.local, "owner")]

    # == a person's yes =================================================================================================
    @property
    def settings(self) -> dict[str, Any]:
        """The config's ``company`` section."""
        value = self.engine.workspace.config.get("company")
        return dict(value) if isinstance(value, Mapping) else {}

    def ask_people(self, engine: "Engine", req: Mapping[str, Any]) -> Any:
        """The approver: an action that needs a yes, or a question of the run to its person, waits as a line of
        ``approvals`` until somebody who may answers it, its time ends, or the run is stopped. The time waited is not
        the run's."""
        root = self.root_of(engine, str(req.get("run_id") or ""))
        work = self.live.get(root)
        question = req.get("kind") == "question"
        if work is None or work.trial:
            return None if question else False
        wait = float(self.settings.get("approval_timeout") or WAIT)
        env = self.engine.workspace.env
        aid = new_id("ask")
        row = {"id": aid, "kind": "question" if question else "tool", "employee": work.employee, "run_id": root,
               "tool": str(req.get("tool") or ""), "risk": str(req.get("risk") or ""),
               "args": {k: hide_secrets(_shown(v), env) for k, v in dict(req.get("args") or {}).items()},
               "prompt": hide_secrets(clip(str(req.get("prompt") or ""), 4000), env),
               "options": [str(o) for o in req.get("options") or []], "asker": work.person,
               "approvers": [work.person] if question else list(req.get("by") or [work.person]),
               "surface": work.surface, "chat": work.chat, "status": "waiting", "created": now(),
               "expires": self.clock() + wait}
        done = self._asked[aid] = threading.Event()
        self.db.insert("approvals", row)
        qid = str(req.get("question_id") or "")
        if qid:
            self._questions[qid] = aid
        engine.events.emit(root, "approval.request", req.get("node"), id=aid, kind=row["kind"], tool=row["tool"] or None,
                           risk=row["risk"] or None, prompt=row["prompt"] or None, by=row["approvers"])
        self._show("opened", row)
        began = time.monotonic()
        budget = engine.live.get(root)
        try:
            while True:
                done.wait(POLL)
                row = self.approval(aid) or {**row, "status": "gone"}
                if row["status"] != "waiting":
                    break
                if budget is not None and budget.stopped.is_set():
                    self._end(aid, "withdrawn")
                elif self.clock() >= float(row["expires"]):
                    self._end(aid, "expired")
        finally:
            self._asked.pop(aid, None)
            self._questions.pop(qid, None)
            if budget is not None:
                budget.give_back(time.monotonic() - began)
        self._show("closed", row)
        if row["status"] == "expired":
            engine.events.emit(root, "approval.expired", req.get("node"), id=aid)
        if question:
            return row.get("answer") if row["status"] == "answered" else None
        how = str(row["status"])
        if how == "allowed":  # it may have waited long: who asked, and what the employee is, are looked at once more
            tool = engine.tools.get(str(req.get("tool") or ""))
            if tool is not None and self.judge(work, tool, dict(req.get("args") or {})).verdict != "deny":
                return True
        return No(prompts.not_allowed(how, work.person not in row["approvers"]))

    def _show(self, what: str, row: dict[str, Any]) -> None:
        for surface in list(self.surfaces):
            try:
                getattr(surface, what)(row)
            except Exception as exc:  # noqa: BLE001 - one channel that cannot show it does not stop the others
                self.engine.events.emit(None, "company.error", where=f"approval.{what}",
                                        error=clip(f"{type(exc).__name__}: {exc}", 200))

    def _end(self, aid: str, status: str) -> None:
        self.db.execute("UPDATE approvals SET status=?, answered=? WHERE id=? AND status='waiting'",
                        [status, now(), aid])

    def withdraw(self, question_id: str) -> None:
        aid = self._questions.get(question_id)
        if aid:
            self._end(aid, "withdrawn")

    def approval(self, aid: str) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM approvals WHERE id=?", [str(aid or "")])
        return _approval(row) if row else None

    def approvals(self, who: Person | None = None, *, waiting: bool = True, limit: int = 100) -> list[dict[str, Any]]:
        """What waits for a word; with ``who``, only what they may answer or asked for. What a run of another process
        asked waits only while that process is there."""
        def read() -> list[dict[str, Any]]:
            return [_approval(r) for r in self.db.query(
                "SELECT * FROM approvals" + (" WHERE status='waiting' AND expires > ?" if waiting else " WHERE 0 <= ?")
                + " ORDER BY created DESC, rowid DESC LIMIT ?", [self.clock() if waiting else 0, int(limit)])][::-1]

        rows = read()
        elsewhere = {r["run_id"] for r in rows if r["status"] == "waiting" and r["run_id"] not in self.live}
        if elsewhere and self.settle(elsewhere):
            rows = read()
        return rows if who is None else [r for r in rows if who.id == r["asker"] or self.may_answer(who, r)]

    def may_answer(self, who: Person | None, row: Mapping[str, Any]) -> bool:
        return self._may_answer(who, row).ok

    def _may_answer(self, who: Person | None, row: Mapping[str, Any]) -> Decision:
        if row["kind"] == "question":  # it was asked of one person
            return Decision("allow") if who is not None and who.active and who.id == row["asker"] else \
                Decision("deny", "not_approver")
        e = self.own_agent() if row["employee"] == OWN else self.employee(row["employee"])
        return decide(who, e, Action("approve", row["tool"], row["risk"], asker=row["asker"]), roles=self.roles())

    def answer(self, who: Person, aid: str, *, yes: bool | None = None, text: str | None = None, surface: str = ""
               ) -> dict[str, Any]:
        """A person's answer to what waits: yes or no to an action, words to a question. Once: ``Answered`` when
        somebody was first, or it is too late; ``Refused`` for one who may not."""
        row = self.approval(aid)
        if row is None:
            raise KeyError(f"nothing {aid!r} waits for an answer")
        d = self._may_answer(who, row)
        if not d.ok:
            self.refuse(who, "approve", d, surface=surface, target=row["employee"], data={"tool": row["tool"]})
        if row["status"] == "waiting" and self.clock() >= float(row["expires"]):
            self._end(aid, "expired")
        elif row["status"] == "waiting" and row["run_id"] not in self.live:
            self.settle([row["run_id"]])  # a yes to a run whose process died would be written down and do nothing
        if row["kind"] == "question":
            text = " ".join(str(text or "").split())
            if not text:
                raise ValueError("an answer in words")
            status = "answered"
        else:
            if not isinstance(yes, bool):
                raise ValueError("yes or no")
            status = "allowed" if yes else "denied"
        took = self.db.execute("UPDATE approvals SET status=?, answer=?, answered_by=?, answered_on=?, answered=? WHERE "
                               "id=? AND status='waiting'",
                               [status, text if row["kind"] == "question" else None, who.id, surface, now(), aid])
        row = self.approval(aid) or row
        if took.rowcount != 1:
            raise Answered(row)
        if aid in self._asked:
            self._asked[aid].set()
        if row["kind"] == "tool":
            self.record(who, "approval.yes" if yes else "approval.no", row["employee"], surface=surface,
                        data={"tool": row["tool"], "run": row["run_id"], "asker": row["asker"]})
            engine = self.engine_of(row["employee"]) if row["employee"] == OWN or self.employee(row["employee"]) \
                else self.engine
            engine.journal.write("approve" if yes else "reject", "run", row["run_id"], run_id=row["run_id"],
                                 actor={"kind": "person", "id": who.id}, scope={"level": "personal", "id": who.id},
                                 data={"tool": row["tool"], "risk": row["risk"], "approval": aid,
                                       "asked_by": row["asker"], "surface": surface})
        return row

    def settle(self, runs: Iterable[str] | None = None) -> list[str]:
        """A run whose process died is over (``transcript.sweep`` knows by its owner), and what it had asked is taken
        back, so nobody allows an action that no longer waits: all of them when a server or a bot starts, ``runs`` alone
        when somebody looks at what they ask, or answers it. A run another living process works on is left alone.
        Returns the ids of those that ended this way.
        Regression: a run stopped by closing its terminal went on asking for half an hour in ``neuronium approvals``, and
        a yes to it was taken, written down and led to nothing."""
        ended, only = [], None if runs is None else {str(r) for r in runs}
        for row in self.db.query("SELECT * FROM work WHERE status='running'"):
            run_id, eid = str(row["run_id"]), str(row["employee"])
            if run_id in self.live or (only is not None and run_id not in only):
                continue
            engine = self.engine_of(eid) if eid == OWN or self.employee(eid) is not None else None
            if engine is not None:
                sweep(engine.store, engine.events, engine.live)
            run = engine.runs.get(run_id) if engine is not None else None
            if (run or {}).get("status") == "running" or (run is None and engine is not None
                                                          and _age(str(row["started"]), now()) < 3600):
                continue
            self.db.execute("UPDATE work SET status=?, ended=? WHERE run_id=? AND status='running'",
                            [(run or {}).get("status") or "interrupted", now(), run_id])
            self.db.execute("UPDATE approvals SET status='withdrawn', answered=? WHERE run_id=? AND status='waiting'",
                            [now(), run_id])
            ended.append(run_id)
        return ended

    # == what an employee knows =========================================================================================
    def read_documents(self, who: Person, ref: str, paths: Iterable[Path] = (), *, text: str | None = None,
                       title: str = "", surface: str = "") -> dict[str, Any]:
        """Puts documents into an employee's memory, where whoever asks it finds them (so it takes ``teach``): a text,
        files or folders, or its own folder when nothing is named. What people sent it is theirs and is never among them;
        a file from outside its folder is the workspace's to give."""
        e = self.find_employee(ref)
        self.check(who, Action("teach"), surface=surface, target=e.id)
        engine, folder = self.engine_of(e.id), self.folder_of(e).resolve()
        out: dict[str, Any] = {"employee": e.id, "files": 0, "unchanged": 0, "chunks": 0, "skipped": []}
        if text is not None:
            if not str(text).strip():
                raise ValueError("an empty text")
            title = clip(" ".join(str(title or "").split()), 120)
            report = engine.ingest(text=str(text), source=title or f"text:{new_id('doc')}", title=title or None)
            out.update({"files": int(not report.get("unchanged")), "unchanged": int(bool(report.get("unchanged"))),
                        "chunks": int(report.get("chunks") or 0)})
        else:
            for path in [Path(p).resolve() for p in paths] or [folder]:
                if not path.exists():
                    raise FileNotFoundError(f"no file or folder {path.name!r}")
                if path != folder and folder not in path.parents:
                    self.check(who, Action("workspace"), surface=surface, target=e.id, data={"for": "a file"})

                def leave_out(file: Path, root: Path = path) -> bool:
                    real, sent = file.resolve(), folder / PEOPLE_DIR
                    return sent in real.parents or (real != root and root not in real.parents)  # a link that leads out
                report = engine.ingest(path, leave_out=leave_out)
                for key in ("files", "unchanged", "chunks"):
                    out[key] += int(report.get(key) or 0)
                out["skipped"] += report.get("skipped") or []
        self.record(who, "employee.read", e.id, surface=surface, data={"files": out["files"]})
        return out

    # == a verdict on an answer =========================================================================================
    def work_of(self, run_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM work WHERE run_id=? AND kind != 'small'", [str(run_id or "")])

    def works(self, *, employee: str = "", person: str = "", limit: int = 50) -> list[dict[str, Any]]:
        """Runs of the employees, the newest first."""
        where, params = ["kind='run'"], []
        for column, value in (("employee", employee), ("person", person)):
            if value:
                where.append(f"{column}=?")
                params.append(value)
        return self.db.query(f"SELECT * FROM work WHERE {' AND '.join(where)} ORDER BY started DESC, rowid DESC LIMIT ?",
                             [*params, max(1, int(limit))])

    def their_run(self, who: Person, run_id: str, *, surface: str = "") -> dict[str, Any]:
        """The line of a run that ``who`` may look at: one they asked for, or any, with the right to see all."""
        work = self.work_of(run_id)
        if work is None or (work["person"] != who.id and not self.may(who, "runs")):
            raise KeyError(f"no run {run_id!r}")
        if work["person"] != who.id:
            self.record(who, "run.read", f"run:{run_id}", surface=surface, data={"employee": work["employee"]})
        return work

    def rate(self, who: Person, run_id: str, rating: Any, *, comment: str = "", correction: str = "",
             surface: str = "", language: str = "en") -> dict[str, Any]:
        """A person's verdict on an answer they got (👍, 👎 and why, how it should have been; ``rating``: ``+``, ``-``,
        -1…1 or 1…5). It is theirs in the journal. It teaches the employee for everybody only when the employee learns
        and the person may teach it; what it says of the form of answers is a remark for their own preferences:
        ``proposal`` is what it led to."""
        bad = reward_of(rating) < 0.5  # (a rating it cannot read is said before anything is stored)
        work = self.their_run(who, run_id, surface=surface)
        engine = self.engine_of(work["employee"])
        e = self.staffed(work["employee"])
        teaches = e.learns and self.may(who, "teach")
        with self._learning(engine, Work(run_id, e.id, who.id, surface, scope=str(work["scope"] or who.id), trial=True,
                                         engine=engine)):
            out = engine.feedback(run_id, rating, comment=comment, correction=correction, source=surface or "company",
                                  learn=teaches if e.id != OWN else None, actor=who.id)
        remark = comment or (f"The answer as it should have been: {correction}" if correction else "")
        proposal = self.corrected(engine, who, remark, employee=e.id, run_id=run_id, language=language) \
            if remark and bad else None
        return {**out, "proposal": proposal}

    @contextlib.contextmanager
    def _learning(self, engine: "Engine", work: Work) -> Iterator[None]:
        self._teaching[id(engine)] = work
        try:
            yield
        finally:
            if self._teaching.get(id(engine)) is work:
                del self._teaching[id(engine)]

    # == leaving ==========================================================================================================
    def remove_employee(self, who: Person, ref: str, *, purge: bool = False, surface: str = "") -> Employee:
        """Removes an employee. Its memory is put aside under a name nobody is given again, so a new employee of the same
        id does not wake up with it; ``purge`` deletes it, with the files people sent. Its folder is the company's."""
        e = self.find_employee(ref)
        self.check(who, Action("employees"), surface=surface, target=e.id)
        self.db.execute("DELETE FROM employees WHERE id=?", [e.id])
        with self._making:
            held = self._engines.pop(e.id, None)
            for work in [w for w in self.live.values() if w.employee == e.id]:
                work.engine.cancel(work.run_id, "the employee was removed")
            if held is not None:
                self._old.append(held[1])
            self._close_old()
        for other in self.employees():
            if f"employee:{e.id}" in other.reads:
                self.db.execute("UPDATE employees SET data=?, version=version+1, updated=? WHERE id=?", [
                    json.dumps({**kept_form(other), "reads": [r for r in other.reads if r != f"employee:{e.id}"]},
                               ensure_ascii=False), now(), other.id])
        home, sent = self.home_of(e.id), self.folder_of(e) / PEOPLE_DIR
        if purge:
            shutil.rmtree(home, ignore_errors=True)
            shutil.rmtree(sent, ignore_errors=True)
        elif home.is_dir():
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock()))
            aside = home.with_name(f"{ASIDE}{e.id}-{stamp}-{new_id('x')[2:6]}")
            home.rename(aside)
            if sent.is_dir():  # what people sent it goes with its memory: it is theirs, not the company's
                shutil.move(str(sent), str(aside / PEOPLE_DIR))
        self.db.execute("DELETE FROM turns WHERE employee=?", [e.id])
        self.record(who, "employee.removed", e.id, surface=surface, data={"purged": purge})
        return e

    def forget(self, who: Person, ref: str = "", *, surface: str = "") -> dict[str, int]:
        """"Forget me" (NG-1345): what is kept of a person's words goes: their preferences and remarks, their
        conversations, and in every employee (removed ones too) their runs, notes, cases and the files they sent. What
        stays is who did what, under their opaque id: the record of access, and the decisions of the journal without their
        words. For oneself, or by whoever manages people."""
        person = self.find(ref) if ref and ref != who.id else who
        if person.id != who.id:
            had = self.roles().get(person.role)
            self.check(who, Action("people", gives=had.rights if had else frozenset()), surface=surface,
                       target=person.id)
        out = {"preferences": self.forget_preferences(person, surface=surface), "runs": 0, "files": 0}
        # a program's token keeps the memory of each of its conversations apart, under the token's own id (``serve``)
        scopes = {person.id, *(str(r["scope"]) for r in self.db.query(
            "SELECT DISTINCT scope FROM work WHERE person=? AND substr(scope, 1, ?)=?",
            [person.id, len(person.id) + 1, person.id + "/"]))}
        for work in [w for w in self.live.values() if w.person == person.id]:
            work.engine.cancel(work.run_id, "the person asked to be forgotten")
        runs: dict[str, list[str]] = {}
        for row in self.db.query("SELECT run_id, employee FROM work WHERE person=? AND kind != 'small'", [person.id]):
            runs.setdefault(row["employee"], []).append(row["run_id"])
        for kept in [channel(person) for channel in list(self.on_forget)]:
            runs[OWN] = [*runs.get(OWN, []), *kept.get("runs", ())]
            out["files"] += int(kept.get("files") or 0)
        # the small questions about their wishes were asked of whichever employee was at hand
        small = [r["run_id"] for r in self.db.query("SELECT run_id FROM work WHERE person=? AND kind='small'", [person.id])]
        self._forget_in(self.engine, person.id, scopes, runs.get(OWN, []), small, None, out)
        for e in self.employees():
            if self.home_of(e.id).is_dir():
                self._forget_in(self.engine_of(e.id), person.id, scopes, runs.get(e.id, []), small, self.folder_of(e), out)
        for aside in sorted((Path(self.engine.workspace.home) / "staff").glob(f"{ASIDE}*")):
            with self._put_aside(aside) as engine:
                mine = [r for ids in runs.values() for r in ids if engine.runs.get(r)]
                self._forget_in(engine, person.id, scopes, mine, small, aside, out)
        with self.db.transaction():
            for row in self.db.query("SELECT DISTINCT line, chat FROM inbox WHERE person=? UNION SELECT DISTINCT line, "
                                     "chat FROM turns WHERE person=?", [person.id, person.id]):
                # a summary may hold their words among others', and so may a file or an answer that waits there
                self.db.execute("DELETE FROM talks WHERE line=? AND chat=? AND key NOT IN ('employee', 'thread')",
                                [row["line"], row["chat"]])
            self.db.execute("DELETE FROM outbox WHERE status != 'waiting' AND inbox IN (SELECT id FROM inbox WHERE "
                            "person=?)", [person.id])
            self.db.execute("DELETE FROM turns WHERE person=?", [person.id])
            self.db.execute("DELETE FROM inbox WHERE person=? AND status != 'waiting'", [person.id])
            self.db.execute("DELETE FROM approvals WHERE asker=? AND status != 'waiting'", [person.id])
            self.db.execute("UPDATE work SET chat='' WHERE person=?", [person.id])  # the count of the day stays
        self.record(who, "person.forgotten", person.id, surface=surface, data=out)
        return out

    def _forget_in(self, engine: "Engine", pid: str, scopes: set[str], runs: list[str], small: list[str],
                   folder: Path | None, out: dict[str, int]) -> None:
        """Deletes a person's runs, notes, cases, learned examples of their words and files from one engine's memory.
        ``small``: the questions about their wishes, which count as no run of theirs."""
        for run_id in [*runs, *small]:
            with contextlib.suppress(LookupError, RuntimeError):  # gone already, or it still ends: the next one takes it
                engine.forget(run_id)
                out["runs"] += run_id not in small
        for scope in scopes:
            engine.graph.delete_of(scope)
            engine.store.execute("DELETE FROM cases WHERE person=?", [scope])
            sent = folder / PEOPLE_DIR / _safe(scope) if folder is not None else None
            if sent is not None and sent.is_dir():
                out["files"] += sum(1 for p in sent.rglob("*") if p.is_file())
                shutil.rmtree(sent, ignore_errors=True)
        for run_id in runs:  # a case for the evals, and the proposal of it, hold what they wrote
            engine.store.execute("DELETE FROM proposals WHERE run_id=? AND kind='eval_add'", [run_id])
        engine.evals.forget(runs)
        self._unsay(engine, pid)
        engine.journal.forget(pid, runs)

    @staticmethod
    def _unsay(engine: "Engine", pid: str) -> None:
        """What a person wrote of somebody else's answer (why it was wrong, how it should have been) goes from that run's
        feedback, case and episode; the verdict itself stays."""
        for entry in engine.journal.query(actions=VERDICTS, target_kind="run", actor_id=pid):
            why, right = str(entry.get("reason") or ""), str(entry.get("correction") or "")
            run = engine.runs.get(str(entry.get("run_id") or ""))
            if run is None or not (why or right):
                continue
            engine.store.execute("UPDATE feedback SET comment='', correction='' WHERE run_id=? AND comment=? AND "
                                 "correction=?", [run["id"], why, right])
            said = str((engine.cases.get(run["id"]) or {}).get("said") or "")
            if any(text and text in said for text in (clip(why, 200), clip(right, 300))):
                engine.remember_verdict(run, reward=float(entry.get("rating") or 0.0))

    @contextlib.contextmanager
    def _put_aside(self, home: Path) -> Iterator["Engine"]:
        """The memory of an employee that was removed, opened only to delete from it."""
        from ..engine import Engine

        engine = Engine(workspace=Workspace(home, home, config={"model": {"provider": "offline"}}, env={}))
        try:
            yield engine
        finally:
            engine.close()

    def usage(self, *, days: int = 30) -> list[dict[str, Any]]:
        """Runs and tokens of the last ``days`` days, a line for each employee and person."""
        since = (datetime.now(timezone.utc) - timedelta(days=max(1, int(days)))).strftime("%Y-%m-%d")
        return self.db.query("SELECT employee, person, COALESCE(SUM(kind='run'), 0) AS runs, COALESCE(SUM(tokens), 0) AS "
                             "tokens FROM work WHERE day >= ? GROUP BY employee, person ORDER BY tokens DESC", [since])

    def close(self) -> None:
        with self._making:
            for _, engine in self._engines.values():
                engine.close()
            for engine in self._old:
                engine.close()
            self._engines, self._old = {}, []
        self.db.close()


def _wants(e: Employee, prefix: str) -> bool:
    """Whether an employee has any tool whose name begins with ``prefix`` (an MCP server's: ``mcp__crm__``)."""
    names = [p.partition(":")[0] for p in e.tools]
    return any(n.startswith(prefix) or fnmatch(prefix + "x", n) for n in names)


def _shown(value: Any) -> str:
    """An argument as the person who allows the call reads it: whole when short, else its two ends, saying how much is
    between them, so nobody says yes to something they were not told of."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= ARGS_SHOWN:
        return text
    cut = len(text) - ARGS_SHOWN
    return f"{text[:ARGS_SHOWN * 2 // 3]}\n[… {cut} characters not shown …]\n{text[-ARGS_SHOWN // 3:]}"


def _approval(row: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for key, default in (("args", {}), ("options", []), ("approvers", [])):
        out[key] = loads(out.get(key), default) or default
    return out
