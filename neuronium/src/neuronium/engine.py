"""The engine: one object that owns the two graphs, the agent, the learner, the tools and the trace.

    from neuronium import Engine
    engine = Engine()                                  # the nearest .neuronium/ workspace (or ~/.neuronium)
    result = engine.run("Compare our two pricing pages and draft a summary")
    engine.feedback(result.run_id, "-", comment="Cite the exact prices")   # learning happens here
    engine.ask("Who founded Acme?")                    # agentic GraphRAG over what you ingested
    engine.ingest("docs/")                             # files → documents, chunks, entities

The CLI (``neuronium``), the HTTP API (``neuronium serve``) and the MCP server (``neuronium mcp serve``) are
thin layers over this class; a commercial UI talks to the HTTP API.
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from . import prompts
from ._version import __version__
from .agent.recursive import Agent, Result
from .bench import Bench
from .caller import MAX_INSTRUCTIONS, Call, CallerModel, CallerTools, Exchange, check_model
from .changes import Changes
from .attached import forget_files
from .checklist import Checker, Checklist, better, issues_of, journal_form, meets, regressed, render
from .connections import Connections
from .data import DataGraph, GraphRAG, Ingestor, Search
from .data.graph import TEXT_TYPES
from .data.search import hidden
from .data.passages import Passages, open_passages
from .desktop.adapter import STOP_FILE, desktop_tools
from .events import Budget, BudgetExceeded, Events, Listener, Runs, Unsettled
from .experiments import Experiments
from .journal import Journal
from .learn.evals import Evals
from .learn.harness import Harness
from .learn.learner import Learner
from .learn.memory import Cases, Feedback, Playbook, asked
from .learn.ways import Ways
from .models.base import Model
from .models.embed import build_embedder
from .models.router import Router
from .agent import questions
from .agent.hooks import LoopHooks
from .agent.questions import Asked, Questions
from .plugins import Plugins
from .processes import Processes
from .progress import kept_of
from .security import Security, scan
from .reason.thoughts import Reasoner
from .records import Alarms, Records, RecordsRAG, Schema
from .runctx import CONTEXT_TOKENS, Ctx
from .skills.ir import SkillGraph
from .skills.library import SkillLibrary
from .skills.rag import SkillRAG
from .skills.ops import CodeOps
from .store import Store, loads
from .tools.base import Tool, ToolCtx, ToolError, ToolRegistry, remove_spill, schema
from .tools.builtin import builtin_tools
from .tools.files import file_tools
from .tools.http import http_tool
from .tools.http_api import api_tools
from .tools.agents import agent_tools
from .tools.search import search_tools
from .tools.mcp import McpClient, mcp_loader
from .tools.policy import Policy
from .transcript import ASKED, ResumeRefused, carry, lease_until, owner, owner_alive, sweep
from .util import as_text, clip, head_tail
from .workspace import DIRNAME, Workspace

Approver = Callable[[dict[str, Any]], Any]

# NG-1201: a run that sees its caller's tools only has nothing of the engine's own around it: no folder, no project
# files, no memory, no skills (its caller gives what it should know, with the task)
CALLER_ONLY: dict[str, Any] = {"environment": False, "instructions": [], "changes": False, "use_memory": False}
# what the store keeps of a run, by its id: ``Engine.forget`` deletes it
RUN_TABLES = ("events", "transcript", "tool_calls", "graphs", "op_states", "thoughts", "feedback", "cases", "approvals",
              "run_checks", "arm_pulls", "process_talks")
MEMORY_TOOLS = ["memory_search", "memory_ask", "records_ask", "records_find", "records_get"]


def _moment(ts: Any) -> float | None:
    """The second an event's time names; None for one that cannot be read."""
    try:
        return datetime.fromisoformat(str(ts)).timestamp()
    except ValueError:
        return None


def caller_model(run_id: str) -> str:
    """The name a run's own model goes by in the router while the run lasts."""
    return f"caller:{run_id}"


class Engine:
    def __init__(self, root: str | Path | None = None, *, home: str | Path | None = None,
                 config: dict[str, Any] | None = None, model: Model | None = None,
                 models: Mapping[str, Model] | None = None, approve: Approver | None = None,
                 listeners: tuple[Listener, ...] = (), env: Mapping[str, str] | None = None,
                 db: str | None = None, workspace: Workspace | None = None) -> None:
        if workspace is None:
            if config is not None:
                base = Path(root or ".").expanduser().resolve()
                workspace = Workspace(Path(home) if home else base / DIRNAME, base, config=config, env=env)
            else:
                workspace = Workspace.find(root, home, env=env)
        self.workspace = workspace
        cfg = workspace.config
        self.store = Store(db if db is not None else workspace.db_path)
        self.events = Events(self.store)
        self.runs = Runs(self.store, self.events)
        for listener in listeners:
            self.events.subscribe(listener)
        self.router = Router(cfg, workspace.secret, override=model, roles=models)
        self.embedder = build_embedder(cfg["embeddings"], workspace.secret)
        # the data graph
        self.graph = DataGraph(self.store, self.embedder)
        floor = cfg["embeddings"].get("min_similarity")
        self.search = Search(self.graph, self.embedder, min_similarity=None if floor in (None, "") else float(floor))
        ingest = cfg.get("ingest") or {}
        memory = cfg.get("memory") or {}
        self.rag = GraphRAG(self.graph, self.search, tuple(memory.get("rag_types") or ("chunk", "note")),
                            passage_chars=int(ingest.get("chunk_chars", 1200)) + int(ingest.get("overlap", 150)),
                            links=bool(memory.get("links", True)), link_seeds=int(memory.get("link_seeds", 5)))
        self.ingestor = Ingestor(self.graph, cfg.get("ingest"))
        # typed business records over an ER schema, projected into the data graph
        rec = cfg.get("records") or {}
        self.records = Records(self.store, graph=self.graph)
        try:
            self.records.schema = self._load_schema(rec.get("schema"))
        except ValueError as exc:  # a broken schema leaves the records off, not the engine
            self.records.error = str(exc)
        self.alarms = Alarms(self.store, noisy_at=float(rec.get("noisy_at", 0.7)))
        self.records_rag = RecordsRAG(self)
        # the skill graph and what runs it
        learn = cfg["learn"]
        semantic = None if getattr(self.embedder, "offline", False) else self.embedder
        self.skills = SkillLibrary(self.store, promote_after=int(learn.get("promote_after", 2)),
                                   promote_by=str(learn.get("promote_by", "count")),
                                   promote_target=float(learn.get("promote_target", 0.6)),
                                   retire_after=int(learn.get("retire_after", 3)), embedder=semantic)
        self.skill_rag = SkillRAG(self)  # agentic GraphRAG over the skill graph
        self.ops = CodeOps()
        self.reasoner = Reasoner()
        self.agent = Agent(self)
        # learning
        self.playbook = Playbook(self.store)
        self.cases = Cases(self.store)
        self.feedbacks = Feedback(self.store)
        self.harness = Harness(self.store, explore=bool(learn.get("explore", True)),
                               window=int(learn.get("window", 0) or 0),
                               cost_weight=float(learn.get("cost_weight", 0.0) or 0.0))
        self.evals = Evals(self)
        self.checker = Checker(self)
        self.learner = Learner(self)
        self.ways = Ways(self)  # a finished run's task done again in other ways, the best answer kept
        # the decision journal (every person's verdict, approval and rollback) and the family's plug-ins
        ident = cfg.get("identity") or {}
        self.journal = Journal(self.store, actor={"kind": "person", "id": str(ident.get("person") or "local")},
                               scope={"level": "personal", "id": str(ident.get("person") or "local")})
        self.bench = Bench(self)  # harness variants over a suite, with intervals and a response cache
        self.experiments = Experiments(self)  # slow metrics: a hypothesis, variants, people's verdicts, a decision
        # tools
        perms = cfg["permissions"]
        self.tools = ToolRegistry(Policy(perms.get("mode", "ask"), perms.get("allow", []), perms.get("deny", [])),
                                  root=workspace.project_root)
        # Computer Use: the desktop's operations, only when the config's desktop section is enabled
        desk_cfg = dict(cfg.get("desktop") or {})
        desk_cfg["stop_file"] = desk_cfg.get("stop_file") or str(workspace.home / STOP_FILE)
        self.desktop, desktop_ops = desktop_tools(desk_cfg, identity=cfg.get("identity"))
        self.connections = Connections(workspace)
        for tool in builtin_tools() + file_tools() + [http_tool(self.connections)] + self._engine_tools() + \
                api_tools(cfg.get("apis") or {}, workspace.expand) + search_tools(cfg.get("search") or {}, workspace.secret) + \
                agent_tools(cfg.get("agents") or {}, workspace.secret) + desktop_ops:
            self.tools.add(tool)
        self.tools.add_loader(self._app_tools)
        self.mcp_clients: dict[str, McpClient] = {}
        self.mcp_errors: dict[str, str] = {}
        if cfg.get("mcp_servers"):
            self.tools.add_loader(mcp_loader(cfg["mcp_servers"], workspace.expand, str(workspace.project_root),
                                             on_error=self._mcp_error, clients=self.mcp_clients))
        self.approver = approve
        # subscriptions to the agent's events (NG-101): the config's loop_hooks first, then what code adds
        self.loop_hooks = LoopHooks()
        self.loop_hooks.load(cfg.get("loop_hooks") or [], root=str(workspace.project_root))
        for name, error in self.loop_hooks.errors.items():
            self.events.emit(None, "hook.error", hook=name, point="load", error=error)
        self._passages: Passages | None = None  # plug-ins' own data in the search: opened when one asks for it
        self.plugins = Plugins(self)
        self.security = Security(self)  # injection probes, the integrity scan, the yardstick guard
        self.processes = Processes(self)  # static processes: pinned versions, shadow runs, approval, healing
        self.plugins.static_checks["yardstick"] = self.security.yardstick_check
        self.plugins.checks["security"] = self.security.plugin_check
        self.live: dict[str, Budget] = {}  # root run id → its budget, while it runs (for cancel)
        self.exchanges: dict[str, Exchange] = {}  # root run id → the calls its caller answers (NG-1201), while it runs
        self._memory_version = -1
        self._memory_size = 0

    # == runs ====================================================================================================
    def open_run(self, task: str, *, kind: str = "agent", parent: Ctx | None = None, depth: int | None = None,
                 task_type: str | None = None, skill: str | None = None, harness: dict[str, Any] | None = None,
                 arm: str | None = None, record: bool | None = None, run_id: str | None = None,
                 budget: Budget | None = None, again: Mapping[str, Any] | None = None) -> Ctx:
        """A new run, of the tree of ``parent`` when there is one. ``again``: the row of a sub-run that goes on with its
        parent after a stop (NG-1501), in place of a new one."""
        if parent is not None:
            depth = parent.depth if depth is None else depth
            task_type = task_type or (self.runs.get(parent.run_id) or {}).get("task_type") or "general"
            budget = parent.budget
            record = parent.record if record is None else record
            harness = dict(parent.harness) if harness is None else harness
        else:
            depth = depth or 0
            harness = harness or {}
            h = {**self.workspace.config["harness"], **harness}
            budget = budget or Budget(max_llm_calls=int(h.get("max_llm_calls", 80)),
                                      max_ops=int(h.get("max_total_ops", 60)), max_seconds=float(h.get("max_seconds", 900)),
                                      max_tokens=int(h.get("max_total_tokens", 0) or 0))
            record = True if record is None else record
        # a root run names its process and the time by which its budget ends: a run still "running" with neither
        # alive is one whose process died (transcript.sweep)
        if again is not None:
            rid = str(again["id"])
            self.runs.set(rid, status="running", error=None, ended=None)
            self.events.emit(rid, "run.resumed", was=again["status"], kept=self.kept_by(again), kind=kind, skill=skill,
                             task=clip(task, 400), depth=depth, parent=parent.run_id if parent else None)
        else:
            rid = self.runs.start(task, kind=kind, parent_id=parent.run_id if parent else None, depth=depth,
                                  task_type=task_type or "general", skill=skill, arm=arm, run_id=run_id,
                                  harness={k: v for k, v in (harness or {}).items() if not k.startswith("_")},
                                  **({} if parent is not None else {"owner": owner(),
                                                                     "lease_until": lease_until(budget.max_seconds)}))
        ctx = Ctx(self, rid, depth, budget, harness or {}, record=bool(record))
        if parent is not None:
            ctx.changes = parent.changes  # one summary of the folder's changes for the whole tree
            ctx.registry = parent.registry  # and one view of the tools (NG-1201)
            if again is None:
                parent.emit("child.start", child=rid, kind=kind, task=clip(task, 200),
                            **({"read_only": True} if ctx.harness.get("_read_only") else {}),
                            **({"item": parent.item} if parent.item >= 0 else {}))
        else:
            self.live[rid] = budget
        return ctx

    def close_run(self, ctx: Ctx, status: str, *, output: Any = None, error: str | None = None,
                  score: float | None = None) -> None:
        self.live.pop(ctx.run_id, None)
        self.exchanges.pop(ctx.run_id, None)
        self.router.callers.pop(caller_model(ctx.run_id), None)
        self.runs.end(ctx.run_id, status, output=output, error=error, score=score)
        run = self.runs.get(ctx.run_id)
        if run is not None and run.get("root_id") in (None, run["id"]):  # the tree is done: its spilled outputs go
            remove_spill(self.tools.root, ctx.run_id)

    def cancel(self, run_ref: str, reason: str = "cancelled by a person") -> bool:
        """Stop a running tree at its next model call or operation; False when it is not running here."""
        run = self.runs.resolve(run_ref)
        budget = self.live.get(run["root_id"] or run["id"]) if run else None
        if budget is None:
            return False
        budget.cancel(reason)
        return True

    def steer(self, run_ref: str, text: str) -> int | None:
        """What the person adds to a task while it runs (a chat message written while it works,
        docs/TELEGRAM-UX.md, section 6): each tool loop of the run reads it before its next request and the top plan
        at its next step, and the result is checked against the task with it. Its number in the run's stream; None
        when the run is not running here or is stopping (the caller then makes it a task of its own)."""
        run = self.runs.resolve(run_ref)
        root = (run.get("root_id") or run["id"]) if run else ""
        budget = self.live.get(root)
        if budget is None or budget.cancelled or not text.strip():
            return None
        n = budget.say(text.strip())
        self.events.emit(root, "person.said", n=n, text=clip(text.strip(), 300))
        return n

    def unsay(self, run_ref: str, n: int) -> str:
        """Takes back addition ``n`` (the person wants it as a task of its own): "withdrawn" when nothing read it
        yet, "taken back" when the run read it already and is now told to set it aside, "" when the run is over."""
        run = self.runs.resolve(run_ref)
        root = (run.get("root_id") or run["id"]) if run else ""
        budget = self.live.get(root)
        if budget is None or budget.cancelled or not 0 <= n < len(budget.said):
            return ""
        if budget.withdraw(n):
            self.events.emit(root, "person.withdrew", n=n)
            return "withdrawn"
        if any(e.get("takes") == n for e in budget.said):
            return "taken back"
        budget.say(str(budget.said[n].get("text") or ""), takes=n)
        self.events.emit(root, "person.took_back", n=n)
        return "taken back"

    def heard(self, run_ref: str) -> set[int]:
        """The additions some part of a running task has read (``steer``); empty when it is not running here."""
        run = self.runs.resolve(run_ref)
        budget = self.live.get((run.get("root_id") or run["id"]) if run else "")
        return set(budget.heard) if budget is not None else set()

    def resumable(self, run_ref: str, *, begun: bool = False) -> bool:
        """Whether ``resume`` can go on with a run: a top run that stopped and kept what it needs to go on. ``begun``: and
        had done something, so that to go on is not to do it all again."""
        run = self.runs.resolve(run_ref)
        if run is None or run.get("parent_id") or run["status"] in ("ok", "running"):
            return False
        return self.kept_by(run) not in (("", "request") if begun else ("",))

    def kept_by(self, run: Mapping[str, Any]) -> str:
        """What a run that stopped has to go on from: the ``conversation`` of its tool loop, what its ``graph`` had come
        to (NG-1501), the ``request`` it had not begun on; "" when it kept nothing (a shadow run, a run with
        ``harness.transcript`` off or from before all this)."""
        if self.store.one("SELECT 1 AS x FROM transcript WHERE run_id=? LIMIT 1", [run["id"]]):
            return "conversation"
        if kept_of(self.store, str(run["id"])):
            return "graph"
        return "request" if ASKED in (loads(run.get("carried"), {}) or {}) else ""

    def spent(self, run_id: str) -> dict[str, float]:
        """What a run's tree has used so far: model calls and tokens by its rows, operations by its trace, and the
        seconds it worked, without the time it stood between a stop and a continuation."""
        used = self.store.one("SELECT SUM(calls) AS calls, SUM(tokens) AS tokens FROM runs WHERE root_id=?",
                              [run_id]) or {}
        ops = self.store.one("SELECT COUNT(*) AS n FROM events e JOIN runs r ON r.id=e.run_id WHERE r.root_id=? AND "
                             "e.type IN ('op.end', 'op.item', 'loop.called')", [run_id]) or {}
        seconds, began, last = 0.0, None, None
        for ev in self.store.query("SELECT e.ts, e.type FROM events e JOIN runs r ON r.id=e.run_id WHERE r.root_id=? AND "
                                   "e.type != 'run.interrupted' ORDER BY e.id", [run_id]):
            at = _moment(ev["ts"])
            if at is None:
                continue
            if began is None or ev["type"] == "run.resumed":
                seconds += (last - began) if began is not None and last is not None else 0.0
                began = at
            last = at
        return {"llm_calls": int(used.get("calls") or 0), "tokens": int(used.get("tokens") or 0),
                "ops": int(ops.get("n") or 0),
                "seconds": seconds + ((last - began) if began is not None and last is not None else 0.0)}

    def run(self, task: str, *, skill: str | None = None, inputs: dict[str, Any] | None = None,
            graph: SkillGraph | None = None, harness: dict[str, Any] | None = None, mode: str | None = None,
            record: bool = True, kind: str = "agent", run_id: str | None = None,
            context: str | None = None, checklist: Any = None, tools: Any = None, call: Call | None = None,
            toolset: str | None = None, instructions: str | None = None, model: Any = None) -> Result:
        """Solve a task: select a skill or plan a graph, run it, verify it, remember and learn.

        ``context`` is text the caller gives with the task (a conversation so far, a ticket); ``harness``
        overrides knobs for this run, which then explores no harness variant. ``checklist`` is what "done"
        means for this result: items as text ("must: …", "want: …") or objects ({text, must, check}).

        ``tools``: tools the caller brings (``caller.CallerTools``), each ``{name, description, parameters, risk,
        timeout}``, run by ``call(name, arguments)``, or, without one, over the run's stream. ``toolset``: ``all``
        (the default: the caller's and the workspace's) or ``caller`` (its tools and nothing of the engine's own).
        ``instructions``: the product's own, for the run's system message. ``model``: a name in the config's
        ``models``, a ``models.base.Model``, or ``{"by": "caller", …}`` for one whose calls the caller answers."""
        task = (task or "").strip()
        if not task:
            raise ValueError("an empty task")
        exchange = Exchange()
        own = CallerTools(tools, call, exchange) if tools else None
        self.check_brought(toolset, instructions, model)
        if toolset == "caller":
            harness = {**CALLER_ONLY, **(harness or {})}
            alone = own.names if own else []
            harness.update({"_tools": alone + (["steps"] if alone else []) + (["delegate"] if int(harness.get(
                "max_depth", self.workspace.config["harness"].get("max_depth", 1)) or 0) > 0 and alone else []),
                "_tools_off": sorted({*(harness.get("_tools_off") or []), *MEMORY_TOOLS} - set(alone)),
                "_skills_off": self.skills.names()})
        if instructions:
            harness = {**(harness or {}), "_instructions": clip(str(instructions), MAX_INSTRUCTIONS)}
        if isinstance(model, str) and model:
            harness = {**(harness or {}), "_model": model}
        task_type = self.harness.classify(task)
        arm, arm_config, trial = None, {}, None
        overrides = {k: v for k, v in (harness or {}).items() if not k.startswith("_")}
        if record and not overrides and kind == "agent" and graph is None and not skill:
            trial = self.experiments.assign(task_type)  # a running experiment, not the bandit, sets its runs
            if trial is not None:
                arm_config = trial[2]
            else:
                arm, arm_config = self.harness.choose(task_type)
        merged = {**self.workspace.config["harness"], **arm_config, **self.router.harness((harness or {}).get("_model")),
                  **(harness or {})}
        if arm is not None:  # the knobs the bandit tries in this run: no one chose them (``Agent.fast_skip``)
            merged["_bandit"] = sorted(arm_config)
        limit = self.give(merged, context)
        if checklist:
            merged["_checklist"] = Checklist.coerce(checklist, source="person").to_dict()["items"]
        ctx = self.open_run(task, kind=kind, task_type=task_type, harness=merged, arm=arm, record=record, run_id=run_id)
        self._bring(ctx, own, model, exchange)
        if record and not merged.get("_shadow") and merged.get("transcript", True):  # what a continuation needs
            carry(self.store, ctx.run_id, ctx.harness, {"inputs": inputs, "skill": skill, "mode": mode,
                                                        "graph": graph.to_dict() if graph is not None else None})
        if trial is not None:
            self.experiments.record(trial[0], ctx.run_id, trial[1])
            ctx.emit("experiment.assigned", experiment=trial[0], arm=trial[1])
        self.note_context(ctx, context, limit)
        if merged.get("changes", True) and not merged.get("_shadow"):
            ctx.changes = Changes(self.tools.root, person=str(merged.get("_person") or ""))  # NG-306: in the folder
        if graph is not None:
            return self._conclude(ctx, task_type, lambda: self.agent.run_graph(task, graph, ctx, inputs=inputs))
        return self._conclude(ctx, task_type, lambda: self.agent.solve(task, ctx, inputs=inputs, skill=skill,
                                                                       mode=mode))

    @staticmethod
    def give(harness: dict[str, Any], context: str | None) -> int:
        """Puts the context given with a task (a conversation so far, a policy, a ticket) into a run's settings, and
        says how long it may be: two thirds of the context budget; a longer one loses its middle, never its start or
        its most recent end."""
        limit = int(harness.get("context_tokens") or CONTEXT_TOKENS) * 2
        if context:
            harness.update({"_context": head_tail(context, limit), "_context_title": "Context given with the task"})
        return limit

    @staticmethod
    def note_context(ctx: Ctx, context: str | None, limit: int) -> None:
        """What a run's trace says of the context it was given: that it was cut, that it addresses the agent."""
        if not context:
            return
        if len(context) > limit:
            ctx.emit("context.clipped", chars=len(context), limit=limit)
        found = scan(context)
        if found:  # content that addresses the agent: the run goes on, nothing is learned from it by itself
            ctx.emit("integrity.suspect", source="context", findings=found[:3])

    def forget(self, run_ref: str) -> dict[str, Any]:
        """Deletes a run that is over, with everything kept of its tree (NG-1206): events, conversation, calls, graphs,
        thoughts, verdicts, approvals, feedback, the case it left and its episode in memory. What was learned from it
        (a skill, a lesson of the playbook, statistics) stays: it holds the method, not the run. ``RuntimeError``
        while it runs, ``LookupError`` for no such run."""
        run = self.runs.resolve(run_ref)
        if run is None:
            raise LookupError(f"no run {run_ref!r}")
        root = run.get("root_id") or run["id"]
        if root in self.live or (self.runs.get(root) or {}).get("status") == "running":
            raise RuntimeError(f"run {root} is still running: cancel it first")
        ids = [r["id"] for r in self.store.query("SELECT id FROM runs WHERE root_id=? OR id=?", [root, root])]
        with self.store.transaction():
            for rid in ids:
                for table in RUN_TABLES:
                    self.store.execute(f"DELETE FROM {table} WHERE run_id=?", [rid])
                self.store.execute("DELETE FROM runs WHERE id=?", [rid])
        for rid in ids:
            self.graph.delete_notes(f"run:{rid}")
            remove_spill(self.tools.root, rid)
        forget_files(self.tools.root, root)
        return {"run_id": root, "runs": len(ids), "forgotten": True}

    # -- what a run's caller brings (NG-1201…1206) --------------------------------------------------------------
    def check_brought(self, toolset: str | None, instructions: str | None, model: Any) -> None:
        """What is wrong with what a caller brings, before its run starts (``ValueError``)."""
        if toolset not in (None, "", "all", "caller"):
            raise ValueError(f'toolset must be "all" or "caller": {toolset!r}')
        if instructions is not None and not isinstance(instructions, str):
            raise ValueError("instructions must be text")
        if model in (None, "") or isinstance(model, Model):
            return
        if isinstance(model, str):
            if self.router.preset(model) is None:
                named = ", ".join(sorted(self.router.presets())) or "none"
                raise ValueError(f'no model named {model!r} in the config\'s "models" ({named})')
            return
        check_model(model)
        if model.get("by") != "caller":
            raise ValueError('model must be a name in the config\'s "models" or {"by": "caller", …}')

    def _bring(self, ctx: Ctx, own: CallerTools | None, model: Any, exchange: Exchange) -> None:
        """Gives a root run the tools and the model its caller brought: they are its own, and gone when it ends."""
        brought: dict[str, Any] = {}
        if own is not None:
            ctx.registry = own.registry(self.tools)
            brought["tools"] = own.names
        if model not in (None, "") and not isinstance(model, str):
            name = caller_model(ctx.run_id)
            self.router.callers[name] = model if isinstance(model, Model) else CallerModel(
                model, exchange, run_id=ctx.run_id, emit=ctx.emit, budget=ctx.budget)
            ctx.harness["_model"] = name
            brought["model"] = self.router.callers[name].name
        if brought:
            ctx.harness["_caller"] = brought  # a continuation needs them again: only the caller has them
            self.exchanges[ctx.run_id] = exchange
            ctx.emit("caller", **brought)

    def _conclude(self, ctx: Ctx, task_type: str, work: Callable[[], Result]) -> Result:
        """Runs a root run's work and closes the run, however the work ends."""
        try:
            result = work()
        except BudgetExceeded as exc:
            if not isinstance(exc, Unsettled):
                ctx.emit("budget.exceeded", error=str(exc), **ctx.budget.snapshot())
            result = Result(ctx.run_id, "cancelled" if ctx.budget.cancelled else "failed", task_type=task_type,
                            error=str(exc))
        except Exception as exc:  # a crash is recorded with its traceback and reported, never swallowed silently
            ctx.emit("run.crash", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
            result = Result(ctx.run_id, "failed", task_type=task_type, error=f"{type(exc).__name__}: {exc}")
        result.changes = self._changes(ctx)
        self.close_run(ctx, result.status, output=result.output, error=result.error or None, score=result.score)
        return result

    def resume(self, run_ref: str, *, auto: bool = False, tools: Any = None, call: Call | None = None,
               model: Any = None) -> Result:
        """Goes on with a run that stopped before it finished: one whose process died (``interrupted``, or still
        ``running`` with its owner gone), or one that failed or was cancelled, under the same run id and with the
        settings it ran with; the result is checked and recorded as a run's is. **The tool loop** (NG-504): its
        conversation is read back from the transcript, and the calls of its last turn get their answers
        (``ToolLoop._close_tail``). **A plan, a skill, a process, a given graph** (NG-1501): what was done stays done,
        what was under way is gone on with, with the sub-agents and skills inside, and a call that acts and never
        answered is asked about (``Agent.unfinished``); in a run that failed, what failed is tried again. **A run that
        had begun neither** starts again as it was asked for. One whose process died goes on with what it had left of
        its budget (``_left_of``); another has a new one. Raises ``LookupError`` for no such run and ``ResumeRefused``
        for one that is running, finished, a sub-run, or kept nothing (a shadow run, a run from before all this). A run
        whose caller brought its tools or its model needs them again (``tools``, ``call``, ``model``)."""
        return self.continuation(run_ref, auto=auto, tools=tools, call=call, model=model)()

    def continuation(self, run_ref: str, *, auto: bool = False, tools: Any = None, call: Call | None = None,
                     model: Any = None) -> Callable[[], Result]:
        """``resume`` in two parts: the checks, and the run taken (it is "running" again under this process), now;
        the work, when the returned function is called (a server calls it in a thread of its own)."""
        run = self.runs.resolve(run_ref)
        if run is None:
            raise LookupError(f"no run {run_ref!r}")
        rid = run["id"]
        if run.get("parent_id"):
            raise ResumeRefused(f"run {rid} is a sub-run: continue its root run {run.get('root_id')}")
        if run["status"] == "running":
            if rid in self.live or owner_alive(run) is not False:
                raise ResumeRefused(f"run {rid} is still running" +
                                    ("" if rid in self.live else f" ({run.get('owner') or 'in another process'})"))
            sweep(self.store, self.events, self.live)
            run = self.runs.get(rid) or run
        if run["status"] == "ok":
            raise ResumeRefused(f"run {rid} finished: there is nothing to go on with")
        if run["status"] == "running":
            raise ResumeRefused(f"run {rid} is still running")
        if not self.kept_by(run):
            raise ResumeRefused(f"run {rid} kept nothing to go on from: a shadow run, one with harness.transcript off, "
                                "or one from before runs kept what they had come to")
        run = self.runs.get(rid) or run
        carried = loads(run.get("carried"), {}) or {}
        request = carried.pop(ASKED, None) if isinstance(carried, dict) else None
        harness = {**self.workspace.config["harness"], **(run.get("harness") or {}),
                   **(carried if isinstance(carried, dict) else {})}
        exchange = Exchange()
        own = CallerTools(tools, call, exchange) if tools else None
        self.check_brought(None, None, model)
        had = harness.pop("_caller", None) or {}
        if (had.get("tools") and own is None) or (had.get("model") and model in (None, "")):
            raise ResumeRefused(f"run {rid} worked with its caller's " + " and ".join(k for k in ("tools", "model") if had.get(
                k)) + ": give them again to continue it")
        budget = Budget(max_llm_calls=int(harness.get("max_llm_calls", 80)),
                        max_ops=int(harness.get("max_total_ops", 60)), max_seconds=float(harness.get("max_seconds", 900)),
                        max_tokens=int(harness.get("max_total_tokens", 0) or 0))
        if run["status"] == "interrupted":
            self._left_of(budget, self.spent(rid))
        resumes = int(run.get("resumes") or 0) + 1
        taken = self.store.execute(
            "UPDATE runs SET status='running', error=NULL, ended=NULL, owner=?, lease_until=?, resumes=?, settled=0 "
            "WHERE id=? AND status=?", [owner(), lease_until(budget.max_seconds), resumes, rid, run["status"]])
        if taken.rowcount != 1:  # another call took it first
            raise ResumeRefused(f"run {rid} is being continued already")
        ctx = Ctx(self, rid, 0, budget, harness, record=True)
        self.live[rid] = budget
        self._bring(ctx, own, model, exchange)
        transcript, messages, going = self.agent.left(run, ctx)
        ctx.emit("run.resumed", was=run["status"], kept=self.kept_by(run), kind=run["kind"], task=clip(run["task"], 400),
                 depth=0, resumes=resumes, auto=auto, messages=len(messages))
        if harness.get("changes", True):
            ctx.changes = Changes(self.tools.root, person=str(harness.get("_person") or ""))
        task_type = run.get("task_type") or "general"

        def work() -> Result:
            result = self._conclude(ctx, task_type, lambda: self.agent.resume(run["task"], ctx, transcript, messages)
                                    if messages else self.agent.go_on(run["task"], ctx, going, request or {}))
            if harness.get("_process"):  # a static process counts its runs, and this one's end is the one that counts
                self.processes.ended(str(harness["_process"]), result)
            return result
        return work

    @staticmethod
    def _left_of(budget: Budget, spent: Mapping[str, float]) -> None:
        """What a run whose process died may still spend: its budget less what it had used, and never less than a quarter
        of it, so that it can come to an end; of its tokens, a limit somebody set, exactly what is left."""
        budget.llm_calls = int(min(spent["llm_calls"], budget.max_llm_calls * 3 // 4))
        budget.ops = int(min(spent["ops"], budget.max_ops * 3 // 4))
        budget.started -= min(float(spent["seconds"]), budget.max_seconds * 3 / 4)
        budget.tokens = int(spent["tokens"])

    def recover(self, *, auto: bool | None = None) -> dict[str, list[Any]]:
        """At a server's start (NG-504): marks ``interrupted`` the runs whose process died while they ran
        (``transcript.sweep``), and says which of them ``resume.auto`` continues: one not continued before, or whose
        last continuation did a whole turn (``settled``), at most ``resume.max_auto`` times; a continuation that
        stopped before its first turn ended is not tried again by itself (``run.resume_skipped``). The caller
        continues those in ``resume`` (``Engine.resume(..., auto=True)``)."""
        marked = sweep(self.store, self.events, self.live)
        cfg = self.workspace.config.get("resume") or {}
        auto = bool(cfg.get("auto", False)) if auto is None else auto
        limit = int(cfg.get("max_auto", 3) or 0)
        due: list[str] = []
        skipped: list[dict[str, str]] = []
        for rid in marked if auto else []:
            run = self.runs.get(rid) or {}
            resumes, settled = int(run.get("resumes") or 0), bool(run.get("settled"))
            why = ""
            if resumes and not settled:
                why = "its last continuation stopped before it finished a turn"
            elif resumes >= limit:
                why = f"it was continued {resumes} times (resume.max_auto)"
            elif not self.kept_by(run):
                why = "it kept nothing to go on from"
            elif (loads(run.get("carried"), {}) or {}).get("_caller"):
                why = "its caller brought its tools or its model: only the caller can continue it"
            if why:
                self.events.emit(rid, "run.resume_skipped", reason=why, resumes=resumes)
                skipped.append({"run_id": rid, "reason": why})
            else:
                due.append(rid)
        return {"interrupted": marked, "resume": due, "skipped": skipped}

    @staticmethod
    def _changes(ctx: Ctx) -> dict[str, Any] | None:
        """The summary of what the run changed in the folder (``workspace.changes``), once a call that could change
        it was made; a failed run's too, since what it changed stays. Never fails the run."""
        if ctx.changes is None or not ctx.changes.acted:
            return None
        try:
            summary = ctx.changes.summary()
        except Exception as exc:
            ctx.emit("workspace.changes", error=clip(f"{type(exc).__name__}: {exc}", 300))
            return None
        ctx.emit("workspace.changes", **summary)
        return summary

    # == the data graph ============================================================================================
    def ingest(self, target: str | Path | None = None, *, text: str | None = None, source: str | None = None,
               title: str | None = None, leave_out: Callable[[Path], bool] | None = None) -> dict[str, Any]:
        cfg = self.workspace.config.get("ingest") or {}
        label = source or (str(target) if target is not None else "text")
        ctx = self.open_run(f"ingest {label}", kind="ingest",
                            budget=Budget(max_llm_calls=int(cfg.get("max_llm_chunks", 200)) * 2 + 10, max_ops=10_000,
                                          max_seconds=3600))
        try:
            if text is not None:
                report = self.ingestor.ingest_text(text, source=source or "text", title=title, ctx=ctx)
            else:
                path = Path(target or ".")
                if not path.is_absolute():
                    path = (Path.cwd() / path).resolve()
                report = self.ingestor.ingest_path(path, ctx, base=self.workspace.project_root.resolve(),
                                                   leave_out=leave_out)
        except Exception as exc:
            self.close_run(ctx, "failed", error=f"{type(exc).__name__}: {exc}")
            raise
        self.close_run(ctx, "ok", output=report)
        report["run_id"] = ctx.run_id
        return report

    def ask(self, question: str, *, k: int = 8, rounds: int | None = None) -> dict[str, Any]:
        """Answer from memory with agentic GraphRAG; every fact cites its evidence."""
        ctx = self.open_run(question, kind="ask")
        try:
            res = self.rag.ask(question, ctx, k=k, max_rounds=rounds)
        except BudgetExceeded as exc:
            self.close_run(ctx, "failed", error=str(exc))
            return {"answer": "", "error": str(exc), "run_id": ctx.run_id, "evidence": []}
        self.close_run(ctx, "ok", output=res["answer"])
        res["run_id"] = ctx.run_id
        return res

    def remember(self, text: str, *, source: str = "user", ctx: Ctx | None = None, title: str | None = None,
                 person: str = "") -> str:
        """A note in memory. ``person``: it is that person's alone (NG-1307), found in their own runs only."""
        return self.ingestor.add_note(text, source=source, ctx=ctx, title=title, person=person)

    def remember_episode(self, task: str, result: Result, person: str = "") -> None:
        score = f", score {result.score:.2f}" if result.score is not None else ""
        try:
            self._episode(result.run_id, task, f"{result.status}{score}", result.text(), result.score, person)
        except Exception:  # memory is best effort; the run already succeeded or failed on its own
            pass

    def _episode(self, run_id: str, task: str, outcome: str, answer: str, score: float | None, person: str) -> None:
        answer = re.sub(r"\[\d{1,3}\]", "", clip(answer, 800))  # citations point into another context
        self.ingestor.add_note(f"Task: {task}\nOutcome: {outcome}\nResult: {answer}", source=f"run:{run_id}",
                               type="episode", title=clip(task, 60), attrs={"run_id": run_id, "score": score},
                               person=person)

    def remember_verdict(self, run: Mapping[str, Any], *, reward: float, comment: str = "", correction: str = "",
                         node: str | None = None, learned: bool = True) -> bool:
        """What memory keeps of a run after a person's verdict on it: its case, and its episode, say what the person said,
        with a corrected answer in place of the wrong one. ``learned`` False (nothing is to be learned from the verdict):
        a refused answer is still not shown as one that worked, but the right one is not told, unless the run was for one
        person (an AI employee's), who alone is shown it. Whose memory it is does not change. False when the run left no
        case."""
        kept = self.cases.judge(run["id"], reward=reward, comment=comment, correction=correction, node=node, learned=learned)
        source = f"run:{run['id']}"
        episodes = self.graph.notes_of(source, "episode")
        if episodes:
            person = str((episodes[0]["attrs"] or {}).get("person") or "")
            learned = learned or bool(person)
            right = correction if learned and not node else ""
            said = "a person gave the right answer" if right else prompts.judged(
                reward, clip(comment, 200), clip(correction, 200), node, learned=learned) or "ok, a person accepted it"
            try:
                self.graph.delete_notes(source)
                self._episode(run["id"], str(run["task"] or ""), said, right or str(run.get("output") or ""), reward, person)
            except Exception:  # memory is best effort: the verdict itself is stored
                pass
        return kept

    def has_memory(self) -> bool:
        version = self.graph.version()
        if version != self._memory_version:
            marks = ",".join("?" for _ in TEXT_TYPES)
            row = self.store.one(f"SELECT COUNT(*) AS n FROM kg_nodes WHERE type IN ({marks})", list(TEXT_TYPES))
            self._memory_size = int((row or {}).get("n") or 0)
            self._memory_version = version
        return self._memory_size > 0

    def recall(self, query: str, k: int, types: tuple[str, ...] = TEXT_TYPES, *, within: str | None = None,
               person: str = "", unseen: str = "") -> list[dict[str, Any]]:
        """The ``k`` passages of memory nearest to a query. ``unseen``: the task of an evaluation's case, asked as if for
        the first time, so the episodes of that very task are left out: its answer would stand in them."""
        if not unseen:
            return self.search.hybrid(query, k=k, types=types, within=within, person=person)
        own = asked(f"Task: {unseen}\nOutcome:")
        return [h for h in self.search.hybrid(query, k=3 * k + 10, types=types, within=within, person=person)
                if h["type"] != "episode" or not asked(h["text"]).startswith(own)][:k]

    def memory_snippets(self, task: str, k: int = 4, types: tuple[str, ...] = TEXT_TYPES, *,
                        within: str | None = None, person: str = "", unseen: str = "",
                        without: Iterable[str] = ()) -> str:
        """What memory says about a task, a line a hit; ``within`` keeps documents to one folder's files; ``person``:
        whose run it is, so their own notes and episodes are found too (another person's never are); ``unseen``: see
        :meth:`recall`; ``without`` leaves out what is remembered of these runs."""
        if not self.has_memory():
            return ""
        left = {f"run:{r}" for r in without}
        hits = self.recall(task, k + len(left), types, within=within, person=person, unseen=unseen)
        hits = [h for h in hits if h.get("source") not in left][:k] if left else hits
        if getattr(self.embedder, "offline", False):
            hits = [h for h in hits if "bm25" in h["via"]]
        return "\n".join(f"- [{h.get('source') or h['type']}] {clip(' '.join(h['text'].split()), 300)}" for h in hits)

    # == reasoning, feedback, learning =================================================================================
    def think(self, problem: str, *, strategy: str = "got", k: int = 3) -> dict[str, Any]:
        """Run one reasoning graph (no tools, no plan) and keep the thoughts."""
        ctx = self.open_run(problem, kind="think")
        try:
            answer, graph = self.reasoner.solve(problem, ctx, strategy, k, system=prompts.BASE)
        except BudgetExceeded as exc:
            self.close_run(ctx, "failed", error=str(exc))
            raise
        self.close_run(ctx, "ok", output=answer)
        return {"answer": answer, "strategy": graph["strategy"], "graph": graph, "run_id": ctx.run_id}

    def feedback(self, run_ref: str, rating: Any = None, *, comment: str = "", correction: str = "",
                 node: str | None = None, source: str = "user", learn: bool | None = None,
                 scope: str | None = None, checklist: dict[str, Any] | None = None,
                 actor: str = "") -> dict[str, Any]:
        """Rate a run (``+``/``-``, -1…1 or 1…5), say why, give the right answer; learning follows.

        The verdict is also a decision-journal entry (accept, reject, edit or rate), which supersedes the same
        person's earlier verdict on the run. ``scope`` (personal, team, company) says whom the lesson is for;
        ``actor``: the opaque id of the person it is of, where several use the workspace (a company's, NG-1317)."""
        run = self.runs.resolve(run_ref)
        if run is None:
            raise KeyError(f"no run {run_ref!r}")
        self.scope_of(scope)  # a bad scope is refused before anything is stored, not after the rating
        fb = self.feedbacks.add(run["id"], rating=rating, comment=comment, correction=correction, node=node,
                                source=source)
        entry = self.journal_verdict(run, fb, scope=scope, checklist=checklist, actor=actor)
        if entry["origin"] == "human" and entry["action"] in ("accept", "reject", "edit"):
            self.alarms.settle_run(run["id"], accepted=entry["action"] == "accept")
        auto = str(self.workspace.config["learn"].get("on_feedback", "auto")) == "auto"
        report = self.learner.learn(run["id"]) if (learn if learn is not None else auto) else None
        if report is None:
            # Regression: where nothing is learned, an answer a person had refused or put right went on being shown to
            # the next similar task as one that worked
            self.remember_verdict(run, reward=fb["rating"], comment=fb["comment"], correction=fb["correction"], node=node,
                                  learned=False)
        return {"feedback": fb, "journal": entry["id"], "learn": report}

    # == typed records ============================================================================================
    def _load_schema(self, value: Any) -> Schema | None:
        """The ER schema a config value names: "" (none), "demo", a file (from the project or the workspace)."""
        if value in (None, ""):
            return None
        if isinstance(value, dict):
            return Schema.load(value)
        text = str(value).strip()
        if text.lower() == "demo":
            return Schema.load("demo")
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = next((base / path for base in (self.workspace.project_root, self.workspace.home)
                         if (base / path).exists()), self.workspace.project_root / path)
        return Schema.load(path)

    def set_schema(self, source: Any, *, reason: str = "") -> Schema:
        """Type the records by a schema ("demo", a file, or a schema object); saved in the config and journaled.
        Records already stored are kept: an attribute the new schema lacks shows up in the audit."""
        schema = self._load_schema(source)
        if schema is None:
            raise ValueError("give a schema: \"demo\" or a schema file")
        self.workspace.set("records.schema", source if isinstance(source, str) else schema.to_dict())
        self.records.schema, self.records.error = schema, ""
        self.records.project_all()
        self.journal.write("decide", "record", "schema", version=schema.version,
                           reason=reason or f"the records are typed by {schema.id}")
        return schema

    def has_records(self) -> bool:
        return self.records.schema is not None and \
            self.store.one("SELECT 1 FROM records WHERE superseded IS NULL LIMIT 1") is not None

    def records_ask(self, question: str, *, at: Any = None, known: Any = None, k: int | None = None) -> dict[str, Any]:
        """Answer from the typed records as they held on ``at`` (as known at ``known``), in a run of its own: a
        person's verdict on that run settles the alarms its answer raised."""
        self.records.need_schema()
        ctx = self.open_run(question, kind="records")
        try:
            res = self.records_rag.ask(question, ctx, at=at, known=known, k=k)
        except BudgetExceeded as exc:
            self.close_run(ctx, "failed", error=str(exc))
            return {"answer": "", "error": str(exc), "run_id": ctx.run_id, "evidence": [], "gate": {"passed": False}}
        self.close_run(ctx, "ok", output=res["answer"])
        res["run_id"] = ctx.run_id
        return res

    def records_audit(self, *, at: Any = None, known: Any = None) -> list[dict[str, Any]]:
        """What the schema says is wrong with the records, each problem as an alarm a person can settle."""
        problems = self.records.audit(at=at, known=known)
        for p in problems:  # a finding a person already settled keeps its alarm (and says how it was settled)
            alarm = self.alarms.raise_alarm(p["check"], kind="audit", record=p["record"], detail=p["detail"])
            p["alarm"], p["alarm_status"] = alarm["id"], alarm["status"]
        return problems

    # == acceptance: check, redo, improve to a target, accept ============================================================
    def check_run(self, run_ref: str, checklist: Any = None, *, verdicts: dict[str, str] | None = None,
                  generate: bool = False) -> dict[str, Any]:
        """Judge a run's current result by a checklist: the one given (a person's edit makes a new version), else
        the one it was judged by, else the skill's, else — with ``generate`` — one a model writes. ``verdicts``
        are a person's own calls on items (``{"i2": "yes"}``), which replace the checker's."""
        run, ctx = self._improve_ctx(run_ref)
        cl = self._checklist_for(run, ctx, checklist, generate=generate)
        if cl is None:
            raise ValueError("no checklist: give items, or set one on the skill, or let a model write one")
        summary = self.checker.evaluate(cl, run["task"], run.get("output") or "", ctx)
        if verdicts:
            summary = self._override(summary, verdicts)
            for it in cl.items:  # a person's call on "agrees with the records" settles that check's alarms
                if (it.check or {}).get("type") == "records" and str(verdicts.get(it.id, "")).lower() in ("yes", "no"):
                    self.alarms.settle_run(run["id"], accepted=str(verdicts[it.id]).lower() == "yes")
        last = self.checker.of_run(run["id"])
        self.checker.save(run["id"], cl, summary, iteration=(last or {}).get("iteration", 0))
        self.runs.set(run["id"], score=summary["score"])
        return {"run_id": run["id"], "checklist": cl.to_dict(), "summary": summary, "line": render(summary)}

    def improve(self, run_ref: str, *, mode: str = "redo", target: float | None = None, max_iter: int | None = None,
                note: str = "", checklist: Any = None, patience: int | None = None) -> dict[str, Any]:
        """Make a result better against its checklist, keeping every attempt.

        ``redo``: one more attempt at what failed, with a person's ``note``. The checklist does not judge the note,
        so with a note an attempt that ties the result is taken: the person asked for the change. ``auto``: attempts
        until the target is met — every must passes and at least ``target`` of the wants (default
        ``harness.improve_target``) — stopping on a plateau (``patience`` attempts without progress), on a
        regression (an attempt that loses a must that passed is discarded), on ``max_iter``, or when the budget ends.
        The best attempt becomes the run's result; the request and the attempts go to the decision journal (``redo``
        by the person, ``auto`` as the agent's own choice). Without a checklist ``auto`` has no way to know when to
        stop and refuses; ``redo`` then just makes one new attempt from the note."""
        if mode not in ("redo", "auto"):
            raise ValueError(f"mode is redo or auto, not {mode!r}")
        run, ctx = self._improve_ctx(run_ref)
        task, current, asked = run["task"], run.get("output") or "", note
        if not str(current).strip() and run.get("status") != "ok":
            raise ValueError(f"run {run['id']} has no result to improve; run the task again")
        cl = self._checklist_for(run, ctx, checklist, generate=True)
        if cl is None and mode == "auto":
            raise ValueError("auto needs a checklist to know when to stop: give items, set them on the skill, "
                             "or configure a model that can write one")
        h = {**self.workspace.config["harness"], **(run.get("harness") or {})}
        target = float(h.get("improve_target", 1.0) if target is None else target)
        max_iter = int(max_iter if max_iter is not None else (1 if mode == "redo" else h.get("improve_max_iter", 3)))
        patience = int(patience if patience is not None else h.get("improve_patience", 1))
        ctx.emit("improve.start", mode=mode, target=target, max_iter=max_iter, note=clip(note, 300),
                 checklist=cl.id if cl else None)
        last = self.checker.of_run(run["id"])
        if cl is not None:
            same = last and last["checklist"].get("id") == cl.id
            summary = last["summary"] if same else self.checker.evaluate(cl, task, current, ctx)
        else:
            summary = None
        start = summary
        iteration = (last or {}).get("iteration", 0)
        attempts = [{"id": f"a{iteration}", "output": clip(as_text(current), 4000),
                     "score": summary["score"] if summary else None, "line": render(summary) if summary else "",
                     "chosen": True}]
        best_i, stop, flat = 0, "", 0
        for n in range(max_iter):
            if summary is not None and mode == "auto" and meets(summary, target):
                stop = "reached"
                break
            if ctx.budget.cancelled or ctx.budget.max_llm_calls and ctx.budget.llm_calls >= ctx.budget.max_llm_calls:
                stop = "budget"
                break
            issues = (issues_of(summary) if summary else []) + ([f"A PERSON SAYS: {note}"] if note else [])
            if not issues:
                stop = "nothing to fix"
                break
            if ctx.offline("refine"):
                stop = "offline"
                break
            try:
                text = ctx.text("refine", self.agent.system(ctx),
                                prompts.refine(task, as_text(current), "\n".join(f"- {i}" for i in issues)))
            except BudgetExceeded:
                stop = "budget"
                break
            iteration += 1
            new = self.checker.evaluate(cl, task, text, ctx) if cl is not None else None
            lost = regressed(new, summary) if new is not None and summary is not None else []
            # a person's note asks for a change the checklist does not judge: a tie says nothing against it
            asked_for = mode == "redo" and bool(note)
            adopt = new is None or (not lost and (better(new, summary) or asked_for and not better(summary, new)))
            attempts.append({"id": f"a{iteration}", "output": clip(text, 4000),
                             "score": new["score"] if new else None, "line": render(new) if new else "",
                             "chosen": False, **({"lost": lost} if lost else {})})
            ctx.emit("improve.attempt", n=n + 1, adopted=adopt, line=render(new, texts=False) if new else "",
                     regressed=lost)
            if cl is not None and new is not None:
                self.checker.save(run["id"], cl, new if adopt else summary, iteration=iteration)
            if lost:
                stop = "regression"
                break
            if adopt:
                current, summary, best_i, flat = text, new, len(attempts) - 1, 0
            else:
                flat += 1
                if mode == "auto" and flat >= patience:
                    stop = "plateau"
                    break
            note = ""  # a person's note is for the first attempt; later ones work from the checklist
        if not stop:
            if mode == "redo" and len(attempts) > 1 and best_i == 0:
                stop = "not better"
            elif summary is not None and meets(summary, target):
                stop = "reached"
            else:
                stop = "done" if mode == "redo" else "max_iter"
        for i, a in enumerate(attempts):
            a["chosen"] = i == best_i
        changed = best_i != 0
        if changed:
            self.runs.set(run["id"], output=as_text(current), score=summary["score"] if summary else None)
        auto = mode == "auto"
        entry = self.journal.write(
            mode, "run", run["id"], run_id=run["id"], task=run.get("task"), task_type=run.get("task_type"),
            actor={"kind": "agent", "id": "improve"} if auto else None, origin="agent" if auto else None,
            output=as_text(current), reason=(asked or None) if not auto else None,
            checklist=journal_form(cl.to_dict(), summary) if cl is not None and summary is not None else None,
            candidates=[{k: v for k, v in a.items() if k in ("id", "output", "score", "chosen")} for a in attempts],
            data={"target": target, "stop": stop, "attempts": len(attempts) - 1,
                  **({"asked_by": self.journal.actor["id"]} if auto else {})})
        ctx.emit("improve.done", mode=mode, stop=stop, changed=changed,
                 line=render(summary, texts=False) if summary else "")
        return {"run_id": run["id"], "mode": mode, "stop": stop, "changed": changed,
                "output": as_text(current), "summary": summary, "start": start,
                "line": render(summary) if summary else "", "attempts": attempts, "journal": entry["id"],
                "checklist": cl.to_dict() if cl is not None else None}

    def accept(self, run_ref: str, *, reason: str = "", scope: str | None = None) -> dict[str, Any]:
        """A person accepts the run's current result: the strongest verdict there is (counted, learned from,
        journaled with the checklist verdict it was accepted under)."""
        run = self.runs.resolve(run_ref)
        if run is None:
            raise KeyError(f"no run {run_ref!r}")
        last = self.checker.of_run(run["id"])
        form = journal_form(last["checklist"], last["summary"]) if last else None
        return self.feedback(run["id"], 1.0, comment=reason or "accepted", scope=scope, checklist=form)

    def _improve_ctx(self, run_ref: str) -> tuple[dict[str, Any], Ctx]:
        """A context that works on a finished run: its events join the run's trace, its usage the run's own."""
        found = self.runs.resolve(run_ref)
        run = self.runs.get(found["id"]) if found else None  # get() decodes the stored harness
        if run is None:
            raise KeyError(f"no run {run_ref!r}")
        h = {**self.workspace.config["harness"], **(run.get("harness") or {})}
        budget = Budget(max_llm_calls=int(h.get("max_llm_calls", 80)), max_ops=int(h.get("max_total_ops", 60)),
                        max_seconds=float(h.get("max_seconds", 900)))
        return run, Ctx(self, run["id"], int(run.get("depth") or 0), budget, h, record=False)

    def _checklist_for(self, run: dict[str, Any], ctx: Ctx, given: Any, *, generate: bool) -> Checklist | None:
        if given:
            items = Checklist.coerce(given, source="person").items + self.checker.evidence(run["id"])
            return self.checker.prepare(items, run["task"], ctx, key=f"task:{_key(run['task'])}")
        last = self.checker.of_run(run["id"])
        if last and last["checklist"].get("items"):
            cl = Checklist.coerce(last["checklist"])
            cl.version = int(last["checklist"].get("version") or 1)
            cl.key = str(last["checklist"].get("key") or "")
            return cl
        skill = self.skills.get(run["skill"]) if run.get("skill") else None
        return self.checker.gather(run["task"], ctx, skill=skill, generate=generate)

    @staticmethod
    def _override(summary: dict[str, Any], verdicts: dict[str, str]) -> dict[str, Any]:
        from .checklist import summarize
        items = []
        for v in summary["items"]:
            call = str(verdicts.get(v["id"], "")).lower()
            if call in ("yes", "no", "unknown"):
                v = {**v, "verdict": call, "by": "person", "note": "a person's call"}
            items.append(v)
        return summarize(items)

    def journal_verdict(self, run: dict[str, Any], fb: dict[str, Any], *, scope: str | None = None,
                        checklist: dict[str, Any] | None = None, actor: str = "") -> dict[str, Any]:
        reward = float(fb["rating"] if fb["rating"] is not None else 0.5)
        action = "edit" if fb.get("correction") else ("accept" if reward >= 0.75 else "reject" if reward <= 0.25
                                                       else "rate")
        origin = "agent" if fb.get("source") in ("agent", "system", "check") else "human"
        person = {"kind": "person", "id": actor} if actor else self.journal.actor
        who = person if origin == "human" else {"kind": "agent", "id": str(fb.get("source"))}
        of = {"level": "personal", "id": actor} if actor and scope in (None, "", "personal") else self.scope_of(scope)
        return self.journal.verdict(action, run["id"], actor=who, origin=origin, scope=of,
                                    task=run.get("task"), task_type=run.get("task_type"), output=run.get("output"),
                                    correction=fb.get("correction") or None, reason=fb.get("comment") or None,
                                    rating=reward, checklist=checklist,
                                    data={"node": fb.get("node")} if fb.get("node") else None)

    def scope_of(self, level: str | None) -> dict[str, Any]:
        """The journal scope for a level: personal (this person), team or company (from ``identity``)."""
        ident = self.workspace.config.get("identity") or {}
        level = (level or "personal").lower()
        if level not in ("personal", "team", "company"):
            raise ValueError(f"scope is personal, team or company, not {level!r}")
        key = {"personal": "person"}.get(level, level)
        return {"level": level, "id": str(ident.get(key) or ("local" if level == "personal" else level))}

    # == decisions a person makes about learned things ==================================================================
    def set_skill_status(self, name: str, status: str, version: int | None = None, *, reason: str = "") -> Any:
        """Promote, confirm or retire a skill by hand; the decision is journaled."""
        sk = self.skills.set_status(name, status, version)
        if sk is not None:
            self.journal.write("promote" if status == "confirmed" else "demote" if status == "retired" else "decide",
                               "skill", sk.name, version=sk.version, reason=reason or f"set to {status} by a person")
        return sk

    def rollback_skill(self, name: str, *, reason: str = "") -> Any:
        sk = self.skills.rollback(name)
        if sk is not None:
            self.journal.write("rollback", "skill", sk.name, version=sk.version,
                               reason=reason or "rolled back by a person")
        return sk

    def set_lesson_status(self, lesson_id: str, status: str, *, reason: str = "") -> bool:
        ok = self.playbook.set_status(lesson_id, status)
        if ok:
            self.journal.write("demote" if status == "retired" else "promote", "lesson", lesson_id,
                               reason=reason or f"set to {status} by a person")
        return ok

    def learn(self, run_ref: str | None = None) -> dict[str, Any]:
        return self.learner.learn(run_ref)

    def agent_crystallize_run(self, run_id: str, ctx: Ctx | None = None) -> str | None:
        return self.agent.crystallize_run(run_id, ctx)

    def skill_from_run(self, run_id: str, *, conversation: str = "") -> dict[str, Any]:
        """A skill made of a past run a person chose to keep (Telegram's 🧩): the run's method, for the task the
        conversation it ended asked for, restated in one call when there was a conversation. ``{"skill": name}``
        when one was made, ``{"exists": name}`` when a skill for the same task is there already, ``{}`` when the
        run has no method to keep (one answer, or nothing recorded)."""
        run = self.runs.get(run_id)
        if not run:
            return {}
        task = str(run.get("task") or "")
        ctx = self.open_run(f"skill from {run_id}", kind="learn", record=False)
        out: dict[str, Any] = {}
        try:
            if conversation.strip() and not ctx.offline("distill"):
                try:
                    restated = ctx.text("distill.task", *prompts.task_of_exchange(clip(conversation, 12000), task))
                except Exception:  # noqa: BLE001 - the run's own task stands
                    restated = ""
                task = restated.strip() or task
            near = [s for s, _, relevance in self.skills.match(task, k=3) if relevance >= 0.8]
            if near:
                out = {"exists": near[0].name}
            else:
                name = self.agent.crystallize_run(run_id, ctx, task=task)
                out = {"skill": name} if name else {}
        finally:
            self.close_run(ctx, "ok", output=out.get("skill") or out.get("exists") or "nothing to keep")
        return out

    def summarize_chat(self, summary: str, turns: str) -> str:
        """The older part of a conversation, in a few paragraphs (a Telegram chat's context): the summary so far
        with the turns that leave the window, in one call of the summarizer. Offline, the end of the two, cut."""
        fallback = clip(f"{summary}\n{turns}".strip()[-4000:], 4000)
        ctx = self.open_run("summarize a conversation", kind="learn", record=False)
        text = ""
        try:
            if not ctx.offline("compact"):
                text = ctx.text("compact", None, prompts.chat_summary(summary, turns[-40000:])).strip()
        except Exception:  # noqa: BLE001 - a summary that failed is the fallback, never a lost conversation
            text = ""
        finally:
            self.close_run(ctx, "ok", output="summary" if text else "fallback")
        return text or fallback

    # == people in the loop ============================================================================================
    def ask_person(self, question: str, ctx: Ctx, *, options: list[str] | None = None, wait: float | None = None,
                   keep: Questions | None = None) -> Asked:
        """Asks a person through the approver and waits up to ``wait`` seconds (``harness.ask_wait``); ``keep``
        holds a question with no answer yet for a later one (the tool loop's), and without it such a question is
        withdrawn. A shadow run asks nobody. See ``agent.questions`` (NG-803)."""
        return questions.ask(ctx, question, options=options, wait=wait, keep=keep)

    def ask_human(self, question: str, ctx: Ctx) -> str | None:
        """The person's answer to ``question``, or None when none came within ``harness.ask_wait``; in a shadow run,
        a line that says nobody was asked."""
        return self.ask_person(question, ctx).answer

    # == introspection =================================================================================================
    def model_name(self, preset: str | None = None) -> str:
        """The name of the model that answers (of a ``models`` entry, when one is named)."""
        try:
            return self.router.for_role("worker", preset).name
        except ValueError:
            return str(self.workspace.config["model"].get("name") or "")

    def info(self) -> dict[str, Any]:
        counts = {t: (self.store.one(f"SELECT COUNT(*) AS n FROM {t}") or {}).get("n", 0)
                  for t in ("runs", "skills", "playbook", "cases", "feedback", "proposals")}
        return {"version": __version__, "workspace": str(self.workspace.home),
                "project": str(self.workspace.project_root), "model": self.router.describe(),
                "permissions": self.tools.policy.mode, "graph": self.graph.stats(), "counts": counts}

    def trajectories(self, *, min_score: float = 0.8, limit: int = 1000) -> Iterator[dict[str, Any]]:
        """Verified or positively rated runs with every model call they made (its messages, the tools it was
        offered, its answer and its tool calls) and those tools' descriptions: training data, kept local."""
        rows = self.store.query(
            "SELECT * FROM runs WHERE parent_id IS NULL AND kind='agent' AND status='ok' ORDER BY started DESC LIMIT ?",
            [limit])
        for run in rows:
            ratings = [f["rating"] for f in self.feedbacks.of_run(run["id"]) if f["rating"] is not None]
            score = ratings[-1] if ratings else run.get("score")
            if score is None or float(score) < min_score:
                continue
            calls: list[dict[str, Any]] = []
            for sub in self.store.query("SELECT id FROM runs WHERE root_id=? ORDER BY started, rowid", [run["id"]]):
                pending: dict[str, Any] | None = None
                for ev in self.events.of_run(sub["id"], ("llm.call", "llm.result")):
                    if ev["type"] == "llm.call":
                        pending = {"run": sub["id"], "node": ev.get("node"), "purpose": ev["data"].get("purpose"),
                                   "messages": ev["data"].get("messages") or [{"role": "user",
                                                                               "content": ev["data"].get("prompt")}],
                                   "tools": list(ev["data"].get("tools") or [])}
                    elif pending is not None:
                        pending["response"] = ev["data"].get("text")
                        pending["tool_calls"] = ev["data"].get("tool_calls") or []
                        calls.append(pending)
                        pending = None
            specs = {}  # what each tool offered to a call was, for training a model to call them
            for name in sorted({n for c in calls for n in c["tools"]}):
                tool = self.tools.get(name)
                if tool is not None:
                    specs[name] = {"description": tool.description, "parameters": tool.parameters}
            yield {"id": run["id"], "task": run["task"], "task_type": run["task_type"], "score": score,
                   "output": run["output"], "graph": self.runs.graph(run["id"]), "calls": calls, "tools": specs}

    def doctor(self, *, check_mcp: bool = False, call: bool = True) -> list[tuple[str, bool, str]]:
        """Check the setup. With ``call``, every configured model (each distinct role) and the embedder answer one
        tiny request: a wrong address, key or model name shows up here, not in the middle of a task."""
        cfg = self.workspace.config
        out: list[tuple[str, bool, str]] = [("python", sys.version_info >= (3, 10), sys.version.split()[0]),
                                            ("workspace", self.workspace.home.exists(), str(self.workspace.home))]
        model = cfg["model"]
        provider = model.get("provider") or "offline"
        if provider in ("offline", "echo"):
            out.append(("model", True, "offline (deterministic; set model.provider and model.name for a real model)"))
        else:
            named = bool(model.get("name"))
            out.append(("model", named, f"{provider} {model.get('name') or '(no model.name set)'}"))
            var = model.get("api_key_env") or ""
            if var:
                out.append(("api key", bool(self.workspace.secret(var)), f"${var} {'set' if self.workspace.secret(var) else 'not set'}"))
        if call and provider not in ("offline", "echo"):
            out.extend(self._ping_models())
        out.append(("embeddings", True, f"{cfg['embeddings'].get('provider')} ({'lexical' if getattr(self.embedder, 'offline', False) else 'semantic'})"))
        if call and not getattr(self.embedder, "offline", False):
            out.append(self._ping_embedder())
        out.append(("permissions", True, self.tools.policy.mode))
        if check_mcp and cfg.get("mcp_servers"):
            self.tools.names()
            for name in cfg["mcp_servers"]:
                if name in self.mcp_clients:
                    out.append((f"mcp:{name}", True, f"{len(self.tools.list(f'mcp:{name}'))} tools"))
                else:
                    out.append((f"mcp:{name}", False, self.mcp_errors.get(name, "not started")))
        return out

    def _ping_models(self) -> list[tuple[str, bool, str]]:
        from .models.base import Message, ModelRequest

        out: list[tuple[str, bool, str]] = []
        roles = ["worker", *sorted((self.workspace.config.get("roles") or {}).keys())]
        seen: dict[tuple[str, str], str] = {}
        for role in roles:
            label = "call" if role == "worker" else f"call:{role}"
            try:
                model = self.router.for_role(role)
                key = (type(model).__name__, f"{getattr(model, 'base_url', '')}|{model.name}")
                if key in seen:
                    continue
                seen[key] = role
                started = time.monotonic()
                resp = model.complete(ModelRequest([Message("user", prompts.PING)], max_tokens=16,
                                                   purpose="doctor", role=role))
                ms = (time.monotonic() - started) * 1000
                out.append((label, True, f"{model.name} answered in {ms:.0f} ms: {clip(resp.text, 40)!r}"))
            except Exception as exc:  # the point of the check is to report any failure in words
                out.append((label, False, clip(f"{type(exc).__name__}: {exc}", 300)))
        return out

    def _ping_embedder(self) -> tuple[str, bool, str]:
        try:
            started = time.monotonic()
            vecs = self.embedder.embed(["connectivity check"])
            ms = (time.monotonic() - started) * 1000
            dim = len(vecs[0]) if vecs else 0
            return ("embed call", dim > 0, f"{len(vecs)} vector(s) of {dim} dims in {ms:.0f} ms")
        except Exception as exc:
            return ("embed call", False, clip(f"{type(exc).__name__}: {exc}", 300))

    def _mcp_error(self, name: str, error: str) -> None:
        self.mcp_errors[name] = error
        self.events.emit(None, "mcp.error", server=name, error=error)

    @property
    def passages(self) -> Passages:
        """The Retriever offered to plug-ins (``neurograd.retrieval/1``): their own data, searched apart from the
        data graph (``data/passages.py``). Opened on first use, so a workspace without such a plug-in has no file
        for it."""
        if self._passages is None:
            semantic = None if getattr(self.embedder, "offline", False) else self.embedder
            self._passages = open_passages(self.workspace.config.get("passages") or {}, home=self.workspace.home,
                                           embedder=semantic, secret=self.workspace.secret)
        return self._passages

    def close(self) -> None:
        for client in list(self.mcp_clients.values()):
            client.close()
        if self.desktop is not None:
            self.desktop.close()
        if self._passages is not None:
            self._passages.close()
        self.store.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _app_tools(self, tools: ToolRegistry) -> None:
        """What can be done in the services there are descriptions of (``apps``), for the steps of processes laid out by
        hand. Read when tools are first asked for."""
        from .apps import app_tools
        for tool in app_tools(self.connections.apps, self.connections):
            tools.add(tool)

    # == the engine's own tools ==========================================================================================
    def _engine_tools(self) -> list[Tool]:
        def within(t: ToolCtx) -> str | None:  # the folder a chat chose: its documents are the ones searched
            return str((t.ctx.harness.get("_within") if t.ctx is not None else "") or "") or None

        def person(t: ToolCtx) -> str:  # whose run it is, for an AI employee's (NG-1307)
            return str((t.ctx.harness.get("_person") if t.ctx is not None else "") or "")

        def memory_search(args: dict[str, Any], t: ToolCtx) -> str:
            hits = self.recall(str(args["query"]), int(args.get("k") or 6), within=within(t), person=person(t),
                               unseen=str((t.ctx.harness.get("_unseen") if t.ctx is not None else "") or ""))
            if not hits:
                return "nothing found in memory"
            t.found += [h.get("source") for h in hits]
            return "\n\n".join(f"[{i + 1}] ({h.get('source') or h['type']}) {clip(h['text'], 700)}"
                               for i, h in enumerate(hits))

        def memory_ask(args: dict[str, Any], t: ToolCtx) -> str:
            question = str(args["question"])
            res = self.rag.ask(question, t.ctx, within=within(t), person=person(t)) if t.ctx is not None else \
                self.ask(question)
            sources = "\n".join(f"[{e['n']}] {e.get('source') or e['type']}: {clip(e['text'], 200)}"
                                for e in res.get("evidence") or [])
            return f"{res['answer']}\n\nSources:\n{sources}" if sources else res["answer"]

        def memory_entity(args: dict[str, Any], t: ToolCtx) -> str:
            nodes = [n for n in self.graph.find(str(args["name"]), limit=20) if not hidden(n, person(t))][:3]
            if not nodes:
                raise ToolError(f"no entity like {args['name']!r} in memory")
            lines = []
            for n in nodes:
                lines.append(f"{n['name']} ({n['type']}): {clip(n.get('text') or '', 300)}")
                for nb in [x for x in self.graph.neighbors(n["id"], limit=12) if not hidden(x["node"], person(t))]:
                    arrow = "→" if nb["dir"] == "out" else "←"
                    lines.append(f"  {arrow} {nb['edge']} {nb['node']['name']} ({nb['node']['type']})")
            return "\n".join(lines)

        def remember(args: dict[str, Any], t: ToolCtx) -> str:
            nid = self.remember(str(args["text"]), source="agent", ctx=t.ctx, title=args.get("title"),
                                person=person(t))
            return f"remembered as {nid}"

        def records_ask(args: dict[str, Any], t: ToolCtx) -> str:
            res = self.records_rag.ask(str(args["question"]), t.ctx, at=args.get("as_of"), known=args.get("known"))
            lines = [res["answer"], "", f"As of {res['as_of'][:10]}. Records:"]
            lines += [f"[{x['n']}] {x['line']}" + (f" — {x['stale'] or x['changed']}" if x["stale"] or x["changed"]
                                                    else "") for x in res["evidence"]]
            if not res["gate"]["passed"]:
                lines.append("Evidence gate: " + "; ".join(res["gate"]["reasons"]))
            return "\n".join(lines)

        def records_find(args: dict[str, Any], t: ToolCtx) -> str:
            rows = self.records.find(args.get("type") or None, where=args.get("where") or None,
                                     at=args.get("as_of"), limit=int(args.get("limit") or 30))
            if not rows:
                return "no records match"
            return "\n".join(f"{r['id']}: {self.records.line(r)}" for r in rows)

        def records_get(args: dict[str, Any], t: ToolCtx) -> str:
            r = self.records.get(str(args["id"]), at=args.get("as_of"), known=args.get("known"))
            if r is None:
                raise ToolError(f"no record {args['id']!r} holds at that time")
            lines = [f"{r['id']}: {self.records.line(r)}"]
            for ln in self.records.links(r["id"], at=args.get("as_of"), known=args.get("known")):
                lines.append(f"  {ln['src']} -{ln['rel']}-> {ln['dst']} (from {ln['valid_from'][:10]})")
            return "\n".join(lines)

        def records_history(args: dict[str, Any], t: ToolCtx) -> str:
            rows = self.records.history(str(args["id"]))
            return "\n".join(f"{'  ' if r['superseded'] else '* '}{self.records.line(r)}"
                             + (f" superseded {r['superseded'][:10]}" if r["superseded"] else "") for r in rows)

        def records_put(args: dict[str, Any], t: ToolCtx) -> str:
            r = self.records.put(str(args["type"]), dict(args.get("attrs") or {}), valid_from=args.get("valid_from"),
                                 source=str(args.get("source") or "agent"),
                                 run_id=t.ctx.run_id if t.ctx is not None else None, actor="agent")
            return f"recorded {r['id']}: {self.records.line(r)}"

        def records_link(args: dict[str, Any], t: ToolCtx) -> str:
            ln = self.records.link(str(args["relation"]), str(args["src"]), str(args["dst"]),
                                   valid_from=args.get("valid_from"), source="agent",
                                   run_id=t.ctx.run_id if t.ctx is not None else None, actor="agent")
            return f"linked {ln.get('src')} -{ln.get('rel')}-> {ln.get('dst')}"

        def skill_search(args: dict[str, Any], t: ToolCtx) -> str:
            hits = self.skill_rag.search(str(args["query"]), k=int(args.get("k") or 5), model=self.model_name())
            if not hits:
                return "no learned skill fits; plan the work from tools"
            return "\n".join(f"{self.skill_rag.line(h)}  [{', '.join(h.why)}]" for h in hits)

        def skill_inspect(args: dict[str, Any], t: ToolCtx) -> str:
            info = self.skill_rag.inspect(str(args["name"]))
            if info is None:
                raise ToolError(f"no skill named {args['name']!r}; search with skill_search")
            rec, links = info["record"], info["links"]
            lines = [f"{info['name']} v{info['version']} ({info['status']}): {info['description']}",
                     f"inputs: {json.dumps(info['io']['inputs'], ensure_ascii=False)} · output: {info['io']['output']}",
                     f"record: {rec['ok']} of {rec['runs']} runs ok (success rate {rec['lower']:.2f}…{rec['upper']:.2f}"
                     " at 95%)"]
            for key, label in (("needs", "needs"), ("used_by", "used by"), ("runs_with", "runs with")):
                if links[key]:
                    lines.append(f"{label}: {', '.join(links[key])}")
            if info["acceptance"]:
                lines.append("acceptance: " + "; ".join(
                    f"{'must' if a.get('must', True) else 'want'}: {a.get('text')}" for a in info["acceptance"]))
            if info["examples"]:
                lines.append("tasks it solved: " + " | ".join(clip(x, 120) for x in info["examples"]))
            lines += ["", info["graph"]]
            if info["doc"]:
                lines += ["", info["doc"]]
            return "\n".join(lines)

        def skill_propose(args: dict[str, Any], t: ToolCtx) -> str:
            from .agent.recursive import reads_input

            raw = args.get("graph")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ToolError(f"the graph is not JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise ToolError("give the graph as a plan: {\"steps\": [...], \"output\": \"s1\"}")
            graph = SkillGraph.from_plan(raw) if "steps" in raw else SkillGraph.from_dict(raw)
            graph.by_hand = False  # (only a person's own is)
            problems = graph.validate(tools=self.tools.names(), skills=self.skills.names(), code=self.ops.names())
            problems += self.skill_rag.composition(graph)
            if problems:
                raise ToolError("the graph is not valid: " + "; ".join(problems[:6]))
            called = {op.tool for op in graph.every() if op.kind == "tool"}
            risky = sorted(n for n in called if self.tools.get(n) is None
                           or self.tools.get(n).risk not in ("read", "internal"))
            if risky:
                raise ToolError(f"a proposed skill may only use read-only tools, not {', '.join(risky)}; "
                                "a person adds such skills with `neuronium skills add`")
            if not reads_input(graph):
                raise ToolError("the graph never reads {{task}} or an input: it would do the same thing for any task")
            description = str(args.get("description") or "").strip()
            if not description:
                raise ToolError("say what the skill does in a description")
            same = [s for s, _, rel in self.skills.match(description, k=3) if rel >= 0.8]
            if same:
                return (f"not added: {same[0].name} already does this ({same[0].description}); "
                        f"use it, or say how this one differs")
            sk = self.skills.add(self.skills.unique_name(str(args.get("name") or description)), graph,
                                 description=description, doc=str(args.get("doc") or ""), status="provisional",
                                 source=f"proposed:{t.ctx.run_id if t.ctx is not None else 'agent'}")
            self.journal.write("decide", "skill", sk.name, version=sk.version, actor={"kind": "agent", "id": "agent"},
                               origin="agent", run_id=t.ctx.run_id if t.ctx is not None else None,
                               reason="proposed by the agent; provisional until it succeeds in later runs")
            return f"added {sk.name} v{sk.version} (provisional until it succeeds in later runs)"

        return [
            Tool("memory_search", "Search the knowledge graph (ingested documents, notes, past episodes): hybrid "
                 "keyword + vector search; returns numbered passages.",
                 schema({"query": "string", "k": "integer"}, ["query"]), memory_search, "read", source="engine"),
            Tool("memory_ask", "Answer a question from the knowledge graph with agentic GraphRAG (multi-hop, with "
                 "citations to the passages used).", schema({"question": "string"}, ["question"]), memory_ask, "read",
                 source="engine"),
            Tool("memory_entity", "Look up an entity in the knowledge graph and list what it is connected to.",
                 schema({"name": "string"}, ["name"]), memory_entity, "read", source="engine"),
            Tool("remember", "Store a fact in the knowledge graph for later tasks (linked to the entities it "
                 "mentions).", schema({"text": "string", "title": "string"}, ["text"]), remember, "internal",
                 source="engine"),
            Tool("records_ask", "Answer a question from the company's typed records as they held on a date "
                 "(as_of, default today), citing each record; says when evidence may be out of date.",
                 schema({"question": "string", "as_of": "string", "known": "string"}, ["question"]), records_ask,
                 "read", source="engine"),
            Tool("records_find", "List typed records of a type (e.g. INVOICE) whose attributes equal `where`, as "
                 "they held on a date.", schema({"type": "string", "where": "object", "as_of": "string",
                                                "limit": "integer"}), records_find, "read", source="engine"),
            Tool("records_get", "One typed record (e.g. invoice:INV-7) as it held on a date, as known on a date, "
                 "with its links.", schema({"id": "string", "as_of": "string", "known": "string"}, ["id"]),
                 records_get, "read", source="engine"),
            Tool("records_history", "Every version of a typed record: what held when, and when it was learned.",
                 schema({"id": "string"}, ["id"]), records_history, "read", source="engine"),
            Tool("records_put", "Record a typed business record (checked against the schema) from a date.",
                 schema({"type": "string", "attrs": "object", "valid_from": "string", "source": "string"},
                        ["type", "attrs"]), records_put, "write", source="engine"),
            Tool("records_link", "Link two typed records by a relation of the schema from a date.",
                 schema({"relation": "string", "src": "string", "dst": "string", "valid_from": "string"},
                        ["relation", "src", "dst"]), records_link, "write", source="engine"),
            Tool("skill_search", "Search the library of learned skills (methods that worked before) for a task: "
                 "returns the best fits, what each takes and gives, and the skills each needs.",
                 schema({"query": "string", "k": "integer"}, ["query"]), skill_search, "read", source="engine"),
            Tool("skill_inspect", "Inspect one learned skill: its inputs and output, its record, what it needs and "
                 "runs with, its acceptance criteria and its steps.", schema({"name": "string"}, ["name"]),
                 skill_inspect, "read", source="engine"),
            Tool("skill_propose", "Propose a reusable skill from a plan that worked ({\"steps\": [...], \"output\": "
                 "\"…\"}): validated, refused if a skill already does it, provisional until it proves itself.",
                 schema({"name": "string", "description": "string", "graph": "object", "doc": "string"},
                        ["description", "graph"]), skill_propose, "internal", source="engine"),
        ]


def _key(task: str) -> str:
    from .util import short_hash
    return short_hash(task, 10)
