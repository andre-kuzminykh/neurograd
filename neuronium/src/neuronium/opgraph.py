"""A task as one graph of operations, built and rebuilt from the events of its run (NG-1402).

Everything the engine does for a task is an operation of this graph: what it recalled, the plan, each of its steps, a
model's turn in the tool loop, a call of a tool, a sub-agent with a graph of its own inside its step, a person's words,
the check, the lesson kept. And the graph is not drawn once: a plan made in parts grows, a step that failed is replaced,
the steps a person's words made needless are dropped, a check that fails sends the work back for more.

``OpGraph`` reads the events of a run tree in order, while it runs or after it, and keeps the scene: the runs (a
sub-agent's is drawn inside its step: ``in``), the nodes, the edges, and each change of the graph with its reason. A run
that stopped and goes on is the same graph gone on with, and the time it stood is no time of its work (``stood``).
``take`` returns what an event changed, as patches; a reader that applies them in order (merge by id) has the scene at
any moment, so one page shows a run live and plays a finished one again. Pure and deterministic: the same events give
the same scene, and no model is asked for anything.

A patch is ``{"t": milliseconds since the run began, "e": the event's id, …}`` and one of ``run``, ``node``, ``edge``
(what is new about it, by ``id``), ``cut`` (the id of an edge that is no more), ``line`` (one more line of a node's
own log, ``{"node", "code", "text"}``), ``change`` (the graph was rebuilt: ``kind``, ``why``, ``add``, ``drop``) or
``file``: a file of the project or a page of the web a step goes through (NG-1404), by its path or address (``id``): how
many times it was ``found``, ``read``, ``wrote``, ``sent`` or ``missed`` (the call failed), what is done with it at this
moment (``now``), and the step that touched it last (``by``, ``at``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable

from .util import as_text, clip

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine

# What a model call that no step of the graph makes is a stage of: (the node's kind, its code). By the whole purpose,
# else by its first word; the page and the terminal say a code in the person's language.
STAGES = {
    "direct": ("llm", "fast"), "plan": ("plan", "plan"), "plan.extend": ("plan", "part"),
    "plan.revise": ("plan", "revise"), "plan.amend": ("plan", "amend"), "loop": ("think", "turn"),
    "cascade": ("think", "turn"), "compact": ("recall", "compact"), "writer": ("llm", "write"),
    "verify": ("check", "check"), "checklist": ("check", "rules"), "checklist.judge": ("check", "check"),
    "guard": ("check", "guard"), "refine": ("llm", "reword"), "skill": ("recall", "fits"),
    "distill": ("learn", "skill"), "reflect": ("learn", "lesson"), "diagnose": ("learn", "lesson"),
    "gradient": ("learn", "lesson"), "update": ("learn", "lesson"), "rag.plan": ("plan", "queries"),
    "rag.judge": ("check", "enough"), "rag": ("llm", "write"), "records": ("llm", "write"),
    "ways": ("plan", "ways"), "ways.compose": ("check", "compare"), "ways.choose": ("check", "choose"),
}
LINES = 120  # lines of a node's log that are kept
FILES = 600  # files and pages of a run tree that are kept
SHOWN = 600  # characters of a text a patch carries
OPEN = ("running", "asking")
ENDED = ("done", "failed", "skipped")
YES = {True: "yes", False: "no"}
# what a person said of a call that acts and never answered (``prompts.unfinished``)
SETTLED = {"done": "was_done", "again": "not_done", "stop": "left_so", "answered": "not_clear"}


def line_of(value: Any, limit: int = SHOWN) -> str:
    """A value in one line of at most ``limit`` characters."""
    return clip(" ".join(as_text(value).split()), limit)


@dataclass
class _Flow:
    """Where a run of the tree stands: what its next operation comes after."""

    key: str  # the run's id in the scene
    tail: list[str] = field(default_factory=list)  # the nodes the next stage comes after
    stage: str = ""  # the stage made last, while nothing of the graph has moved since: the next one comes after it
    learned: str = ""  # the last node of what is learned from the run: it hangs beside the answer
    ops: dict[str, str] = field(default_factory=dict)  # an operation of the run's graph → its node
    wires: set[tuple[str, str]] = field(default_factory=set)  # the edges between them, by their nodes
    output: str = ""  # the operation whose result is the graph's
    graph: bool = False  # the graph is running
    planned: dict[str, Any] = field(default_factory=dict)  # the plan's own graph (an old trace says no shape)
    fixes: dict[str, str] = field(default_factory=dict)  # an operation that failed → the node of its repair
    mends: list[str] = field(default_factory=list)  # the repairs of the graph that runs
    ways: dict[str, str] = field(default_factory=dict)  # the other ways tried, by their id → their nodes
    held: list[str] = field(default_factory=list)  # sub-runs whose place is not said yet
    issues: list[str] = field(default_factory=list)  # what the last check found missing
    listed: dict[str, str] = field(default_factory=dict)  # a step of the list the loop works by → its node, in its order
    ahead: set[tuple[str, str]] = field(default_factory=set)  # the edges between the steps still ahead
    step: str = ""  # the node of the step whose work is being done: what is done now belongs to it
    left: str = ""  # what a plan made in parts still has to plan
    n: int = 0


class OpGraph:
    """The scene of one run tree. ``take`` reads an event; ``runs``, ``nodes``, ``edges``, ``files`` and ``changes`` hold
    it."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        self.files: dict[str, dict[str, Any]] = {}
        self.changes: list[dict[str, Any]] = []
        self.began = ""  # when the tree's first event happened
        self.ended = False
        self._flows: dict[str, _Flow] = {}  # by the runs' own ids
        self._zero = 0.0
        self._at = 0
        self._stood = 0  # how long the run has stood, stopped, since it last worked
        self._event = 0
        self._out: list[dict[str, Any]] = []
        self._next: dict[str, set[str]] = {}  # a node → those the way to the answer goes on to from it

    # == reading ================================================================================================
    def take(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Read the next event of the tree; what it changed, as patches (often none)."""
        kind, run = str(event.get("type") or ""), str(event.get("run_id") or "")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        self._out, self._event = [], int(event.get("id") or 0)
        self._clock(str(event.get("ts") or ""), kind == "run.interrupted" or kind == "run.resumed" and self.key(run) == "r1")
        if kind == "run.start":
            self._begin(run, data)
        elif run in self._flows:
            read = getattr(self, "_on_" + kind.replace(".", "_"), None)
            if read is not None:
                read(self._flows[run], str(event.get("node") or ""), data)
        return self._out

    def take_all(self, events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return [p for ev in events for p in self.take(ev)]

    def scene(self) -> dict[str, Any]:
        """The scene as it is now, whole: what the patches so far add up to."""
        return {"began": self.began, "at": self._at, "runs": list(self.runs.values()),
                "nodes": list(self.nodes.values()), "edges": list(self.edges.values()),
                "files": list(self.files.values()), "changes": self.changes}

    def key(self, run: Any) -> str:
        """A run's key in the scene; "" for one that is not in it."""
        flow = self._flows.get(str(run or ""))
        return flow.key if flow else ""

    def steps(self, key: str) -> list[dict[str, Any]]:
        """The operations of a run's own graph as it now is, in its order: those it dropped are not among them."""
        flow = next((f for f in self._flows.values() if f.key == key), None)
        return [self.nodes[n] for n in flow.ops.values()] if flow else []

    def listed(self, key: str) -> list[dict[str, Any]]:
        """The steps of the list a run works by (NG-704), in the list's order; those it dropped are not among them."""
        flow = next((f for f in self._flows.values() if f.key == key), None)
        return [self.nodes[n] for n in flow.listed.values() if not self.nodes[n].get("gone")] if flow else []

    def step(self, run: Any, op: Any) -> dict[str, Any] | None:
        """The operation of a run's graph that an event is about, if it is about one."""
        flow = self._flows.get(str(run or ""))
        return self.nodes.get(flow.ops.get(str(op or ""), "")) if flow else None

    def inside(self, node: str) -> list[dict[str, Any]]:
        """The runs an operation has inside: its sub-agents, in the order they began."""
        return [r for r in self.runs.values() if r.get("in") == node]

    def _clock(self, ts: str, stood: bool = False) -> None:
        """The time of the work. ``stood``: the run did nothing till now, its process had died or it had ended: the clock
        stood too, or a run gone on with the next day would show a night and two moments at its edges."""
        try:
            now = datetime.fromisoformat(ts).timestamp()
        except ValueError:
            return
        if not self.began:
            self.began, self._zero = ts, now
        at = round((now - self._zero) * 1000)
        if stood and at > self._at:
            self._stood += at - self._at
            self._zero += (at - self._at) / 1000
        self._at = max(self._at, at if not stood else 0)

    # == writing the scene ======================================================================================
    def _put(self, what: str, key: str, /, **values: Any) -> dict[str, Any]:
        """Write what is new about a run, a node, an edge or a file, and say it in a patch."""
        items = {"run": self.runs, "node": self.nodes, "edge": self.edges, "file": self.files}[what]
        new = key not in items
        item = items.setdefault(key, {"id": key})
        news = {k: v for k, v in values.items() if item.get(k) != v and not (new and v in (None, "", [], {}))}
        item.update(news)
        if news or new:
            self._out.append({"t": self._at, "e": self._event, what: {"id": key, **news}})
        return item

    def _line(self, node: str, code: str, text: Any = "", **more: Any) -> None:
        """One more line of what a node did."""
        if not node:
            return
        log = self.nodes[node].setdefault("log", [])
        if len(log) < LINES:
            line = {"t": self._at, "code": code, "text": clip(as_text(text), SHOWN), **more}
            log.append(line)
            self._out.append({"t": self._at, "e": self._event, "line": {"node": node, **line}})

    def _touch(self, node: str, files: Any, ok: bool | None = None) -> None:
        """The files and pages a step goes through: a call about one begins (``ok`` None), then ends, well or not; those
        its search found come with its end."""
        for f in files if isinstance(files, list) else []:
            key = str(f.get("path") or f.get("url") or "") if isinstance(f, dict) else ""
            if not key or not node or (key not in self.files and len(self.files) >= FILES):
                continue
            how = str(f.get("how") or "read")
            had = self.files.get(key) or {}
            did = {"now": how} if ok is None else {"now": None}
            if ok is not None:
                what = how if ok else "missed"
                did[what] = int(had.get(what) or 0) + 1
            self._put("file", key, kind="file" if f.get("path") else "page", **did, by=node, at=self._at)

    def _change(self, flow: _Flow, kind: str, why: Any = "", add: Iterable[str] = (), drop: Iterable[str] = (),
                at: str = "", **more: Any) -> None:
        """The graph was rebuilt: how, why, and which nodes came and went (``at``: where it happened)."""
        change = {"n": len(self.changes) + 1, "t": self._at, "run": flow.key, "kind": kind, "why": line_of(why, 300),
                  "add": list(add), "drop": list(drop), **({"at": at} if at else {}), **more}
        self.changes.append(change)
        self._out.append({"t": self._at, "e": self._event, "change": change})

    def _node(self, flow: _Flow, slug: str, /, kind: str, after: Iterable[str] = (), edge: str = "flow",
              **values: Any) -> str:
        """A new node of a run, after those given."""
        key, n = f"{flow.key}.{slug}", 1
        while key in self.nodes:
            n += 1
            key = f"{flow.key}.{slug}~{n}"
        self._put("node", key, run=flow.key, kind=kind, **{"status": "waiting", **values})
        for src in after:
            self._wire(src, key, edge)
        return key

    def _wire(self, src: str, dst: str, kind: str = "flow", label: str = "") -> None:
        if src != dst and f"{src}>{dst}" not in self.edges:
            self._put("edge", f"{src}>{dst}", src=src, dst=dst, kind=kind, label=label)
            if kind != "aside":
                self._next.setdefault(src, set()).add(dst)

    def _cut(self, src: str, dst: str) -> None:
        if self.edges.pop(f"{src}>{dst}", None) is not None:
            self._next.get(src, set()).discard(dst)
            self._out.append({"t": self._at, "e": self._event, "cut": f"{src}>{dst}"})

    def _start(self, node: str, /, **values: Any) -> None:
        self._put("node", node, status="running", t1=None, **{"t0": self._since(node), **values})

    def _end(self, node: str, /, status: str, **values: Any) -> None:
        self._put("node", node, status=status, t1=self._at, **{"t0": self._since(node), **values})

    def _since(self, node: str) -> int:
        """When a node began; now, when it had not (or begins anew)."""
        t0 = self.nodes[node].get("t0")
        return self._at if t0 is None else t0

    def _broke_off(self, flow: _Flow, status: str) -> None:
        """What a run was doing when it ended, or when its process died, ends with it; a model that was being asked has
        nothing to say any more."""
        for node in [n for n in self.nodes.values() if n["run"] == flow.key and n["status"] in OPEN]:
            self._end(node["id"], status, ask=None, **({"flying": 0} if node.get("flying") else {}))

    # -- where a run stands -------------------------------------------------------------------------------------
    def _after(self, flow: _Flow) -> list[str]:
        """What the run's next stage comes after: the stage before it, or the steps of its graph (and the repairs) that
        have ended and that nothing has gone on from."""
        if flow.stage:
            return [flow.stage]
        if not flow.graph:
            return flow.tail
        return [n for n in (*flow.ops.values(), *flow.mends) if self.nodes[n]["status"] in ("done", "failed")
                and not self._went_on(n)] or flow.tail

    def _went_on(self, node: str) -> bool:
        """Whether the work went on from a node (a repair that has it tried again only turns back, and what a run ended
        with before it went on led nowhere)."""
        return any(self.nodes[n]["status"] not in ("waiting", "skipped") and self.nodes[n]["kind"] != "answer"
                   and f"{n}>{node}" not in self.edges for n in self._next.get(node, ()))

    def _where(self, flow: _Flow, op: str) -> str:
        """The node an event is about: its operation's, else the one the run is at."""
        return flow.ops.get(op) or flow.stage or next(iter(self._after(flow)), "")

    def _stage(self, flow: _Flow, kind: str, code: str, /, **values: Any) -> str:
        """The stage a run is at: the one it is in already when this is more of the same work, else a new one."""
        if kind == "learn":  # beside the way to the answer, never on it
            if not flow.learned or self.nodes[flow.learned].get("code") != code:
                flow.learned = self._node(flow, code, kind, [flow.learned] if flow.learned else self._after(flow),
                                          "aside", code=code, **values)
            return flow.learned
        if not flow.stage or self.nodes[flow.stage].get("code") != code:
            if code in ("turn", "write", "compact"):  # work of the step the loop is at; its check is the whole run's
                values = {"step": flow.step, **values}
            flow.stage = self._node(flow, code, kind, self._after(flow), code=code, **values)
            flow.tail = [flow.stage]
        return flow.stage

    def _done(self, flow: _Flow, kind: str, code: str, /, **values: Any) -> str:
        """A stage that ends as it is said."""
        node = self._stage(flow, kind, code)
        self._end(node, **{"status": "done", **values})
        return node

    # == runs ===================================================================================================
    def _begin(self, run: str, d: dict[str, Any]) -> None:
        if run in self._flows:
            return
        flow = self._flows[run] = _Flow(f"r{len(self._flows) + 1}")
        parent = self._flows.get(str(d.get("parent") or ""))
        self._put("run", flow.key, run=run, kind=str(d.get("kind") or "agent"), task=line_of(d.get("task"), 400),
                  depth=int(d.get("depth") or 0), up=parent.key if parent else None, skill=d.get("skill"),
                  status="running", t0=self._at)
        if parent is None:
            flow.tail = [self._node(flow, "task", "task", name=as_text(d.get("task")), status="done", t0=self._at,
                                    t1=self._at)]

    def _on_child_start(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        child = self._flows.get(str(d.get("child") or ""))
        if child is None:
            return
        if d.get("read_only"):
            self._put("run", child.key, reads=True)
        if op in flow.ops:
            self._put("run", child.key, **{"in": flow.ops[op]})
        elif d.get("kind") == "try":  # its place is said by the way it tries (``ways.try``)
            flow.held.append(child.key)
        else:  # a step no graph has (a trace from before the loop's calls were steps)
            node = self._loose(flow, "skill" if d.get("kind") == "skill" else "agent", what=line_of(d.get("task"), 240))
            self._put("run", child.key, **{"in": node})

    def _on_run_end(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        run, status = self.runs[flow.key], str(d.get("status") or "")
        ok = status == "ok"
        self._broke_off(flow, "done" if ok else "failed")
        for node in self.listed(flow.key):
            if node["status"] == "waiting":  # what was ahead is not done any more
                self._put("node", node["id"], status="skipped")
        flow.graph = False
        self._put("run", flow.key, status=status, t1=self._at, score=d.get("score"), error=line_of(d.get("error"), 400))
        at = run.get("in")
        if at and self.nodes[at]["kind"] == "way":
            self._end(at, "done" if ok else "failed", out=clip(as_text(d.get("output")), SHOWN), score=d.get("score"),
                      error=line_of(d.get("error"), 400))
        if run.get("up") is None:
            checks = [n for n in self.nodes.values() if n["run"] == flow.key and n.get("code") == "check"]
            self._node(flow, "answer", "answer", self._after(flow), status="done" if ok else "failed", t0=self._at,
                       t1=self._at, out=as_text(d.get("output")), error=line_of(d.get("error"), 400),
                       score=d.get("score"), files=run.get("files"), end=status,
                       doubt=bool(ok and checks and checks[-1]["status"] == "failed"))
            self.ended = True

    def _on_run_resumed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """A run that had stopped goes on: what it had ended with is its answer no more. One that had kept nothing of its
        work (``kept``) begins anew, and what it did before stands aside."""
        if self.runs[flow.key]["status"] == "running":  # its process died, and nobody has said so
            self._on_run_interrupted(flow, op, d)
        self._put("run", flow.key, status="running", t1=None, error=None)
        mine = [n for n in self.nodes.values() if n["run"] == flow.key and not n.get("gone")]
        anew = d.get("kept") in ("", "request")
        dropped = [n["id"] for n in mine if n["kind"] == "answer" or anew and n["kind"] != "task"]
        for node in dropped:
            self._drop(node)
        if anew:
            task = [n["id"] for n in mine if n["kind"] == "task"]
            flow = self._flows[str(self.runs[flow.key]["run"])] = _Flow(flow.key, task)
        if self.runs[flow.key].get("up") is None:  # (a sub-agent's goes on with it: one thing happened, and is said once)
            self.ended, stood, self._stood = False, self._stood, 0
            self._change(flow, "resumed", drop=dropped, stood=stood)

    def _on_run_interrupted(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """The process of the run died, and with it what worked inside: the event names the top run alone."""
        for inner in [f for f in self._flows.values() if f is flow or flow.key == "r1"]:
            if self.runs[inner.key]["status"] == "running":
                self._put("run", inner.key, status="interrupted", t1=self._at)
                self._broke_off(inner, "failed")

    def _on_budget_exceeded(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "budget", d.get("error"))

    def _on_run_crash(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "error", d.get("error"))

    def _on_workspace_changes(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        files = [{k: f.get(k) for k in ("path", "change", "added", "removed") if f.get(k) is not None}
                 for f in d.get("files") or [] if isinstance(f, dict)]
        if files:
            self._put("run", flow.key, files=files[:20])
        for f in files:  # those a command changed were not known till now
            had = self.files.get(str(f.get("path"))) or {}
            if had or len(self.files) < FILES:
                self._put("file", str(f.get("path")), kind="file", at=had.get("at", self._at),
                          wrote=max(1, int(had.get("wrote") or 0)), **{k: f.get(k) for k in ("change", "added", "removed")})

    # == choosing how ===========================================================================================
    def _on_context(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        skills = [str(s[0]) for s in d.get("skills") or [] if isinstance(s, (list, tuple)) and s]
        lessons, cases = len(d.get("playbook") or []), len(d.get("cases") or [])
        if skills or lessons or cases or d.get("memory"):
            node = self._done(flow, "recall", "recall", t0=self._at, lessons=lessons, cases=cases, skills=skills[:6],
                              memory=bool(d.get("memory")))
            for s in d.get("skills") or []:
                self._line(node, "skill", f"{s[0]} · {round(float(s[1]), 3)}" if len(s) > 1 else s[0])

    def _on_solve_mode(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._put("run", flow.key, mode=d.get("mode"))

    def _on_solve_retried(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._change(flow, "search", d.get("said"), at=self._where(flow, ""))

    def _on_skill_selected(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if self.runs[flow.key]["kind"] == "skill":
            self._put("run", flow.key, skill=d.get("skill"), version=d.get("version"))
        else:
            self._done(flow, "recall", "method", name=d.get("skill"), version=d.get("version"), t0=self._at)

    def _on_skill_judged(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "recall", "fits", name=d.get("skill"), fits=bool(d.get("fits")))

    def _on_skill_fallback(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._change(flow, "method", d.get("error"), at=self._where(flow, ""))

    def _on_fast_answered(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "llm", "fast")

    def _on_fast_escalated(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if flow.stage and self.nodes[flow.stage].get("code") == "fast":
            self._end(flow.stage, "failed", why=d.get("reason"))
        self._change(flow, "deeper", d.get("reason"), at=self._where(flow, ""))

    # == the graph of a plan or a skill ===========================================================================
    def _on_plan(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        flow.planned = d.get("graph") if isinstance(d.get("graph"), dict) else {}
        flow.left = str(flow.planned.get("remaining") or "")
        self._done(flow, "plan", "plan", steps=int(d.get("ops") or 0), error=None)

    def _on_plan_invalid(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        why = "; ".join(str(p) for p in d.get("problems") or [])
        node = flow.stage if flow.stage and self.nodes[flow.stage]["kind"] == "plan" else self._stage(flow, "plan", "plan")
        self._end(node, "failed", error=line_of(why, 400))
        if d.get("fallback") == "loop":
            self._change(flow, "loop", why, at=node)

    def _on_plan_mended(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "mended", ", ".join(str(s) for s in d.get("steps") or []))

    def _on_graph_start(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        after = self._after(flow)
        flow.ops, flow.wires, flow.fixes, flow.mends = {}, set(), {}, []
        flow.graph, flow.stage = True, ""
        shape = d.get("shape") if isinstance(d.get("shape"), dict) else _old_shape(flow.planned)
        flow.planned = {}
        flow.output = str(shape.get("output") or d.get("output") or "")
        self._grow(flow, shape, after)

    def _on_graph_resumed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """The graph of a run that had stopped goes on (NG-1501), as the same graph: what was done stays done; what was
        under way, or had failed and is tried again, is ahead again, with all that comes after it."""
        after = self._after(flow)
        flow.graph = True
        if isinstance(d.get("shape"), dict):
            self._grow(flow, d["shape"], after)
        for oid, status in (d.get("states") or {}).items():
            node = flow.ops.get(str(oid), "")
            if node and status not in ENDED:
                self._put("node", node, status="waiting", t0=None, t1=None, error=None, why=None)
            elif node and self.nodes[node]["status"] != status:  # it ended, and the process died before it was told
                self._put("node", node, status=status, error=None)

    def _on_graph_end(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        flow.tail = self._after(flow)
        flow.graph = False

    def _grow(self, flow: _Flow, shape: dict[str, Any], after: list[str], swap: str = "") -> tuple[list[str], list[str]]:
        """Bring the graph to the shape an event tells: its new operations join, after ``after`` where they start
        something; those it has no more stay as what was dropped; ``swap`` is one replaced under its own id. Returns
        the nodes added and dropped."""
        ops = {str(o.get("id")): o for o in shape.get("ops") or [] if isinstance(o, dict)}
        flow.output = str(shape.get("output") or flow.output)
        added, dropped = [], []
        for oid in [i for i in flow.ops if i not in ops or i == swap]:
            node = flow.ops.pop(oid)
            dropped.append(node)
            self._drop(node)
        for oid, o in ops.items():
            if oid in flow.ops:
                self._put("node", flow.ops[oid], **_look(o))
            else:
                flow.ops[oid] = self._node(flow, oid, op=oid, after=(), **_look(o))
                added.append(flow.ops[oid])
        flow.ops = {oid: flow.ops[oid] for oid in ops}  # what took a step's place stands where it stood
        wires: dict[tuple[str, str], tuple[str, str]] = {}
        for e in shape.get("edges") or []:
            src, dst, kind, label = [*(str(x) for x in e), "data", ""][:4] if len(e) == 2 else [str(x) for x in e][:4]
            if src in flow.ops and dst in flow.ops:
                wires[flow.ops[src], flow.ops[dst]] = (kind, label)
        for pair in flow.wires - set(wires):
            if not self.nodes[pair[1]].get("gone"):  # a step that was dropped still shows where it hung
                self._cut(*pair)
        for (src, dst), (kind, label) in wires.items():
            self._wire(src, dst, kind, label)
        flow.wires = set(wires)
        fresh = set(added)
        for node in added:
            if not any(dst == node and src in fresh for src, dst in wires):
                for src in after:
                    self._wire(src, node)
        return added, dropped

    def _drop(self, node: str) -> None:
        """A step the graph has no more: what was not started never will be."""
        self._put("node", node, gone=True,
                  **({"status": "skipped"} if self.nodes[node]["status"] in ("waiting", *OPEN) else {}))

    def _on_plan_extended(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        shape = d.get("shape")
        if not isinstance(shape, dict):  # an old trace names the new steps only
            old = [{"id": i, "kind": "llm"} for i in flow.ops]
            shape = {"ops": old + [{"id": s.get("id"), "kind": "llm", "name": s.get("name")} for s in d.get("steps") or []],
                     "edges": [], "output": d.get("output")}
        after = self._after(flow)
        why, left = d.get("why"), flow.left
        added, _ = self._grow(flow, shape, after)
        flow.left = str(d.get("remaining") or "")
        if flow.stage and self.nodes[flow.stage]["kind"] == "plan":
            self._end(flow.stage, "done", steps=len(added), error=None)
        if added:
            self._change(flow, "check" if why == "check" else "part", "; ".join(flow.issues[:3]) if why == "check" else
                         left, added, at=after[0] if after else "")

    def _on_plan_extend_failed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = self._where(flow, "")
        if node and self.nodes[node]["kind"] == "plan":
            self._end(node, "failed", error=line_of(d.get("error"), 400))
        self._line(node, "error", d.get("error"))

    _on_plan_revise_failed = _on_plan_extend_failed

    def _on_plan_unfinished(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "unfinished", d.get("remaining"))

    def _on_plan_revised(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        after = self._after(flow)
        added, dropped = [], []
        if isinstance(d.get("shape"), dict):
            added, dropped = self._grow(flow, d["shape"], after)
        if flow.stage and self.nodes[flow.stage]["kind"] == "plan":
            self._end(flow.stage, "done", steps=len(added), error=None)
        self._change(flow, "person", self._said(flow), added, dropped, at=after[0] if after else "")

    def _on_plan_sent_back(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        flow.issues = [str(i) for i in d.get("issues") or []]
        self._put("node", self._stage(flow, "check", "check"), back=int(d.get("n") or 1))

    def _on_repair(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """A step that failed is tried again, replaced, or the rest is planned anew: the graph as it is after it."""
        old, action = flow.ops.get(op, ""), str(d.get("action") or "")
        if not old:
            return
        fix, why = self._fix(flow, op), str(d.get("why") or "") or str(self.nodes[old].get("error") or "")
        self._end(fix, "done", why=line_of(why, 300), action=action)
        shape = d.get("shape") if isinstance(d.get("shape"), dict) else None
        added: list[str] = []
        dropped: list[str] = []
        if action == "retry" or shape is None:
            self._put("node", old, status="waiting", tries=int(self.nodes[old].get("tries") or 1) + 1)
            self._wire(fix, old, "again")
        else:
            added, dropped = self._grow(flow, shape, [fix], op if action == "replace" else "")
            for oid, node in list(flow.ops.items()):
                if action == "replan" and node not in added and self.nodes[node]["status"] == "waiting":
                    self._drop(node)
                    dropped.append(node)
        flow.fixes.pop(op, None)
        self._change(flow, action or "retry", why, added, dropped, at=old)

    def _on_repair_failed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.fixes:
            self._end(flow.fixes.pop(op), "failed", error=line_of(d.get("error"), 400))

    def _fix(self, flow: _Flow, op: str) -> str:
        """The node of a failed step's repair."""
        if op not in flow.fixes:
            flow.fixes[op] = self._node(flow, f"{op}-fix", "plan", [flow.ops[op]], "repair", code="repair")
            flow.mends.append(flow.fixes[op])
        return flow.fixes[op]

    # -- its steps ----------------------------------------------------------------------------------------------
    def _on_op_start(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op not in flow.ops:  # an old trace: the step is known when it starts
            flow.ops[op] = self._node(flow, op, op=op, kind=str(d.get("kind") or "llm"), name=d.get("name"),
                                      after=self._after(flow))
        flow.stage = ""
        self._start(flow.ops[op], error=None)

    def _on_op_end(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.ops:
            flow.stage = ""
            failed = d.get("status") == "failed"
            self._end(flow.ops[op], "failed" if failed else "done", error=line_of(d.get("error"), 400) or None, ask=None,
                      note=line_of(d.get("note"), 300) or None, **({} if failed else {"out": d.get("preview")}))

    def _on_op_skip(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.ops:
            self._put("node", flow.ops[op], status="skipped", why=d.get("note"))

    def _on_op_items(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.ops:
            items, done = [str(i) for i in d.get("items") or []], set(d.get("done") or [])
            had = [*(self.nodes[flow.ops[op]].get("ticks") or []), *[0] * len(items)]
            self._put("node", flow.ops[op], items=items, ticks=[(had[i] or 1) if i in done else 0 for i in range(len(items))])

    def _on_op_item(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = flow.ops.get(op, "")
        ticks = list(self.nodes[node].get("ticks") or []) if node else []
        if 0 <= int(d.get("index") or 0) < len(ticks):
            ticks[int(d.get("index") or 0)] = 1 if d.get("ok") else -1
            self._put("node", node, ticks=ticks)

    def _on_op_retry(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = self._where(flow, op)
        self._put("node", node, tries=int(d.get("attempt") or 1) + 1)
        self._line(node, "error", d.get("error"))

    def _on_op_iterate(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._put("node", self._where(flow, op), rounds=int(d.get("iter") or 0) + 1)

    def _on_op_fallback(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._change(flow, "fallback", d.get("error"), at=flow.ops.get(op, ""))

    def _on_op_unfinished(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """What became of a call that acts, made just before the run stopped: a person said so, or nobody did."""
        self._line(self._where(flow, op), SETTLED.get(str(d.get("said")), "unsettled"), tool=d.get("tool"))

    def _on_thought_done(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node, shape = self._where(flow, op), d.get("shape")
        if node and isinstance(shape, list) and len(shape) > 2:  # a chain and its answer are the step itself
            self._put("node", node, strategy=d.get("strategy"),
                      thoughts=[*(self.nodes[node].get("thoughts") or []), shape][-12:])

    # == the tool loop ============================================================================================
    def _on_loop_turn(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """What a turn of the model called: steps side by side, each read by its next turn."""
        after = self._after(flow)
        made = []
        for o in d.get("ops") or []:
            oid = str(o.get("id"))
            flow.ops[oid] = self._node(flow, oid, op=oid, after=after, turn=d.get("n"), step=flow.step, **_look(o))
            made.append(flow.ops[oid])
        if made:
            flow.stage, flow.tail = "", made

    def _on_loop_steps(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """The list of steps the loop's model works by (NG-704), as it now is. The step it is at stands on the way: what
        its turns do comes after it. Those ahead wait behind it, one after another. A list that changed is a rebuild."""
        came, first = self._after(flow), not flow.listed
        items = [i for i in d.get("steps") or [] if isinstance(i, dict) and i.get("id")]
        live = [i for i in items if i.get("state") != "dropped"]
        added, dropped, begun = [], [], []  # (begun: those the work came to now; one done meanwhile is passed on the way)
        order: dict[str, str] = {}
        if d.get("resumed"):  # the run goes on: what was ahead of it when it stopped is ahead of it again
            for n in self.listed(flow.key):
                if n["status"] == "skipped":
                    self._put("node", n["id"], status="waiting", why=None)
        for i in items:
            if i not in live and str(i["id"]) in flow.listed:
                order[str(i["id"])] = node = flow.listed[str(i["id"])]
                if not self.nodes[node].get("gone"):
                    dropped.append(node)
                    self._drop(node)
        for no, i in enumerate(live, 1):
            sid, state, node = str(i["id"]), str(i.get("state") or "next"), flow.listed.get(str(i["id"]), "")
            look = {"name": line_of(i.get("what"), 200), "no": no, "of": len(live)}
            was = self.nodes[node]["status"] if node else ""
            if was == "running" and state == "next":  # put off: what is left of it comes after what is done instead
                self._end(node, "skipped", why="later")
            if not node or state != "done" and was in ("done", "skipped") or was == "running" and state == "next":
                node = self._node(flow, sid, "plan", code="step", **({"tries": 2} if was else {}), **look)
                added += [node] if was != "running" else []
                was = "waiting"
            else:
                self._put("node", node, **look)
            order[sid] = node
            if state != "next" and was == "waiting":
                begun.append(node)
            if state == "done" and was != "done":
                self._end(node, "done", error=None)
            elif state == "now" and was != "running":
                self._start(node, error=None)
                flow.step = node
        flow.listed, entry = order, came
        for node in begun:
            for pair in [w for w in flow.ahead if w[1] == node]:
                flow.ahead.discard(pair)
                self._cut(*pair)
            for src in entry:
                self._wire(src, node)
            entry = [node]
        if begun:
            flow.step = flow.stage = begun[-1]
            flow.tail = [flow.step]
        waiting = [n for n in order.values() if self.nodes[n]["status"] == "waiting"]
        ahead = set(zip([flow.step or next(iter(entry), ""), *waiting], waiting))
        for pair in flow.ahead - ahead:
            if not self.nodes[pair[1]].get("gone"):  # one that was dropped still shows where it hung
                self._cut(*pair)
        for pair in sorted(ahead - flow.ahead):
            self._wire(*pair)
        flow.ahead = ahead
        if d.get("over"):  # the run is over: of what is left, all that is known is that it was not done, or not marked
            for node in order.values():
                if self.nodes[node]["status"] == "running":
                    self._end(node, "failed", error="unfinished")
                elif self.nodes[node]["status"] == "waiting":
                    self._put("node", node, status="skipped", why="unmarked")
        if (added or dropped) and not first:
            self._change(flow, "steps", d.get("why") or self._came_and_went(added, dropped), added, dropped,
                         at=next(iter(came), ""))

    def _came_and_went(self, added: list[str], dropped: list[str]) -> str:
        """What a changed list says for itself when its model gave no reason."""
        return " · ".join(f"{sign} {self.nodes[n].get('name')}" for sign, some in (("+", added), ("−", dropped)) for n in some)

    def _on_loop_call(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.ops:  # (one the run stopped in begins anew when the run goes on)
            again = {"t0": self._at, "error": None} if self.nodes[flow.ops[op]]["status"] in ENDED else {}
            self._start(flow.ops[op], **again)

    def _on_loop_called(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if op in flow.ops:
            ok = bool(d.get("ok"))
            self._end(flow.ops[op], "done" if ok else "failed", ask=None,
                      **({"out": d.get("preview")} if ok else {"error": line_of(d.get("error"), 400)}))

    def _on_loop_sent_back(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._on_plan_sent_back(flow, op, d)
        flow.step = ""  # what it does about it belongs to the check, until its list says otherwise
        self._change(flow, "check", "; ".join(flow.issues[:3]), at=flow.stage)

    def _on_loop_compacted(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "recall", "compact", removed=d.get("removed"))

    def _on_loop_resumed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "resumed")

    def _on_loop_cut(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "cut", d.get("tool"))

    def _on_loop_escalated(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "stronger", ", ".join(str(t) for t in d.get("tools") or []))

    def _on_loop_cascade(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if d.get("faults"):
            self._line(self._where(flow, ""), "stronger", "; ".join(str(f) for f in d["faults"]))

    def _on_loop_stuck(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "stuck")

    def _on_loop_turn_limit(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, ""), "limit", d.get("reason"))

    def _on_step_retry(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = self._where(flow, op)
        if node:
            self._put("node", node, tries=int(d.get("attempt") or 1) + 1)
            self._line(node, "error", d.get("error"))

    # == model calls ==============================================================================================
    def _on_llm_call(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        purpose = str(d.get("purpose") or "")
        if op in flow.ops:
            node = self._fix(flow, op) if purpose in ("repair", "replan") else flow.ops[op]
        else:
            node = self._busy(flow) or self._stage(flow, *_stage_of(purpose))
        now = self.nodes[node]
        if now.get("code") and now["status"] != "running":
            again = {"tries": int(now.get("tries") or 1) + 1} if now.get("t0") is not None else {}
            self._start(node, **again)
        self._put("node", node, flying=int(now.get("flying") or 0) + 1, model=d.get("model"))
        self._line(node, "asked", d.get("prompt"), purpose=purpose)

    def _on_llm_result(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        purpose = str(d.get("purpose") or "")
        node = flow.ops.get(op, "")
        if node and purpose in ("repair", "replan"):
            node = flow.fixes.get(op, node)
        if not node:
            node = self._busy(flow) or (flow.learned if _stage_of(purpose)[0] == "learn" else self._where(flow, ""))
        if not node:
            return
        now, said = self.nodes[node], d.get("text")
        flying = max(0, int(now.get("flying") or 0) - 1)
        self._put("node", node, flying=flying, calls=int(now.get("calls") or 0) + 1, model=d.get("model"),
                  tin=int(now.get("tin") or 0) + int(d.get("input") or 0),
                  tout=int(now.get("tout") or 0) + int(d.get("output") or 0))
        self._line(node, "said", said, purpose=purpose, tokens=int(d.get("tokens") or 0))
        if now.get("code") and not flying and now["status"] == "running":
            self._end(node, "done", **({"out": clip(as_text(said), SHOWN)} if now["kind"] in ("think", "llm") else {}))

    def _on_output_truncated(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "clipped", d.get("purpose"))

    _on_output_retried = _on_output_continued = _on_output_truncated

    def _on_output_empty(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "empty", d.get("purpose"))

    def _on_output_reformed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "reformed", "; ".join(str(f) for f in d.get("faults") or []))

    def _on_input_clipped(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "clipped", ", ".join(d.get("refs") or {}))

    # == tools, people and safety, at the step they belong to =====================================================
    def _on_tool_call(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        tool, args = str(d.get("tool") or ""), d.get("args")
        node = flow.ops.get(op) or self._loose(flow, "tool", name=tool, does=tool, what=line_of(args, 240))
        self._line(node, "called", as_text(args), tool=tool)
        self._touch(node, d.get("files"))

    def _on_tool_result(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        tool, ok = str(d.get("tool") or ""), bool(d.get("ok"))
        node = flow.ops.get(op, "")
        if not node:  # a call no step made: the first of this tool still running
            node = next((n for n in flow.tail if self.nodes[n].get("does") == tool and self.nodes[n]["status"] == "running"
                         and self.nodes[n].get("loose")), "")
            if node:
                self._end(node, "done" if ok else "failed", out=d.get("preview"), error=line_of(d.get("error"), 400))
        self._touch(node, d.get("files"), ok)
        self._line(node, "returned" if ok else "error", d.get("preview") if ok else d.get("error"), tool=tool)

    def _loose(self, flow: _Flow, kind: str, /, **values: Any) -> str:
        """A step no graph has, in a trace from before the loop's calls were steps: after the turn that made it."""
        beside = [n for n in flow.tail if self.nodes[n].get("loose")] if not flow.stage else []
        after = [e["src"] for e in self.edges.values() if e["dst"] == beside[0]] if beside else self._after(flow)
        flow.n += 1
        node = self._node(flow, f"x{flow.n}", kind, after, loose=True, status="running", t0=self._at, **values)
        flow.stage, flow.tail = "", [*beside, node]
        return node

    def _busy(self, flow: _Flow) -> str:
        """The loose step that runs now, if any: what a tool asks a model for is part of its call."""
        return next((n for n in flow.tail if self.nodes[n].get("loose") and self.nodes[n]["status"] == "running"), "") \
            if not flow.stage else ""

    def _on_tool_denied(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "denied", d.get("reason") or d.get("error"), tool=d.get("tool"))

    _on_tool_refused = _on_tool_error = _on_tool_denied

    def _on_tool_waits(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """The service that a tool asks has too much to do, and is given the time it asks for."""
        self._line(self._where(flow, op), "waits", f"{d.get('host')}: {d.get('seconds')} s")

    def _on_tool_timeout(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "timeout", d.get("seconds"), tool=d.get("tool"))

    def _on_tool_dry_run(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = self._where(flow, op)
        if node:
            self._put("node", node, dry=True)
            self._line(node, "dry", as_text(d.get("args")), tool=d.get("tool"))

    def _on_guard(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node, ok = self._where(flow, op), bool(d.get("allowed"))
        if node:
            self._put("node", node, guard=YES[ok])
            self._line(node, "allowed" if ok else "held", d.get("reason"), instead=d.get("instead") or "")

    def _on_integrity_suspect(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        node = self._where(flow, op)
        if node:
            self._put("node", node, alert=True)
            self._line(node, "alert", ", ".join(sorted({str(f.get("kind") or f.get("rule") or "") for f in d.get("findings") or []
                                                        if isinstance(f, dict)})))

    def _on_agent_inline(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "inline", d.get("reason"))

    def _on_rag_round(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        said = ", ".join(str(q) for q in d.get("queries") or [])
        node = flow.ops.get(op) or self._done(flow, "recall", "search", name=line_of(said, 160), found=d.get("total"),
                                              t0=self._at)
        self._line(node, "searched", said, found=d.get("total"))
        self._touch(node, d.get("files"), True)

    def _on_rag_answer(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._touch(self._where(flow, op), d.get("files"), True)

    def _on_hook_denied(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "denied", d.get("reason"), tool=d.get("tool"))

    def _on_hook_reminded(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "hook", d.get("note"))

    def _on_desktop_command(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._line(self._where(flow, op), "desktop", f"{d.get('op')} {as_text(d.get('args'))}")

    # -- a person: asked, answering, adding -----------------------------------------------------------------------
    def _ask(self, flow: _Flow, op: str, **ask: Any) -> None:
        node = self._where(flow, op)
        if node:
            had = self.nodes[node].get("ask") or {"was": self.nodes[node]["status"], "since": self._at}
            self._put("node", node, status="asking", ask={**had, **{k: v for k, v in ask.items() if v not in (None, "")}})

    def _asked(self, flow: _Flow, op: str, code: str, text: Any = "") -> None:
        node = self._where(flow, op)
        if not node:
            return
        ask = self.nodes[node].get("ask")
        if ask:
            now = self.nodes[node]["status"]
            self._put("node", node, ask=None, status=ask.get("was") or "running" if now == "asking" else now)
        self._line(node, code, text)

    def _on_approval_asked(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._ask(flow, op, kind="tool", tool=d.get("tool"), risk=d.get("risk"))

    def _on_approval_request(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._ask(flow, op, kind=d.get("kind"), approval=d.get("id"), prompt=clip(as_text(d.get("prompt")), SHOWN),
                  tool=d.get("tool"), risk=d.get("risk"), options=d.get("options"))

    def _on_approval_answered(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._asked(flow, op, "yes" if d.get("allowed") else "no")

    def _on_approval_expired(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._asked(flow, op, "unanswered")

    _on_approval_withdrawn = _on_question_unanswered = _on_question_withdrawn = _on_approval_expired

    def _on_question_asked(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._ask(flow, op, kind="question", question=d.get("id"), prompt=clip(as_text(d.get("question")), SHOWN),
                  options=d.get("options"))

    def _on_question_answered(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._asked(flow, op, "answered", d.get("answer"))

    def _on_person_said(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._put("run", flow.key, said=[*(self.runs[flow.key].get("said") or []), line_of(d.get("text"), 300)])

    def _on_person_withdrew(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._put("run", flow.key, said=(self.runs[flow.key].get("said") or [])[:-1])

    def _on_person_heard(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        """What the person added reached the work: a node of its own, which what follows comes after."""
        after = self._after(flow)
        root = next(iter(self._flows.values()))
        self._put("run", root.key, said=[])
        node = self._node(flow, op or "words", "human", after, "words", code="words", name=line_of(d.get("text"), 300),
                          status="done", t0=self._at, t1=self._at, step=flow.step)
        if op:
            flow.ops[op] = node
        flow.stage, flow.tail = node, [node]
        if not flow.graph and not d.get("plan"):  # the loop goes on with it; a plan says how it was repaired
            self._change(flow, "person", d.get("text"), [node], at=node)

    def _said(self, flow: _Flow) -> str:
        """The words the plan was last repaired for."""
        return next((str(n.get("name") or "") for n in reversed(list(self.nodes.values()))
                     if n["run"] == flow.key and n.get("code") == "words"), "")

    # == the check, and what is learned ===========================================================================
    def _on_verify(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        passed, issues = d.get("passed"), [line_of(i, 300) for i in d.get("issues") or []]
        self._done(flow, "check", "check", status="done" if passed else "failed", score=d.get("score"), issues=issues,
                   error=line_of(d.get("error"), 300) or None)
        flow.issues = issues

    def _on_checklist(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "check", "check", status="failed" if d.get("status") == "fail" else "done", score=d.get("score"),
                   passed=d.get("passed"), of=d.get("of"))

    def _on_verify_skipped(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._put("run", flow.key, unchecked=line_of(d.get("reason"), 200))

    def _on_answer_linked(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if flow.stage and self.nodes[flow.stage].get("code") == "reword":
            self._put("node", flow.stage, code="links", links=d.get("links"), why=d.get("why"))

    def _on_skill_created(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "learn", "skill", name=d.get("skill"), steps=d.get("ops"))

    def _on_skill_refined(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        self._done(flow, "learn", "skill", name=d.get("skill"), steps=d.get("ops"), version=d.get("version"))

    def _on_skill_exists(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if flow.learned:
            self._end(flow.learned, "skipped", name=d.get("skill"), why="exists")

    # == other ways of doing the same task ========================================================================
    def _on_ways_start(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        flow.ways["before"] = self._done(flow, "way", "before", out=clip(as_text(d.get("answer")), SHOWN), t0=self._at,
                                         why=line_of(d.get("out")))  # (why it gave none, when it gave none)

    def _on_ways_proposed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        after = self._after(flow)
        made = []
        for w in d.get("ways") or []:
            side = str(w.get("side") or "")
            flow.ways[side] = self._node(flow, side, "way", after, code=side, name=w.get("change"))
            made.append(flow.ways[side])
        if made:
            flow.stage, flow.tail = "", made

    def _on_ways_try(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        side, child = str(d.get("id") or ""), self._flows.get(str(d.get("run") or ""))
        if side not in flow.ways:
            flow.ways[side] = self._node(flow, side, "way", self._after(flow), code=side, name=d.get("change"))
            flow.stage, flow.tail = "", [flow.ways[side]]
            self._change(flow, side, d.get("change"), [flow.ways[side]])
        self._start(flow.ways[side])
        if child is not None:
            self._put("run", child.key, **{"in": flow.ways[side]})

    def _on_ways_composed(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        for side, verdict in (d.get("verdicts") or {}).items():
            if side in flow.ways:
                self._put("node", flow.ways[side], verdict=verdict, why=line_of((d.get("why") or {}).get(side)))
        if flow.stage and self.nodes[flow.stage].get("code") == "compare":
            self._put("node", flow.stage, decision=d.get("decision"))

    def _on_ways_chosen(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if str(d.get("id")) in flow.ways:
            self._put("node", flow.ways[str(d["id"])], chosen=True)

    def _on_ways_done(self, flow: _Flow, op: str, d: dict[str, Any]) -> None:
        if str(d.get("chosen")) in flow.ways:
            self._put("node", flow.ways[str(d["chosen"])], chosen=True)
        for t in d.get("tries") or []:  # (the one made of two is judged by nobody: it is there to be chosen)
            if str(t.get("id")) in flow.ways and t.get("verdict"):
                self._put("node", flow.ways[str(t["id"])], verdict=t["verdict"])
        if flow.stage and self.nodes[flow.stage].get("code") == "choose":
            self._put("node", flow.stage, why=line_of(d.get("why")))


class Reader:
    """The graph of a run tree read from the store, whichever process does the work: ``news`` is what has changed since
    it was last asked."""

    PAGE = 2000  # events read at a time

    def __init__(self, engine: "Engine", root: str) -> None:
        self.engine, self.root = engine, root
        self.graph, self.last = OpGraph(), 0

    def news(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        while True:
            events = self.engine.events.of_tree(self.root, after=self.last, limit=self.PAGE)
            for ev in events:
                out += self.graph.take(ev)
                self.last = ev["id"]
            if len(events) < self.PAGE:
                break
        for p in out:
            if p.get("node", {}).get("kind") == "answer" and self.graph.ended:  # an event has the beginning of an answer
                whole, had = as_text((self.engine.runs.get(self.root) or {}).get("output")), str(p["node"].get("out") or "")
                if whole.startswith(had.rstrip("…")):
                    p["node"]["out"] = self.graph.nodes[p["node"]["id"]]["out"] = whole
        return out


def _stage_of(purpose: str) -> tuple[str, str]:
    """The kind and code of the stage a model call of this purpose is."""
    return STAGES.get(purpose) or STAGES.get(purpose.split(".")[0]) or ("llm", purpose)


def _look(o: dict[str, Any]) -> dict[str, Any]:
    """What a node shows of an operation (``Op.brief``)."""
    return {"kind": str(o.get("kind") or "llm"), **{k: o.get(k) for k in ("name", "does", "what", "strategy", "when", "until")},
            "each": o.get("foreach")}


def _old_shape(graph: dict[str, Any]) -> dict[str, Any]:
    """The shape of a plan's own graph (``SkillGraph.to_dict``), for a trace whose events tell none."""
    from .skills.ir import SkillGraph

    return SkillGraph.from_dict(graph).shape() if graph.get("ops") else {}
