"""The skill graph's unit: a graph of operations (the IR every plan, skill and realized run shares).

Operation kinds:

* ``llm``   — one reasoning step; inside, it runs its own reasoning graph (``direct``/``cot``/``tot``/``got``/
  ``heavy``/``sc``);
* ``tool``  — one tool call: a built-in, an MCP server's tool, a declared HTTP API, the engine's memory;
* ``code``  — one deterministic code operation (JSON, text, lists, math, tables);
* ``skill`` — call another skill by name (a sub-graph; skills compose);
* ``agent`` — a sub-agent that plans and runs its own graph: the recursion;
* ``human`` — ask a person and wait for the answer.

Edges: ``data`` (the target waits for the source and may read ``{{source}}``), ``cond`` (the target runs only
when the source's route equals the label), ``error`` (the target runs only if the source failed, reading
``{{error}}``), ``fallback`` (if the source fails, the target runs and its output stands in for the source's).
Loops are per operation: ``until`` with ``max_iter`` repeats an op (a ``skill`` op repeats a whole sub-graph);
``foreach`` maps an op over a list in parallel.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from ..util import as_text, clip
from .expr import REF, refs

OP_KINDS = ("llm", "tool", "code", "skill", "agent", "human")
EDGE_KINDS = ("data", "cond", "error", "fallback")
RESERVED = {"task", "inputs", "item", "index", "iter", "prev", "error", "nodes", "output"}
SPEC_KEYS = ("context", "tools", "role", "check", "mode")
PLAN_KEYS = ("steps", "ops", "edges", "output", "inputs", "more", "remaining")
NOTHING = {"", "none", "null", "start", "begin"}  # an "after" that names no step because there is none before it
_REQUIRED = {"llm": "prompt", "tool": "tool", "code": "code", "skill": "skill", "agent": "task", "human": "prompt"}


class MissingInputs(ValueError):
    """A graph was asked to run without inputs it reads; ``missing`` names them."""

    def __init__(self, what: str, missing: list[str]) -> None:
        super().__init__(needs_inputs(what, missing))
        self.missing = list(missing)


def needs_inputs(what: str, missing: list[str]) -> str:
    """``skill 'digest' needs the input notes, which was not given``."""
    many = len(missing) > 1
    return f"{what} needs the input{'s' if many else ''} {', '.join(missing)}, which {'were' if many else 'was'} " \
           "not given"


def _as_field(key: str, value: Any) -> str:
    """A text field of an op that a model wrote as something else: a list to go over stays a list, lines stay lines."""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        if key == "foreach" and len(value) == 1 and REF.fullmatch(value[0].strip()):
            return value[0].strip()  # ["{{s1}}"]: over what s1 gave
        if key in ("prompt", "task"):
            return "\n".join(value)
    return as_text(value) if isinstance(value, (list, dict)) else str(value)


@dataclass
class Op:
    id: str
    kind: str
    name: str = ""
    prompt: str = ""
    strategy: str = ""
    tool: str = ""
    code: str = ""
    skill: str = ""
    task: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    when: str = ""
    foreach: str = ""
    until: str = ""
    max_iter: int = 1
    retries: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return self.name or self.id

    def templates(self) -> list[Any]:
        return [self.prompt, self.task, self.args, self.inputs, self.foreach]

    def describe(self) -> str:
        body = {"llm": self.prompt, "tool": f"{self.tool} {self.args}", "code": f"{self.code} {self.args}",
                "skill": f"{self.skill} {self.inputs}", "agent": self.task, "human": self.prompt}.get(self.kind, "")
        extra = "".join([f" when[{self.when}]" if self.when else "", f" foreach[{self.foreach}]" if self.foreach
                         else "", f" until[{self.until}]x{self.max_iter}" if self.until else ""])
        return f"{self.id} ({self.kind}) {self.name}: {clip(str(body), 220)}{extra}"

    def brief(self) -> dict[str, Any]:
        """The operation as a picture of the graph needs it (``SkillGraph.shape``): what it is and, in one line, what
        it does."""
        what = {"llm": self.prompt, "tool": _args_line(self.args), "code": _args_line(self.args),
                "skill": _args_line(self.inputs), "agent": self.task, "human": self.prompt}.get(self.kind, "")
        d = {"id": self.id, "kind": self.kind, "name": self.name, "does": self.tool or self.code or self.skill,
             "what": clip(" ".join(str(what).split()), 240), "strategy": self.strategy if self.kind == "llm" else "",
             "foreach": self.foreach, "when": self.when, "until": self.until}
        return {k: v for k, v in d.items() if v or k in ("id", "kind")}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        default = Op(self.id, self.kind)
        return {k: v for k, v in d.items() if k in ("id", "kind") or v != getattr(default, k)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Op":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {k: v for k, v in d.items() if k in known}
        data["id"] = str(d.get("id") or "")
        data["kind"] = str(d.get("kind") or "llm").lower()
        for key in ("args", "inputs", "meta"):
            if not isinstance(data.get(key, {}), dict):
                data[key] = {}
        for key in ("prompt", "strategy", "tool", "code", "skill", "task", "when", "foreach", "until", "name"):
            if key in data and data[key] is None:
                data[key] = ""
            elif key in data and not isinstance(data[key], str):
                data[key] = _as_field(key, data[key])
        try:
            data["max_iter"] = max(1, int(data.get("max_iter") or 1))
            data["retries"] = max(0, min(5, int(data.get("retries") or 0)))
        except (TypeError, ValueError):
            data["max_iter"], data["retries"] = 1, 0
        if data.get("until") and data["max_iter"] <= 1:
            data["max_iter"] = 3
        return cls(**data)


@dataclass
class Edge:
    src: str
    dst: str
    kind: str = "data"
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {"src": self.src, "dst": self.dst, "kind": self.kind}
        if self.label:
            d["label"] = self.label
        return d


@dataclass
class SkillGraph:
    ops: list[Op] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    output: str = ""
    inputs: list[str] = field(default_factory=lambda: ["task"])
    # a plan made in parts: ``more`` says the planner has not planned the whole task yet, ``remaining`` what it
    # said was left. Only a planner's answer opens a graph (``from_plan``); a stored skill or flow never is open.
    more: bool = False
    remaining: str = ""
    # what in a planner's answer does not add up, though the graph read from it may run (``from_plan``): steps written
    # beside the list of steps, a step that waits for one that is not there. The planner is asked once more with it.
    doubts: list[str] = field(default_factory=list, compare=False, repr=False)

    # -- access ----------------------------------------------------------------------------------------
    def op(self, op_id: str) -> Op | None:
        return next((o for o in self.ops if o.id == op_id), None)

    def ids(self) -> list[str]:
        return [o.id for o in self.ops]

    def preds(self, op_id: str, kinds: Iterable[str] = ("data", "cond")) -> list[str]:
        ks = set(kinds)
        return [e.src for e in self.edges if e.dst == op_id and e.kind in ks]

    def succs(self, op_id: str, kinds: Iterable[str] = ("data", "cond")) -> list[str]:
        ks = set(kinds)
        return [e.dst for e in self.edges if e.src == op_id and e.kind in ks]

    def in_edges(self, op_id: str, kinds: Iterable[str]) -> list[Edge]:
        ks = set(kinds)
        return [e for e in self.edges if e.dst == op_id and e.kind in ks]

    def ancestors(self, op_id: str, kinds: Iterable[str] = ("data", "cond")) -> set[str]:
        """Every op the given one depends on, directly or through others."""
        seen: set[str] = set()
        stack = self.preds(op_id, kinds)
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.preds(node, kinds))
        return seen

    def dormant(self, op_id: str) -> bool:
        """Error handlers and fallbacks wait until their source fails."""
        return any(e.dst == op_id and e.kind in ("error", "fallback") for e in self.edges)

    def copy(self) -> "SkillGraph":
        return copy.deepcopy(self)

    def free_refs(self) -> list[str]:
        """Names the templates read that no operation produces and the runtime does not provide: what a caller
        has to give (``{{notes}}`` in a flow that summarises notes), in the order they first appear."""
        ids = set(self.ids())
        found: list[str] = []
        for op in self.ops:
            for ref in sorted(set().union(*[refs(t) for t in op.templates()])):
                if ref not in ids and ref not in RESERVED and ref not in found:
                    found.append(ref)
        return found

    def needs(self) -> list[str]:
        """Every input the graph reads: the declared ones, then the ones its templates read undeclared."""
        declared = list(self.inputs or ["task"])
        return declared + [r for r in self.free_refs() if r not in declared]

    def missing(self, inputs: dict[str, Any]) -> list[str]:
        """The inputs the graph reads that ``inputs`` does not give (the task always counts as given)."""
        return [n for n in self.needs() if n != "task" and n not in inputs]

    # -- structure ---------------------------------------------------------------------------------------
    def normalize(self) -> "SkillGraph":
        """Add the data edges that template references imply; pick the output if none was named."""
        ids = set(self.ids())
        have = {(e.src, e.dst) for e in self.edges}
        for op in self.ops:
            for ref in sorted(set().union(*[refs(t) for t in op.templates()]) | _cond_refs(op)):
                if ref in ids and ref != op.id and (ref, op.id) not in have:
                    self.edges.append(Edge(ref, op.id, "data"))
                    have.add((ref, op.id))
        if not self.output or self.output not in ids:
            order = self.topo()
            candidates = [o for o in order if not self.dormant(o)]
            self.output = (candidates or order or [""])[-1]
        return self

    def topo(self) -> list[str]:
        """Op ids in dependency order over data/cond edges (stable: ties keep the listed order)."""
        index = {o.id: i for i, o in enumerate(self.ops)}
        indeg = {o.id: 0 for o in self.ops}
        for e in self.edges:
            if e.kind in ("data", "cond", "error", "fallback") and e.dst in indeg and e.src in indeg:
                indeg[e.dst] += 1
        ready = sorted([i for i, d in indeg.items() if d == 0], key=index.get)
        out: list[str] = []
        while ready:
            node = ready.pop(0)
            out.append(node)
            for e in self.edges:
                if e.src == node and e.dst in indeg:
                    indeg[e.dst] -= 1
                    if indeg[e.dst] == 0:
                        ready.append(e.dst)
                        ready.sort(key=index.get)
        return out

    def validate(self, *, tools: Iterable[str] | None = None, skills: Iterable[str] | None = None,
                 code: Iterable[str] | None = None, can_delegate: bool = True, max_ops: int | None = None
                 ) -> list[str]:
        problems: list[str] = []
        if not self.ops:
            return ["the graph has no operations"]
        if max_ops and len(self.ops) > max_ops:
            problems.append(f"{len(self.ops)} operations; the limit is {max_ops}")
        seen = set()
        for op in self.ops:
            if not op.id:
                problems.append("an operation has no id")
            elif op.id in seen:
                problems.append(f"duplicate id {op.id}")
            elif op.id in RESERVED:
                problems.append(f"{op.id} is a reserved name; use another id")
            seen.add(op.id)
            if op.kind not in OP_KINDS:
                problems.append(f"{op.id}: unknown kind {op.kind!r} (use {', '.join(OP_KINDS)})")
                continue
            need = _REQUIRED[op.kind]
            if not getattr(op, need):
                problems.append(f"{op.id}: a {op.kind} operation needs '{need}'")
            if op.kind == "tool" and tools is not None and op.tool and op.tool not in set(tools):
                problems.append(f"{op.id}: unknown tool {op.tool!r}")
            if op.kind == "skill" and skills is not None and op.skill and op.skill not in set(skills):
                problems.append(f"{op.id}: unknown skill {op.skill!r}")
            if op.kind == "code" and code is not None and op.code and op.code not in set(code):
                problems.append(f"{op.id}: unknown code op {op.code!r}")
            if op.kind == "agent" and not can_delegate:
                problems.append(f"{op.id}: delegation to a sub-agent is not available at this depth")
        for e in self.edges:
            if e.src not in seen or e.dst not in seen:
                problems.append(f"edge {e.src}->{e.dst} refers to a missing operation")
            if e.kind not in EDGE_KINDS:
                problems.append(f"edge {e.src}->{e.dst}: unknown kind {e.kind!r}")
            if e.kind == "cond" and not e.label:
                problems.append(f"edge {e.src}->{e.dst}: a cond edge needs a label")
        if len(self.topo()) != len(self.ops):
            problems.append("the graph has a cycle (use 'until'/'max_iter' on an operation for loops)")
        if self.output and self.output not in seen:
            problems.append(f"the output {self.output!r} is not an operation")
        return problems

    # -- (de)serialization -----------------------------------------------------------------------------
    def shape(self) -> dict[str, Any]:
        """The graph as its trace tells it whenever it starts or changes (``graph.start``, ``plan.extended``,
        ``plan.revised``, ``repair``): every operation in one line, the edges and the output. The picture of a run is
        drawn from these (``opgraph``), so each says the whole graph as it now stands, not what changed in it."""
        return {"ops": [o.brief() for o in self.ops], "output": self.output,
                "edges": [[e.src, e.dst] if e.kind == "data" else [e.src, e.dst, e.kind, e.label] for e in self.edges]}

    def to_dict(self) -> dict[str, Any]:
        d = {"ops": [o.to_dict() for o in self.ops], "edges": [e.to_dict() for e in self.edges],
             "output": self.output, "inputs": list(self.inputs)}
        if self.more:  # a trace shows a plan that stopped before its last part
            d["more"], d["remaining"] = True, self.remaining
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SkillGraph":
        ops = [Op.from_dict(o) for o in d.get("ops") or [] if isinstance(o, dict)]
        edges = [Edge(str(e.get("src")), str(e.get("dst")), str(e.get("kind") or "data"), str(e.get("label") or ""))
                 for e in d.get("edges") or [] if isinstance(e, dict)]
        return cls(ops, edges, str(d.get("output") or ""), list(d.get("inputs") or ["task"])).normalize()

    @classmethod
    def from_plan(cls, plan: Any, *, known: Iterable[str] = ()) -> "SkillGraph":
        """A planner's JSON (``{"steps": [...], "output": id, "more": bool, "remaining": text}``) as a graph.

        ``known`` names steps that ran before this part of a plan made in parts: an ``after`` on one of them is
        kept (the edge is resolved when the part joins the graph); any other edge from a step not in the plan is
        dropped."""
        if isinstance(plan, list):
            plan = {"steps": plan}
        if not isinstance(plan, dict):
            return cls()
        if "ops" in plan and "steps" not in plan:
            return cls.from_dict(plan)
        ops, edges = [], []
        steps, doubts = _steps(plan)
        for i, step in enumerate(steps):
            step.setdefault("id", f"s{i + 1}")
            op = Op.from_dict(step)
            for key in SPEC_KEYS:  # a sub-agent's spec: curated context, tool grant, model role, postcondition
                if step.get(key) not in (None, "", []):
                    op.meta[key] = step[key]
            ops.append(op)
            for dep in _as_list(step.get("after")):
                edges.append(Edge(str(dep), op.id, "data"))
            for key, kind in (("on_error", "error"), ("fallback_for", "fallback")):
                for src in _as_list(step.get(key)):
                    edges.append(Edge(str(src), op.id, kind))
            cond = step.get("if_route") or step.get("route")
            if isinstance(cond, dict) and cond.get("from") and cond.get("label"):
                edges.append(Edge(str(cond["from"]), op.id, "cond", str(cond["label"]).lower()))
        declared = plan.get("inputs")  # a flow file may name its inputs; a planner's plan reads the task
        graph = cls(ops, edges, str(plan.get("output") or ""),
                    [str(n) for n in declared] if isinstance(declared, (list, tuple, dict)) and declared else ["task"])
        ids = set(graph.ids()) | set(known)
        doubts += [f"{e.dst} waits for {e.src!r}, which is not a step" for e in graph.edges
                   if e.src not in ids and e.src.lower() not in RESERVED | NOTHING]
        if graph.output and graph.output not in ids:
            doubts.append(f"\"output\" names {graph.output!r}, which is not a step")
        graph.doubts = doubts
        graph.edges = [e for e in graph.edges if e.src in ids]
        graph.more = plan.get("more") is True or str(plan.get("more")).strip().lower() == "true"
        graph.remaining = str(plan.get("remaining") or "").strip() if graph.more else ""
        return graph.normalize()

    @classmethod
    def single(cls, prompt: str = "{{task}}", *, kind: str = "llm", strategy: str = "") -> "SkillGraph":
        if kind == "agent":
            return cls([Op("s1", "agent", name="sub-agent", task=prompt)], [], "s1")
        return cls([Op("s1", kind, name="answer", prompt=prompt, strategy=strategy)], [], "s1")

    # -- views --------------------------------------------------------------------------------------------
    def summary(self, states: dict[str, Any] | None = None) -> str:
        lines = []
        for op in self.ops:
            status = _status_of((states or {}).get(op.id))
            status = f" [{status}]" if status else ""
            deps = self.preds(op.id)
            lines.append(f"{op.describe()}{status}" + (f" after {','.join(deps)}" if deps else ""))
        return "\n".join(lines) + f"\noutput: {self.output}"

    def mermaid(self, states: dict[str, Any] | None = None) -> str:
        shapes = {"llm": '("{}")', "tool": '["{}"]', "code": '[/"{}"/]', "skill": '[["{}"]]', "agent": '{{"{}"}}',
                  "human": '>"{}"]'}
        lines = ["graph TD"]
        for op in self.ops:
            label = f"{op.kind}: {clip(op.label(), 40)}".replace('"', "'")
            status = _status_of((states or {}).get(op.id))
            if status:
                label += f" · {status}"
            lines.append(f"  {op.id}{shapes.get(op.kind, '[{}]').format(label)}")
        arrows = {"data": "-->", "cond": "-.->", "error": "-. error .->", "fallback": "-. fallback .->"}
        for e in self.edges:
            if e.kind == "cond":
                lines.append(f"  {e.src} -.->|{e.label}| {e.dst}")
            else:
                lines.append(f"  {e.src} {arrows.get(e.kind, '-->')} {e.dst}")
        return "\n".join(lines)


def _args_line(args: dict[str, Any]) -> str:
    """Arguments in one short line: the value alone when there is one."""
    if len(args) == 1:
        return str(next(iter(args.values())))
    return ", ".join(f"{k}: {clip(' '.join(str(v).split()), 80)}" for k, v in args.items())


def _steps(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """The steps of a planner's answer, in its order, and what about them is not as it should be. A step written beside
    the list of steps (``{"steps": [{…}], "s2": {…}}``) is one of them: it comes after the step before it unless it
    says otherwise, since what it waited for was lost with its place.
    Regression: a small model closed the list after its first step and wrote the other five beside it; the plan ran as
    one step, the read of the first file, and nothing said that five were lost."""
    given = plan.get("steps")
    if isinstance(given, dict):  # {"s1": {…}, "s2": {…}}: each by its id
        given = [{"id": k, **v} if isinstance(v, dict) else v for k, v in given.items()]
    items = given if isinstance(given, (list, tuple)) else []
    steps, doubts = [dict(s) for s in items if isinstance(s, dict)], []
    strange = [s for s in items if not isinstance(s, dict)]
    if strange:
        doubts.append(f"\"steps\" holds {clip(', '.join(repr(s) for s in strange), 120)}, which is not a step")
    beside = [(k, v) for k, v in plan.items() if k not in PLAN_KEYS and isinstance(v, dict) and v.get("kind")]
    for key, value in beside:
        step = {"id": key, **value}
        if not step.get("after") and steps and not set().union(*[refs(v) for v in step.values()]):
            step["after"] = [str(steps[-1].get("id") or f"s{len(steps)}")]
        steps.append(step)
    if beside:
        doubts.append(f"{', '.join(k for k, _ in beside)}: written beside \"steps\", not in it; put every step in the "
                      "\"steps\" list, each with its own \"after\"")
    return steps, doubts


def _status_of(state: Any) -> str:
    """An op's status from a live ``OpState`` or its stored dict."""
    if state is None:
        return ""
    if isinstance(state, dict):
        return str(state.get("status") or "")
    return str(getattr(state, "status", "") or "")


def _as_list(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _cond_refs(op: Op) -> set[str]:
    import re

    names: set[str] = set()
    for expr in (op.when, op.until):
        names.update(re.findall(r"[A-Za-z_][\w]*", expr or ""))
    return names
