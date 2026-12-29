"""The skill graph's unit: a graph of operations (the IR every plan, skill and realized run shares).

Operation kinds:

* ``llm``   — one reasoning step; inside, it runs its own reasoning graph (``direct``/``cot``/``tot``/``got``/
  ``heavy``/``sc``);
* ``tool``  — one tool call: a built-in, an MCP server's tool, a declared HTTP API, the engine's memory;
* ``code``  — one deterministic code operation (JSON, text, lists, math, tables);
* ``skill`` — call another skill by name (a sub-graph; skills compose);
* ``agent`` — a sub-agent that plans and runs its own graph: the recursion;
* ``human`` — ask a person and wait for the answer.

Edges: ``data`` (the target waits for the source and may read ``{{source}}``; with a label it takes one part of what the
source gave, an exit: ``check -yes-> send``), ``cond`` (the target runs only when the source's route equals the label),
``read`` (the target only waits: a formula of it names the source, and no rows come by it), ``error`` (the target runs
only if the source failed, reading ``{{error}}``), ``fallback`` (if the source fails, the target runs and its output
stands in for the source's). Loops are per operation: ``until`` with ``max_iter`` repeats an op (a ``skill`` op repeats a
whole sub-graph); ``foreach`` maps an op over a list in parallel.

What passes between the steps can be read as rows (``flow``): ``"foreach": "$input"`` runs a step once for each row that
came, ``"when": "$input"`` only when one did, and a formula in any text (``{{= $json.total * 1.2 }}``) reads the row the
step is at.

A ``skill`` with a ``graph`` of its own and no name is a **group**: steps inside a step, run on the rows it takes, that read
the steps around them by their names. It is how a list is gone over in parts (``foreach``, ``batch``) and how rows go round
until they are done (``again``): a graph itself has no way back.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator

from .. import script
from ..util import as_text, clip
from .expr import FORMULA, INPUT, REF, formulas, named, names, refs, unread
from .form import FormError, schema_of

OP_KINDS = ("llm", "tool", "code", "skill", "agent", "human")
EDGE_KINDS = ("data", "cond", "read", "error", "fallback")
WAITS = ("data", "cond", "read")  # the edges whose source is done before the target begins
PROGRAM = "script"  # the code operation whose argument ``program`` is a program and no text with references
ON_ERROR = ("stop", "pass")  # what a step that goes over a list does with an item that failed (``Op.on_error``)
RESERVED = {"task", "inputs", "item", "index", "iter", "prev", "error", "nodes", "output"}
SPEC_KEYS = ("context", "tools", "role", "check", "mode", "turns")
LOOP_CALLS = ("delegate", "ask_person", "steps")  # what an agent may be given beside tools: the calls of its own loop
OF_SERVER = "mcp__"  # what the tools of a connected server are called by; it may be connected after a process names them
# the settings of a step that make no sense in one an agent uses as a tool: it is made once, when the agent calls it
_AS_A_TOOL = ("foreach", "when", "until", "again", "batch", "gives", "retries", "once", "off", "never_empty", "on_error")
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
PLAN_KEYS = ("steps", "ops", "edges", "output", "inputs", "more", "remaining", "notes")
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
        if key in ("prompt", "task", "system"):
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
    pause: float = 0.0  # seconds before it is tried again, twice as long each time
    batch: int = 0  # how many items of its list it takes at a time (0: one, and the item is it, not a list of one)
    at_once: int = 0  # how many of them run side by side (0: as the harness says)
    pace: float = 0.0  # seconds from the beginning of one of them to the beginning of the next, at least
    # what of it the steps after it read: "" what it made, as it is; "rows": the rows in it, those of every item in one
    # list; another word: a record with it in the field of this name
    gives: str = ""
    never_empty: bool = False  # it gives one empty row when it had something to work on and has no row to give
    once: bool = False  # of the rows that came it takes the first, and no other
    off: bool = False  # a person switched it off: what came to it goes on as it is
    # a group (a ``skill`` with no name): its steps, as a plan or a graph has them. ``again``: the exit whose rows go
    # through it once more, ``max_iter`` times at most
    graph: dict[str, Any] | None = None
    again: str = ""
    # the form of the answer a model or a sub-agent is asked for: a JSON Schema, or an example of the answer. The answer
    # is read and checked by code, and is then a record and no text (``skills.form``)
    form: Any = None
    # of a step that asks a model in a process laid out by hand (``agent.by_hand``): what it is told whatever it works on; the
    # files with the pictures it is shown; the conversation it goes on with: ``{"key": whose, "last": how many exchanges}``
    system: str = ""
    pictures: Any = None
    talk: dict[str, Any] | None = None
    # an item of its list that fails: "stop": the step fails; "pass": its row goes on with the reason in ``error``
    on_error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return self.name or self.id

    def inside(self) -> "SkillGraph | None":
        """The graph of a group."""
        if not self.graph:
            return None
        had = self.__dict__.get("_inside")
        if had is None or had[0] is not self.graph:
            had = self.__dict__["_inside"] = (self.graph, SkillGraph.from_plan(copy.deepcopy(self.graph)))
        return had[1]

    def exits(self) -> list[str]:
        """The exits a step sorts rows into, by the names its edges may bear; [] for one that has none."""
        inside = self.inside()
        if inside is not None:  # those of the last step in it, but for the one that leads round
            last = inside.op(inside.output)
            return [n for n in last.exits() if n != self.again] if last is not None else []
        if self.kind != "code":
            return []
        if self.code == "rows.split":
            named_ = [str(e.get("name") if isinstance(e, dict) else e) for e in self.args.get("exits") or []]
            return named_ + [str(self.args["else"])] if self.args.get("else") else named_
        if self.code == "rows.leave":
            return [str(n) for n in self.args.get("exits") or {}]
        return ["first", "same", "different", "second"] if self.code == "rows.compare" else []

    def held(self) -> list["Op"]:
        """The steps an agent may use as tools (``tools`` of its spec, beside the names of tools), each by its name."""
        given = self.meta.get("tools")
        if self.kind != "agent" or not isinstance(given, list):
            return []
        had = self.__dict__.get("_held")
        if had is None or had[0] is not given:
            had = self.__dict__["_held"] = (given, [_op_of({"kind": "tool", **s, "id": str(s.get("name") or s.get("id") or "")})
                                                    for s in given if isinstance(s, dict)])
        return had[1]

    def asks(self) -> list[dict[str, Any]]:
        """What a model that uses the step as a tool fills in, each thing once: ``$fromAI('city', 'where the client lives')``
        in its fields, its program or its conditions (``script.asked``)."""
        said = [(f, "formula") for t in self.templates() for f in formulas(t)]
        said += [(str(self.args.get("program") or ""), "program")] if self.code == PROGRAM else []
        said += [(c.lstrip()[1:], "formula") for _, c in _conditions(self)]
        found: dict[str, dict[str, Any]] = {}
        for text, kind in said:
            try:
                for one in script.asked(text, kind):
                    found.setdefault(one["name"], one)
            except script.ScriptError:  # (``_unread`` says it)
                continue
        return list(found.values())

    def templates(self) -> list[Any]:
        args = {k: v for k, v in self.args.items() if k != "program"} if self.code == PROGRAM else self.args
        return [self.prompt, self.task, args, self.inputs, self.foreach, self.system, self.pictures, self.talk, self.form,
                *(self.meta.get(k) for k in ("context", "check", "about"))]

    def reads(self) -> tuple[set[str], set[str]]:
        """What the operation names: values by their names (steps by their ids, inputs), and the steps its formulas and
        its program read by an id or a name (``$('Orders')``)."""
        found, steps = names(self.templates())
        said = [(self.args.get("program"), "program")] if self.code == PROGRAM else []
        said += [(c.lstrip()[1:], "formula") for _, c in _conditions(self)]
        for text, kind in said:
            own, others = named(str(text or ""), kind)
            found |= own
            steps |= others
        if (inside := self.inside()) is not None:  # what its steps read and do not have is around it
            own, others = inside.outside()
            found |= own
            steps |= others
        for tool in self.held():
            own, others = tool.reads()
            found |= own
            steps |= others
        return found, steps

    def takes_rows(self) -> bool:
        """Whether the operation takes the rows that come to it, and names other steps only to read them."""
        return INPUT in (self.foreach.strip(), self.when.strip()) or self.code == PROGRAM or bool(self.graph) \
            or self.code.startswith("rows.") or bool(self.reads()[1]) or bool(_conditions(self)) \
            or _has_formula(self.templates()) or any(tool.takes_rows() for tool in self.held())

    def describe(self) -> str:
        body = {"llm": self.prompt, "tool": f"{self.tool} {self.args}", "code": f"{self.code} {self.args}",
                "skill": f"{self.skill} {self.inputs}", "agent": self.task, "human": self.prompt}.get(self.kind, "")
        extra = "".join([f" when[{self.when}]" if self.when else "", f" foreach[{self.foreach}]" if self.foreach
                         else "", f" until[{self.until}]x{self.max_iter}" if self.until else ""])
        return f"{self.id} ({self.kind}) {self.name}: {clip(str(body), 220)}{extra}"

    def brief(self) -> dict[str, Any]:
        """The operation as a picture of the graph needs it (``SkillGraph.shape``): what it is and, in one line, what
        it does."""
        inside = self.inside()
        what = " → ".join(o.label() for o in inside.ops if o.code != "start") if inside is not None else {
            "llm": self.prompt, "tool": _args_line(self.args), "code": _args_line(self.args),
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
        for key in ("prompt", "strategy", "tool", "code", "skill", "task", "when", "foreach", "until", "name", "gives",
                    "on_error", "again", "system"):
            if key in data and data[key] is None:
                data[key] = ""
            elif key in data and not isinstance(data[key], str):
                data[key] = _as_field(key, data[key])
            if key in ("foreach", "when") and (m := REF.fullmatch(data.get(key, "").strip())) and m.groups() == (INPUT, ""):
                data[key] = INPUT  # {{$input}}: the same rows, written as they are in the other fields
        data["form"], data["pictures"] = data.get("form") or None, data.get("pictures") or None
        talk = data.get("talk")
        data["talk"] = {"key": talk} if isinstance(talk, str) and talk else talk if isinstance(talk, dict) and talk else None
        data["graph"] = data["graph"] if isinstance(data.get("graph"), dict) and data["graph"] else None
        for key in ("never_empty", "once", "off"):
            data[key] = data.get(key) is True
        try:
            data["max_iter"] = max(1, int(data.get("max_iter") or (100 if data.get("again") else 1)))
            data["retries"] = max(0, min(5, int(data.get("retries") or 0)))
        except (TypeError, ValueError):
            data["max_iter"], data["retries"] = 1, 0
        for key, read in (("pause", float), ("pace", float), ("batch", int), ("at_once", int)):
            try:
                data[key] = max(read(0), read(data.get(key) or 0))
            except (TypeError, ValueError):
                data[key] = read(0)
        if data.get("on_error") not in ON_ERROR:
            data["on_error"] = ""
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
    # what a person wrote on the board beside the steps: ``[{"text", "at", "size"}]``. The engine reads none of it
    notes: list[dict[str, Any]] = field(default_factory=list)
    # a person laid it out (a process put together by hand, a flow file): its steps that ask a model are told what that
    # person wrote, and nothing of the engine's own (``agent.by_hand``), in every run of it and of what is made from it
    by_hand: bool = False
    # what in a planner's answer does not add up, though the graph read from it may run (``from_plan``): steps written
    # beside the list of steps, a step that waits for one that is not there. The planner is asked once more with it.
    doubts: list[str] = field(default_factory=list, compare=False, repr=False)

    # -- access ----------------------------------------------------------------------------------------
    def op(self, op_id: str) -> Op | None:
        return next((o for o in self.ops if o.id == op_id), None)

    def ids(self) -> list[str]:
        return [o.id for o in self.ops]

    def every(self) -> Iterator[Op]:
        """Its operations and those that stand in them: the steps of a group, the steps an agent uses as tools. What asks
        whether a graph does something (acts, reads the world, calls a skill) asks these."""
        todo = list(self.ops)
        while todo:
            op = todo.pop(0)
            yield op
            inside = op.inside()
            todo += [*(inside.ops if inside is not None else ()), *op.held()]

    def preds(self, op_id: str, kinds: Iterable[str] = WAITS) -> list[str]:
        ks = set(kinds)
        return [e.src for e in self.edges if e.dst == op_id and e.kind in ks]

    def succs(self, op_id: str, kinds: Iterable[str] = WAITS) -> list[str]:
        ks = set(kinds)
        return [e.dst for e in self.edges if e.src == op_id and e.kind in ks]

    def in_edges(self, op_id: str, kinds: Iterable[str]) -> list[Edge]:
        ks = set(kinds)
        return [e for e in self.edges if e.dst == op_id and e.kind in ks]

    def ancestors(self, op_id: str, kinds: Iterable[str] = WAITS) -> set[str]:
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
        labels = {o.name for o in self.ops}
        found: list[str] = []
        for op in self.ops:
            own, steps = op.reads()
            for ref in sorted(own | {s for s in steps if s not in labels}):
                if ref not in ids and ref not in RESERVED and ref not in found:
                    found.append(ref)
        return found

    def outside(self) -> tuple[set[str], set[str]]:
        """What the steps of a group read and do not have: values by their names, and steps by theirs."""
        ids = set(self.ids())
        labels = ids | {o.name for o in self.ops}
        read = [op.reads() for op in self.ops]
        return {r for own, _ in read for r in own if r not in ids and r not in RESERVED}, \
            {s for _, steps in read for s in steps if s not in labels}

    def needs(self) -> list[str]:
        """Every input the graph reads: the declared ones, then the ones its templates read undeclared."""
        declared = list(self.inputs or ["task"])
        return declared + [r for r in self.free_refs() if r not in declared]

    def missing(self, inputs: dict[str, Any]) -> list[str]:
        """The inputs the graph reads that ``inputs`` does not give (the task always counts as given)."""
        return [n for n in self.needs() if n != "task" and n not in inputs]

    # -- structure ---------------------------------------------------------------------------------------
    def normalize(self) -> "SkillGraph":
        """Add the edges that references imply; pick the output if none was named. A step that takes the rows of the
        edges drawn to it reads the others by name: what it names and does not come after yet it waits for, no more
        (``read``)."""
        ids = set(self.ids())
        by_name = {o.name: o.id for o in reversed(self.ops) if o.name}
        have = {(e.src, e.dst) for e in self.edges}
        drawn = {e.dst for e in self.edges if e.kind != "read"}
        for op in self.ops:
            own, steps = op.reads()
            only_read = op.id in drawn and op.takes_rows()
            for ref in sorted(own | _cond_refs(op)) + sorted(steps):
                src = ref if ref in ids else by_name.get(ref, "") if ref in steps else ""
                if not src or src == op.id or (src, op.id) in have:
                    continue
                if only_read and (src in self.ancestors(op.id) or op.id in self.ancestors(src)):
                    continue  # it is before it anyway; or after it, and then the formula says so when it is counted
                self.edges.append(Edge(src, op.id, "read" if only_read else "data"))
                have.add((src, op.id))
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
            if e.kind in EDGE_KINDS and e.dst in indeg and e.src in indeg:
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
        """What of the graph cannot be. In one that a person laid out, what they name must be there: also each tool an
        agent is given (a planner's slip in that list costs nothing, and is not worth asking it again)."""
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
            inside = op.inside() if op.kind == "skill" else None
            if inside is not None:
                inside.by_hand = self.by_hand
                problems += [f"{op.id}/{why}" for why in inside.doubts + inside.validate(
                    tools=tools, skills=skills, code=code, can_delegate=can_delegate)]
                last = inside.op(inside.output)
                if op.again and (last is None or op.again not in last.exits()):
                    problems.append(f"{op.id}: its rows are to go round by the exit {op.again!r}, which its last step "
                                    f"({inside.output}) does not have")
            elif not getattr(op, need):
                problems.append(f"{op.id}: a {op.kind} operation needs '{need}'")
            if op.kind == "tool" and tools is not None and op.tool and op.tool not in set(tools) and \
                    not (self.by_hand and op.tool.startswith(OF_SERVER)):
                problems.append(f"{op.id}: unknown tool {op.tool!r}")
            if op.kind == "skill" and skills is not None and op.skill and op.skill not in set(skills):
                problems.append(f"{op.id}: unknown skill {op.skill!r}")
            if op.kind == "code" and code is not None and op.code and op.code not in set(code):
                problems.append(f"{op.id}: unknown code op {op.code!r}")
            if op.kind == "agent" and not can_delegate:
                problems.append(f"{op.id}: delegation to a sub-agent is not available at this depth")
            problems += [f"{op.id}: {why}" for why in _unread(op)]
            problems += [f"{op.id}: {why}" for why in _bad_tools(op, tools if self.by_hand else None)]
            for tool in op.held():
                problems += [f"{op.id}/{why}" for why in SkillGraph([tool], [], tool.id, by_hand=self.by_hand).validate(
                    tools=tools, skills=skills, code=code, can_delegate=can_delegate)]
            if op.form is not None and not (isinstance(op.form, str) and FORMULA in op.form):
                try:
                    schema_of(op.form)
                except FormError as exc:
                    problems.append(f"{op.id}: {exc}")
        exits = {op.id: op.exits() for op in self.ops}
        for e in self.edges:
            if e.src not in seen or e.dst not in seen:
                problems.append(f"edge {e.src}->{e.dst} refers to a missing operation")
            elif e.kind == "data" and e.label and exits[e.src] and e.label not in exits[e.src]:
                problems.append(f"{e.dst} takes the exit {e.label!r} of {e.src}, which has {', '.join(exits[e.src])}")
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
                "edges": [[e.src, e.dst] if e.kind == "data" and not e.label else [e.src, e.dst, e.kind, e.label]
                          for e in self.edges]}

    def to_dict(self) -> dict[str, Any]:
        d = {"ops": [o.to_dict() for o in self.ops], "edges": [e.to_dict() for e in self.edges],
             "output": self.output, "inputs": list(self.inputs)}
        if self.notes:
            d["notes"] = [dict(n) for n in self.notes]
        if self.by_hand:
            d["by_hand"] = True
        if self.more:  # a trace shows a plan that stopped before its last part
            d["more"], d["remaining"] = True, self.remaining
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SkillGraph":
        ops = [Op.from_dict(o) for o in d.get("ops") or [] if isinstance(o, dict)]
        edges = [Edge(str(e.get("src")), str(e.get("dst")), str(e.get("kind") or "data"), str(e.get("label") or ""))
                 for e in d.get("edges") or [] if isinstance(e, dict)]
        return cls(ops, edges, str(d.get("output") or ""), list(d.get("inputs") or ["task"]), notes=_notes(d),
                   by_hand=d.get("by_hand") is True).normalize()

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
            op = _op_of(step)
            ops.append(op)
            for dep in _as_list(step.get("after")):
                src, dot, exit = str(dep).partition(".")  # "check.yes": by the exit "yes" of the step "check"
                by_exit = bool(dot) and any(str(s.get("id")) == src for s in steps)
                edges.append(Edge(src, op.id, "data", exit) if by_exit else Edge(str(dep), op.id, "data"))
            for key, kind in (("on_error", "error"), ("fallback_for", "fallback")):
                for src in _as_list(step.get(key)):
                    if key == "on_error" and src in ON_ERROR and not any(str(s.get("id")) == src for s in steps):
                        op.on_error = src  # what it does with a failure of its own (``Op.on_error``), and no step
                        continue
                    edges.append(Edge(str(src), op.id, kind))
            cond = step.get("if_route") or step.get("route")
            if isinstance(cond, dict) and cond.get("from") and cond.get("label"):
                edges.append(Edge(str(cond["from"]), op.id, "cond", str(cond["label"]).lower()))
        declared = plan.get("inputs")  # a flow file may name its inputs; a planner's plan reads the task
        graph = cls(ops, edges, str(plan.get("output") or ""),
                    [str(n) for n in declared] if isinstance(declared, (list, tuple, dict)) and declared else ["task"],
                    notes=_notes(plan))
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
        arrows = {"data": "-->", "read": "-. reads .->", "error": "-. error .->", "fallback": "-. fallback .->"}
        for e in self.edges:
            if e.label:
                lines.append(f"  {e.src} {'-.->' if e.kind == 'cond' else '-->'}|{e.label}| {e.dst}")
            else:
                lines.append(f"  {e.src} {arrows.get(e.kind, '-->')} {e.dst}")
        return "\n".join(lines)


def _op_of(step: dict[str, Any]) -> Op:
    """A step as a plan has it: a sub-agent's spec (its context, its tools, the role of its model, its postcondition) and
    what a tool is ``about`` stand beside its other fields. No tools (``[]``) is something said, too."""
    op = Op.from_dict(step)
    for key in (*SPEC_KEYS, "about"):
        if step.get(key) not in (None, "", []) or key == "tools" and step.get(key) == []:
            op.meta[key] = step[key]
    return op


def _bad_tools(op: Op, known: Iterable[str] | None) -> list[str]:
    """What of the tools an agent is given cannot be: a name no tool has (``known``), a step that is not one to be called."""
    given = op.meta.get("tools") if op.kind == "agent" else None
    if not isinstance(given, list):
        return [] if given is None or known is None else [f"its tools are to be a list, not {clip(as_text(given), 60)!r}"]
    out, seen = [], [str(t) for t in given if not isinstance(t, dict)]
    out += [f"its tools name {t!r}, which is not there" for t in seen
            if known is not None and t not in {*known, *LOOP_CALLS} and not t.startswith(OF_SERVER)]
    for tool in op.held():
        if not TOOL_NAME.fullmatch(tool.id) or tool.id in LOOP_CALLS or tool.id.startswith("skill__"):
            out.append(f"a step it uses as a tool needs a name of letters, digits, _ and -, and not {tool.id!r}")
        elif tool.id in seen:
            out.append(f"two of its tools are called {tool.id!r}")
        seen.append(tool.id)
        extra = [k for k in _AS_A_TOOL if getattr(tool, k) != getattr(Op(tool.id, tool.kind), k)]
        out += [f"{tool.id} has {', '.join(extra)}: a step used as a tool is made once each time it is called; "
                "put such steps into a group"] if extra else []
        out += [f"{tool.id}: what the model fills in is called {a['name']!r}; use letters, digits, _ and - only"
                for a in tool.asks() if not TOOL_NAME.fullmatch(a["name"])]
    return out


def _notes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    given = plan.get("notes")
    return [dict(n) for n in given if isinstance(n, dict) and n.get("text")] if isinstance(given, list) else []


def _args_line(args: dict[str, Any]) -> str:
    """Arguments in one short line: the value alone when there is one."""
    if len(args) == 1:
        return _told(next(iter(args.values())))
    return ", ".join(f"{k}: {clip(' '.join(_told(v).split()), 80)}" for k, v in args.items())


def _told(value: Any) -> str:
    """An argument as a person reads it: a formula without its marks, a condition as it is asked, an exit with what
    leads to it, a list and a record without their brackets."""
    if isinstance(value, str):
        text = re.sub(r"\{\{=\??\s*(.*?)\s*\}\}", r"\1", value, flags=re.S)
        return re.sub(r"^=\s*", "", re.sub(r"^\{\{\s*([\w.$-]+)\s*\}\}$", r"\1", text))
    if isinstance(value, dict):
        if "is" in value and "left" in value:
            return " ".join(filter(None, (_told(value["left"]), str(value["is"]), _told(value.get("right", "")))))
        if set(value) in ({"all"}, {"any"}):
            return (" & " if "all" in value else " | ").join(_told(v) for v in next(iter(value.values())))
        if "name" in value and ("where" in value or "value" in value):
            return f"{value['name']}: {_told(value.get('where', value.get('value')))}"
        return ", ".join(f"{k}: {_told(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ("; " if any(isinstance(v, (dict, list)) for v in value) else ", ").join(_told(v) for v in value)
    return json.dumps(value) if value is None or isinstance(value, bool) else str(value)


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
    """The words of the conditions that are no formulas: any of them may name a step."""
    found: set[str] = set()
    for expr in (op.when, op.until):
        if expr and expr.strip() != INPUT and not expr.lstrip().startswith("="):
            found.update(re.findall(r"[A-Za-z_][\w]*", expr))
    return found


def _conditions(op: Op) -> list[tuple[str, str]]:
    """The conditions of an operation that are formulas (``= $json.total > 100``), each with the place it stands in: its
    own, and those that an operation on rows is given (``where``, also of each exit)."""
    def inside(value: Any, place: str) -> list[tuple[str, str]]:
        if isinstance(value, str):
            return [(place, value)]
        if isinstance(value, list):
            return [c for v in value for c in inside(v, place)]
        if isinstance(value, dict):
            return [c for k in ("where", "exits", "all", "any") for c in inside(value.get(k), k if k == "where" else place)]
        return []
    found = [("when", op.when), ("until", op.until)]
    if op.kind == "code" and op.code.startswith("rows."):
        found += inside({k: op.args.get(k) for k in ("where", "exits")}, "where")
    return [(place, c) for place, c in found if c.lstrip().startswith("=")]


def _has_formula(value: Any) -> bool:
    """Whether a template has a formula, or names the rows that came (``{{$input}}``)."""
    if isinstance(value, str):
        return FORMULA in value or INPUT in value and any(m.group(1) == INPUT for m in REF.finditer(value))
    found = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return any(_has_formula(v) for v in found)


def _unread(op: Op) -> list[str]:
    """What of an operation's formulas and program cannot be read, and why."""
    out = [f"a formula cannot be read: {why}" for t in op.templates() if (why := unread(t))]
    for place, text in _conditions(op):
        why = unread(FORMULA + text.lstrip()[1:] + "}}")
        out += [f"the condition '{place}' cannot be read: {why}"] if why else []
    if op.kind == "code" and op.code == PROGRAM:
        try:
            script.reads(str(op.args.get("program") or ""), "program")
        except script.ScriptError as exc:
            out.append(f"the program cannot be read: {exc}")
    return out
