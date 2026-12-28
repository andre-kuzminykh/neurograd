"""What passes between the steps of a graph, read as rows (NG-1702).

A step gives a value. As rows it is: a list, its parts; one record, that one; a text that is JSON, what the JSON is; any
other text or number, one row; nothing, no rows. What *came* to a step is the rows of the steps before it, in the order
of its edges. An edge with a label passes one part of what its source gave, an **exit** (``check -yes-> send``: the part
``yes`` of what ``check`` gave), and nothing when that part is empty. An edge of the kind ``read`` passes no rows: its
target only waits, for it reads the source by its name.

A step takes the rows with ``$input``: ``"foreach": "$input"`` (once for each row), ``"when": "$input"`` (only when there
is one). In a formula (``script``) they stand under the names that people who build processes by hand know: ``$json``
the row the step is at, ``$input.all()`` all that came, ``$('Orders').item`` the row of an earlier step that this one
came from. That last one is why each step's rows remember where they are from (``Rows.origin``).
"""
from __future__ import annotations

import json
import re
from copy import copy
from typing import TYPE_CHECKING, Any, Callable, Iterable, NamedTuple

from ..script.run import Run
from ..script.values import error
from ..script.world import names
from ..util import as_text, clip
from .expr import INPUT, MISSING, REF, lookup

if TYPE_CHECKING:  # pragma: no cover
    from .ir import SkillGraph

AROUND = "$steps"  # the input of a group with what its steps read of the graph around it: rows by the steps' names
RUN = "$run"  # and the one with the zone and the run it belongs to
FAILED = "!"  # the exit of the rows a step could not work on: they go by its edge ``error``
START = "start"  # the code operation a process begins with: what it was started with
UNSAID = "$unsaid"  # the input that says that nobody gave a task: the words that stand for it are only a name
STEPS, SECONDS = 400_000, 5.0  # what one formula may take
ZONE = "zone"  # the setting, and the field of a start: the time zone formulas count in
_JSON = re.compile(r"\s*(?:```(?:json)?\s*(?P<fenced>[\[{].*[\]}])\s*```|(?P<plain>[\[{].*[\]}]))\s*", re.S | re.I)


class Place(NamedTuple):
    """Where a row stands: the step that gave it, by which exit, and which one it is there."""

    step: str
    exit: str
    index: int


class Rows(list):
    """Rows that know where they are from: ``origin`` holds, for each, the places it was made of. Without it a row is
    taken to come from the row of the same number, when as many came as went out, or from the only one that came.
    ``failed``: the rows a step could not work on, each with the number it had and the reason in its field ``error``;
    they go by the edge ``error``. ``note``: what is to be said of them all. ``of``: the same as ``origin`` where only the
    numbers are known, of the rows that the step worked on (a group, one item of a list). ``answer``: what the process
    answers whoever began it, when this step, or one inside it, says so (``rows.answer``)."""

    def __init__(self, rows: Iterable[Any] = (), origin: list[list[Place]] | None = None,
                 failed: list[tuple[int, Any]] | None = None, note: str = "", of: list[list[int]] | None = None,
                 answer: dict[str, Any] | None = None) -> None:
        super().__init__(rows)
        self.origin, self.failed, self.note, self.of, self.answer = origin, failed or [], note, of, answer


class Exits(dict):
    """The rows a step sorted, by the names of its exits, with the ones it could not work on (``Rows.failed``), and the
    answer given inside it (``Rows.answer``)."""

    def __init__(self, exits: Any = (), failed: list[tuple[int, Any]] | None = None, note: str = "",
                 answer: dict[str, Any] | None = None) -> None:
        super().__init__(exits)
        self.failed, self.note, self.answer = failed or [], note, answer


def bare(value: Any) -> tuple[Any, dict[str, Any]]:
    """What a step made, as plain data, and what is known of its rows beside it (``origin``, ``failed``, ``of``,
    ``answer``)."""
    failed, answer = [[i, r] for i, r in getattr(value, "failed", ())], getattr(value, "answer", None)
    if isinstance(value, Rows):
        more = {"origin": value.origin, "failed": failed, "of": value.of, "answer": answer}
        return list(value), {k: v for k, v in more.items() if v}
    if isinstance(value, dict) and (failed or answer or any(isinstance(v, Rows) for v in value.values())):
        more = {what: {k: getattr(v, what) for k, v in value.items() if isinstance(v, Rows) and getattr(v, what) is not None}
                for what in ("origin", "of")}
        return {k: list(v) if isinstance(v, Rows) else v for k, v in value.items()}, \
            {k: v for k, v in {**more, "failed": failed, "answer": answer}.items() if v}
    return value, {}


def knowing(value: Any, about: dict[str, Any]) -> Any:
    """What ``bare`` took apart, put together again as far as the numbers go (``of``): what an item of a list, or the
    last time round of a group, came to before a stop."""
    of, answer = about.get("of"), about.get("answer")
    if isinstance(value, dict) and (isinstance(of, dict) or answer):
        of = of if isinstance(of, dict) else {}
        return Exits({k: Rows(v, of=of.get(k)) if isinstance(v, list) else v for k, v in value.items()}, answer=answer)
    return Rows(value, of=of if isinstance(of, list) else None, answer=answer) \
        if isinstance(value, list) and (isinstance(of, list) or answer) else value


def at_home(value: Any, places: list[Place]) -> Any:
    """What a group gave (``Rows.of``) with the places of the rows it worked on, which are ``places``."""
    def told(r: Any) -> Any:
        if not isinstance(r, Rows) or r.of is None:
            return r
        return Rows(r, [[places[k] for k in of if k < len(places)] for of in r.of] if places else None, r.failed, r.note,
                    answer=r.answer)
    return Exits({k: told(v) for k, v in value.items()}, value.failed, value.note, value.answer) \
        if isinstance(value, Exits) else told(value)


def reply_of(graph: "SkillGraph", states: dict[str, Any]) -> dict[str, Any] | None:
    """What a graph answers whoever began it: the first of the answers its steps gave (``rows.answer``)."""
    return next((a for i in graph.topo() if states[i].status == "done" and (a := states[i].about.get("answer"))), None)


def with_error(row: Any, why: str) -> dict[str, Any]:
    """A row that a step could not work on: as it was, with the reason."""
    return {**(row if isinstance(row, dict) else {"data": row}), "error": why}


def some_failed(failed: int, of: int, why: str, what: str = "rows") -> str:
    """What is said of a step that went on though some of its rows failed."""
    return f"{failed} of {of} {what} failed: {clip(why, 160)}"


def read(value: Any) -> Any:
    """A value as a formula reads it: a text that is JSON (a model's answer, what a tool returned) is what it says."""
    if isinstance(value, str) and (m := _JSON.fullmatch(value)):
        try:
            return json.loads(m.group("fenced") or m.group("plain"))
        except (ValueError, RecursionError):
            return value
    return value


def rows(value: Any) -> list[Any]:
    """A value as rows."""
    value = read(value)
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set, frozenset)):
        return list(value)
    return [] if value is None or isinstance(value, str) and not value.strip() else [value]


def part(value: Any, exit: str) -> Any:
    """One part of what a step gave, by the label of an edge."""
    value = read(value)
    return value.get(exit) if isinstance(value, dict) else None


def zone_of(graph: "SkillGraph", zone: str = "") -> str:
    """The time zone that a graph counts in: its start's own, else the one around it."""
    return next((z for o in graph.ops if o.code == START and (z := str((o.args or {}).get(ZONE) or ""))), zone)


class Flow:
    """What a step of a graph that runs can reach of the others. It is what formulas ask (``script.world.Around``)."""

    def __init__(self, graph: "SkillGraph", states: dict[str, Any], op: str, base: dict[str, Any], zone: str = "",
                 about: dict[str, Any] | None = None, files: Callable[[dict[str, Any]], bytes] | None = None) -> None:
        self.graph, self.states, self.op, self.base, self.files = graph, states, op, base, files
        # the list the step goes over, or the part of it that it takes at once, and how many rows stand before that part
        self.items: list[Any] | None = None
        self.offset = 0
        self.about = {"before": self._before(), **(about or {})}
        self.zone = zone_of(graph, zone)
        self._ids = {**{o.name: o.id for o in reversed(graph.ops) if o.name}, **{o.id: o.id for o in graph.ops}}
        self._gave: dict[tuple[str, str], list[Any]] = {}
        self._places: dict[str, list[Place]] = {}

    def _before(self) -> str:
        edges = self.graph.in_edges(self.op, ("data", "cond"))
        first = self.graph.op(edges[0].src) if edges else None
        return first.label() if first is not None else ""

    def run(self) -> Run:
        """The limits of one formula, and the zone it counts in."""
        return Run(steps=STEPS, seconds=SECONDS, zone=self.zone)

    def file(self, card: dict[str, Any]) -> bytes:
        """What is in a file that a row carries (``$binary.invoice.data``)."""
        if self.files is None:
            raise error("Error", f"what is in {card.get('name') or 'the file'} cannot be read here")
        try:
            return self.files(card)
        except RuntimeError as exc:  # it is gone, or was no file of this run
            raise error("Error", str(exc)) from None

    def over(self, items: list[Any], offset: int = 0) -> "Flow":
        """The same for one part of the list the step goes over."""
        made = copy(self)
        made.items, made.offset = items, offset
        return made

    @property
    def lets(self) -> str:
        """The way of a row that the step cannot work on: ``edge``: by its line ``error``; ``pass``: on, with the reason
        (``Op.on_error``); "": none, and the step fails."""
        op = self.graph.op(self.op)
        return "edge" if self.graph.succs(self.op, ("error",)) else "pass" if op is not None and op.on_error == "pass" else ""

    # -- rows -----------------------------------------------------------------------------------------------------------
    def id_of(self, step: str) -> str | None:
        """A step by its id or by its name."""
        return self._ids.get(step)

    def exits(self, op_id: str) -> list[str]:
        """The exits of what a step gave, when it is one that sorts rows into them."""
        op, st = self.graph.op(op_id), self.states.get(op_id)
        value = read(st.output) if op is not None and st is not None and op.exits() else None
        return list(value) if isinstance(value, dict) else []

    def gave(self, op_id: str, exit: str = "") -> list[Any]:
        """The rows a step gave (by one exit)."""
        key = (op_id, exit)
        if key not in self._gave:
            st = self.states.get(op_id)
            if exit == FAILED:
                self._gave[key] = self._failed(op_id)
                return self._gave[key]
            value = st.output if st is not None and st.status == "done" else None
            exits = [] if exit else self.exits(op_id)
            self._gave[key] = [r for e in exits for r in rows(part(value, e))] if exits else rows(
                part(value, exit) if exit else value)
        return self._gave[key]

    def _failed(self, op_id: str) -> list[Any]:
        """The rows a step could not work on; all that came to it, when it failed as a whole."""
        st = self.states[op_id]
        if st.about.get("failed"):
            return [r for _, r in st.about["failed"]]
        if st.status != "failed":
            return []
        found = [self.gave(p.step, p.exit)[p.index] for p in self.places(op_id)]
        return [with_error(r, st.error) for r in found] or [{"error": st.error}]

    def passed(self, edge: Any) -> bool:
        """Whether an edge that rows go by passed any; one with no label passes whatever its source gave."""
        return not (edge.label and edge.kind == "data") or bool(self.gave(edge.src, edge.label))

    def places(self, op_id: str) -> list[Place]:
        """Where each row that came to a step stands."""
        if op_id not in self._places:
            self._places[op_id] = self._found(op_id)
        return self._places[op_id]

    def _found(self, op_id: str) -> list[Place]:
        op = self.graph.op(op_id)
        over = (op.foreach if op is not None and not op.off else "").strip()
        if over and over != INPUT:
            return self.of(over)
        out: list[Place] = []
        for e in self.graph.in_edges(op_id, ("data", "cond", "error", "fallback")):
            st = self.states.get(e.src)
            if e.kind == "fallback":  # it does the work of a step that failed: what came to that one comes to it
                out += self.places(e.src)
            elif st is not None and (st.status == "done" or e.kind == "error"):
                label = e.label if e.kind == "data" else FAILED if e.kind == "error" else ""
                out += [Place(e.src, label, i) for i in range(len(self.gave(e.src, label)))]
        return out[:1] if op is not None and op.once else out

    def of(self, template: Any) -> list[Place]:
        """Where the rows stand that a template gives when it is one reference to a step: ``{{orders}}``,
        ``{{check.yes}}``, or ``$input``."""
        m = REF.fullmatch(template.strip()) if isinstance(template, str) else None
        if isinstance(template, str) and template.strip() == INPUT or m is not None and m.groups() == (INPUT, ""):
            return self.places(self.op)
        if m is None or m.group(1) not in self.states:
            return []
        src, path = m.group(1), m.group(2)[1:]
        if not path or path in self.exits(src):
            return [Place(src, path, i) for i in range(len(self.gave(src, path)))]
        st = self.states[src]
        value = lookup({src: st.output}, src, path) if st.status == "done" else MISSING
        return [] if value is MISSING else [Place(src, "", 0)] * len(rows(value))

    def unmade(self, template: Any) -> bool:
        """Whether a template is one reference to a step that did not run: its branch was not taken, and it gave no rows."""
        m = REF.fullmatch(template.strip()) if isinstance(template, str) else None
        return m is not None and m.group(1) in self.states and self.states[m.group(1)].status != "done"

    def came(self) -> list[Any]:
        """The rows that came to the step: the list it goes over, or what the steps before it gave."""
        if self.items is not None:
            return self.items
        return [self.gave(p.step, p.exit)[p.index] for p in self.places(self.op)]

    def records(self, step: str) -> list[Any] | None:
        """The rows an earlier step gave, by its id or its name (a step around the group this one is in, too); an input of
        the run by its name; None: neither."""
        op_id = self.id_of(step)
        if op_id is not None:
            st = self.states.get(op_id)
            return self.gave(op_id) if st is not None and st.status == "done" else None
        given = self.base.get("inputs") or {}
        around = (given.get(AROUND) or {}).get(step)
        return around["rows"] if around else rows(given[step]) if step in given else None

    def inside(self, graph: "SkillGraph", env: dict[str, Any], taken: Rows) -> dict[str, Any]:
        """What the steps of a group are given: the rows it works on (``taken``, with their numbers here), and what they
        read of the graph around: values by their names, and of a step's rows the one that each row came from (all of
        them where they are asked for)."""
        values, steps = graph.outside()
        text = json.dumps(graph.to_dict(), ensure_ascii=False)
        around = {}
        for step in steps:
            if (found := self.records(step)) is None:
                continue
            at = [self.paired(step, of[0]) if of else 0 if len(found) == 1 else None for of in taken.of or []]
            name = re.escape(json.dumps(json.dumps(step, ensure_ascii=False)[1:-1], ensure_ascii=False)[1:-1])
            if not re.search(r"\$\(\s*(?:'|`|\\\")" + name + r"(?:'|`|\\\")\s*\)\s*\??\.\s*(?!item\b)", text) and "$items" not in text:
                only = sorted({i for i in at if i is not None})
                found, at = [found[i] for i in only], [None if i is None else only.index(i) for i in at]
            around[step] = {"rows": found, "paired": at}
        return {**{v: env[v] for v in values if v in env}, "rows": list(taken), **({AROUND: around} if around else {}),
                RUN: {"zone": self.zone, "about": {k: v for k, v in self.about.items() if k != "before"}}}

    # -- where a row is from ----------------------------------------------------------------------------------------------
    def origin(self, place: Place) -> list[Place]:
        """The rows a row was made of."""
        about, i = self.states[place.step].about, place.index
        came = self.places(place.step)
        if place.exit == FAILED:
            at = about["failed"][i][0] if about.get("failed") else i
            return [came[at]] if at < len(came) else []
        made = about.get("origin")
        if isinstance(made, dict):  # of every exit; read as a whole, they stand one after another
            made = made.get(place.exit) if place.exit else [p for e in self.exits(place.step) for p in made.get(e) or []]
        if made is not None:
            return [Place(*p) for p in made[i]] if i < len(made) else []
        if len(came) == 1:
            return came
        return [came[i]] if i < len(came) == len(self.gave(place.step, place.exit)) else []

    def paired(self, step: str, index: int) -> int | None:
        """Which row of an earlier step the step's row ``index`` came from: gone back over from row to row. A step that
        gave one row gave that one."""
        target, came = self.id_of(step), self.places(self.op)
        index += self.offset
        around = ((self.base.get("inputs") or {}).get(AROUND) or {}).get(step) if target is None else None
        if around:  # a step around the group: its row is told for each row the group began with
            target = next((o.id for o in self.graph.ops if o.code == START), None)
        found = self.back(target, came[index]) if target is not None and 0 <= index < len(came) else None
        if around and found is not None and found < len(around["paired"]):
            found = around["paired"][found]
        elif around:
            found = None
        return found if found is not None else 0 if len(self.records(step) or ()) == 1 else None

    def back(self, target: str, place: Place) -> int | None:
        """Which row of the step ``target`` the one that stands at ``place`` came from, gone back over from row to row."""
        at, seen = [place], set()
        while at:
            for p in at:
                if p.step == target:
                    exits = self.exits(target)
                    before = exits[:exits.index(p.exit)] if p.exit in exits else []
                    return p.index + sum(len(self.gave(target, e)) for e in before)
            seen.update(at)
            at = [q for p in at for q in self.origin(p) if q not in seen]
        return None

    def left(self) -> Any:
        """What a group gives, with the numbers of the rows it began with that each row came from: the rows of its output,
        or, where that sorts them into exits, the rows of each. For the flow of a graph that ran to its end, at its
        output."""
        start = next((o.id for o in self.graph.ops if o.code == START), "")

        def known(exit: str) -> Rows:
            found = self.gave(self.op, exit)
            back = [self.back(start, Place(self.op, exit, i)) for i in range(len(found))]
            return Rows(found, of=[[] if i is None else [i] for i in back])
        exits = self.exits(self.op)
        return Exits({e: known(e) for e in exits}) if exits else known("")


class Plain:
    """What a formula reaches where no graph runs: the names it was given (a test, a tool's own text)."""

    about: dict[str, Any] = {}
    op = lets = ""

    def __init__(self, env: dict[str, Any]) -> None:
        self.env = env
        self.items: list[Any] | None = None

    def over(self, items: list[Any], offset: int = 0) -> "Plain":
        made = copy(self)
        made.items = items
        return made

    def places(self, op_id: str) -> list[Place]:
        return []

    def of(self, template: Any) -> list[Place]:
        return []

    def unmade(self, template: Any) -> bool:
        return False

    def run(self) -> Run:
        return Run(steps=STEPS, seconds=SECONDS)

    def came(self) -> list[Any]:
        if self.items is not None or "item" not in self.env:
            return self.items or []
        index = self.env.get("index")
        return [None] * (index if isinstance(index, int) else 0) + [self.env["item"]]  # the others are not known

    def records(self, step: str) -> list[Any] | None:
        return rows(self.env[step]) if step in self.env else None

    def paired(self, step: str, index: int) -> int | None:
        found = self.records(step) or []
        return index if index < len(found) else 0 if len(found) == 1 else None


def world(env: dict[str, Any], run: Run, **more: Any) -> Any:
    """The names of a formula in a step whose names are ``env``: the step's own, a text that is JSON read as what it
    says, and those of ``script.world``."""
    around = env.get("$") or Plain(env)
    index = env.get("index")
    given: dict[str, Any] = {}
    later: dict[str, Callable[[], Any]] = {}
    for k, v in env.items():
        if k == "$":
            continue
        if isinstance(v, str) and _JSON.fullmatch(v):
            later[k] = lambda v=v: read(v)
        else:
            given[k] = v
    made = names(around, index if isinstance(index, int) else 0, run, given, **more)
    for k, f in later.items():
        if not dict.__contains__(made, k):
            made.later.setdefault(k, f)
    return made


def shown(value: Any, lenient: bool = False) -> str:
    """What a formula came to, as it stands in a text: a record is JSON; nothing is nothing. ``lenient`` (a formula that
    came from elsewhere): a list of plain values is written with commas, as the language does."""
    if value is None:
        return ""
    if lenient and isinstance(value, list) and not any(isinstance(v, (dict, list)) for v in value):
        return ",".join(shown(v) for v in value)
    return as_text(value)
