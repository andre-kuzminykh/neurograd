"""A workflow of n8n as it stands in its file: nodes, the lines between them, and the ways round among them put into
groups.

There a line may lead back, and a loop is two nodes far apart that a person joined by hand. A graph of ours has no way
back; what goes round is a group (``skills.ir``). ``fold`` finds each such place and makes one node of it, with a canvas
of its own inside:

* a node that goes over a list in parts (``splitInBatches``), with everything its output ``loop`` leads to;
* any other way round (ask, wait, ask again until it is ready), by the one node where it is entered.

What is in a loop and is also reached past it stands in both places, since there it is run from both.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

FAILED = -1  # the output by which the items leave that a node could not work on
LOOP = "splitInBatches"
# nodes that are not in a file: what a group begins with, where its ways back meet, how it is left
PART, BACK, LEAVE, GROUP = "$part", "$back", "$leave", "$group"
MAIN = "main"


class NotThis(ValueError):
    """The file holds no workflow."""


@dataclass
class Node:
    name: str
    type: str  # without its package: ``set``, ``agent``
    version: float = 1
    has: dict[str, Any] = field(default_factory=dict)  # its parameters
    at: tuple[int, int] | None = None
    off: bool = False
    note: str = ""
    sign: dict[str, str] = field(default_factory=dict)  # the kinds of its credentials, with the names they have there
    settings: dict[str, Any] = field(default_factory=dict)  # what it does with a failure, an empty result, a repeat
    package: str = ""
    inside: "Canvas | None" = None  # of a group
    made: dict[str, Any] = field(default_factory=dict)  # what ``fold`` says of a node that it made


@dataclass(frozen=True)
class Line:
    src: str
    out: int
    dst: str
    into: int = 0


@dataclass
class Canvas:
    name: str = ""
    nodes: dict[str, Node] = field(default_factory=dict)
    lines: list[Line] = field(default_factory=list)
    # what is plugged into a node from below: its model, memory, tools, the form of its answer. By the node's name and
    # the kind of the plug
    parts: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    notes: list[dict[str, Any]] = field(default_factory=list)  # what is written on the board
    settings: dict[str, Any] = field(default_factory=dict)
    pinned: dict[str, list[Any]] = field(default_factory=dict)

    def out_of(self, name: str) -> list[Line]:
        return [l for l in self.lines if l.src == name]

    def into(self, name: str) -> list[Line]:
        return [l for l in self.lines if l.dst == name]

    def reach(self, start: Iterable[str], *, past: str = "") -> set[str]:
        """Every node that lines lead to from ``start`` (which are among them), not through ``past``."""
        after = defaultdict(list)
        for l in self.lines:
            after[l.src].append(l.dst)
        seen: set[str] = set()
        ahead = [n for n in start if n != past]
        while ahead:
            n = ahead.pop()
            if n not in seen:
                seen.add(n)
                ahead += [m for m in after[n] if m != past]
        return seen

    def order(self) -> list[str]:
        """The nodes, each after the ones that lead to it; those side by side as they stand on the board, from the left."""
        left = {n: len({l.src for l in self.into(n) if l.src != n}) for n in self.nodes}
        place = {n: (*(self.nodes[n].at or (0, 0)), i) for i, n in enumerate(self.nodes)}
        ready, out = [n for n, k in left.items() if not k], []
        while ready:
            ready.sort(key=place.get)  # type: ignore[arg-type]
            n = ready.pop(0)
            out.append(n)
            for m in {l.dst for l in self.out_of(n) if l.dst != n}:
                left[m] -= 1
                if not left[m]:
                    ready.append(m)
        return out


def found(data: Any) -> dict[str, Any] | None:
    """The workflow that a file holds, as it is exported there, copied from the board, or as a template comes."""
    for key in ("workflow", "data"):
        if isinstance(data, dict) and "nodes" not in data and isinstance(data.get(key), (dict, list)):
            name, data = data.get("name"), data[key]
            if isinstance(data, dict) and name and not data.get("name"):
                data = {**data, "name": name}
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    return data if isinstance(data, dict) and isinstance(data.get("nodes"), list) and "connections" in data else None


def is_workflow(data: Any) -> bool:
    return found(data) is not None


def read(data: Any) -> Canvas:
    """The workflow of a file, as a board with nodes and lines."""
    if (held := found(data)) is None:
        many = [str(d.get("name") or "?") for d in data if is_workflow(d)] if isinstance(data, list) else []
        raise NotThis("this file holds no workflow of n8n: it has no nodes with connections between them" if not many else
                      f"this file holds {len(many)} workflows, and one is taken at a time: {', '.join(many[:12])}")
    data = held
    board = Canvas(name=str(data.get("name") or ""), settings=_record(data.get("settings")))
    for n in data["nodes"]:
        if not isinstance(n, dict) or not n.get("type"):
            continue
        package, _, kind = str(n["type"]).rpartition(".")
        has = _record(n.get("parameters"))
        at = tuple(int(v) for v in n["position"][:2]) if isinstance(n.get("position"), list) and len(n["position"]) >= 2 \
            and all(isinstance(v, (int, float)) for v in n["position"][:2]) else None
        if kind == "stickyNote":
            board.notes.append({"text": str(has.get("content") or ""), **({"at": list(at)} if at else {}),
                                "size": [int(has.get("width") or 240), int(has.get("height") or 160)]})
            continue
        name = str(n.get("name") or n.get("id") or kind)
        try:
            version = float(n.get("typeVersion") or 1)
        except (TypeError, ValueError):
            version = 1.0
        signs = {str(k): str((v or {}).get("name") or "") if isinstance(v, dict) else str(v or "")
                 for k, v in _record(n.get("credentials")).items()}
        board.nodes[name] = Node(name, kind, version, has, at, bool(n.get("disabled")), str(n.get("notes") or ""), signs,
                                 {k: n[k] for k in ("onError", "continueOnFail", "retryOnFail", "maxTries",
                                                    "waitBetweenTries", "alwaysOutputData", "executeOnce") if k in n}, package)
    for src, kinds in _record(data.get("connections")).items():
        if src not in board.nodes:
            continue
        for kind, outs in _record(kinds).items():
            for out, ends in enumerate(outs if isinstance(outs, list) else []):
                for end in ends if isinstance(ends, list) else []:
                    dst = end.get("node") if isinstance(end, dict) else None
                    if dst not in board.nodes:
                        continue
                    if kind == MAIN:
                        line = Line(src, out, dst, int(end.get("index") or 0))
                        if line not in board.lines:
                            board.lines.append(line)
                    elif src not in (had := board.parts.setdefault(dst, {}).setdefault(kind.removeprefix("ai_"), [])):
                        had.append(src)
    failing = {n.name: outputs(n) for n in board.nodes.values() if n.settings.get("onError") == "continueErrorOutput"}
    board.lines = [replace(l, out=FAILED) if l.out == failing.get(l.src, FAILED) else l for l in board.lines]
    pins = _record(data.get("pinData"))
    board.pinned = {n: [i.get("json", i) if isinstance(i, dict) else i for i in v] for n, v in pins.items()
                    if n in board.nodes and isinstance(v, list)}
    return board


def _record(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def outputs(node: Node) -> int:
    """How many outputs a node has, beside the one for what failed, which comes after them."""
    has = node.has
    if node.type == LOOP:
        return 2 if node.version >= 2 else 1
    if node.type == "switch":
        rules, more = _record(has.get("rules")), _record(has.get("options")).get("fallbackOutput") == "extra"
        if has.get("mode") == "expression":
            return int(has.get("numberOutputs") or has.get("outputsAmount") or 4)
        return len(rules.get("values") or rules.get("rules") or []) + more if node.version >= 3 else 4
    if node.type == "textClassifier":
        return len(_record(has.get("categories")).get("categories") or []) + (
            _record(has.get("options")).get("fallback") == "other")
    if node.type == "sentimentAnalysis":
        return len(str(_record(has.get("options")).get("categories") or "Positive, Neutral, Negative").split(","))
    if node.type == "guardrails":
        return 2 if (has.get("operation") or "classify") == "classify" else 1
    return {"if": 2, "compareDatasets": 4}.get(node.type, 1)


# -- ways round -----------------------------------------------------------------------------------------------------------
def loop_outputs(node: Node) -> tuple[int, int | None]:
    """The outputs of a node that goes over a list: the one with the next part, and the one for when all are done."""
    return (1, 0) if node.version >= 3 else (0, 1) if node.version >= 2 else (0, None)


def fold(board: Canvas, said: dict[str, list[str]] | None = None) -> Canvas:
    """The same with every way round put into a node of its own (``GROUP``), so that no line leads back. ``said``: what a
    person is to know of a node, by its name."""
    said = said if said is not None else {}
    board = replace(board, nodes=dict(board.nodes), lines=[l for l in board.lines if l.src != l.dst or _loops(board, l.src)])
    while True:
        round_ = next(iter(_rounds(board)), None)
        if round_ is None:
            return board
        entries = list(dict.fromkeys(l.dst for l in board.lines if l.dst in round_ and l.src not in round_))
        loops = [n for n in round_ if _loops(board, n)]
        if len(entries) == 1 and entries[0] in loops or not entries and loops:
            _over(board, entries[0] if entries else loops[0], said)
        elif len(entries) <= 1:
            _again(board, round_, entries[0] if entries else min(round_, key=list(board.nodes).index), said)
        else:  # entered from two places: a graph has no such thing
            back = _ways_back(board, entries, round_)
            board.lines = [l for l in board.lines if l not in back]
            for l in back:
                said.setdefault(l.src, []).append(f"the way back from here to {l.dst!r} is left out: what goes round is "
                                                  "entered from two places, which one group cannot be")


def _loops(board: Canvas, name: str) -> bool:
    return board.nodes[name].type == LOOP


def _rounds(board: Canvas) -> list[set[str]]:
    """The parts of a board whose nodes all lead to one another (Tarjan's way, without recursion)."""
    after: dict[str, list[str]] = defaultdict(list)
    for l in board.lines:
        after[l.src].append(l.dst)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    out: list[set[str]] = []
    for root in board.nodes:
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        work = [(root, iter(after[root]))]
        while work:
            n, ahead = work[-1]
            for m in ahead:
                if m not in index:
                    index[m] = low[m] = len(index)
                    stack.append(m)
                    work.append((m, iter(after[m])))
                    break
                if m in stack:
                    low[n] = min(low[n], index[m])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[n])
                if low[n] == index[n]:
                    at = stack.index(n)
                    part, stack[at:] = set(stack[at:]), []
                    if len(part) > 1 or n in after[n]:
                        out.append(part)
    return out


def _ways_back(board: Canvas, entries: list[str], round_: set[str]) -> list[Line]:
    """The lines that lead back when the round is walked from its entries."""
    seen: dict[str, int] = {}
    back: list[Line] = []

    def walk(n: str, on: tuple[str, ...]) -> None:
        seen[n] = 1
        for l in board.out_of(n):
            if l.dst in on or l.dst == n:
                back.append(l)
            elif l.dst in round_ and l.dst not in seen:
                walk(l.dst, (*on, n))
    for e in entries:
        if e not in seen:
            walk(e, ())
    return back


def _over(board: Canvas, loop: str, said: dict[str, list[str]]) -> None:
    """A list gone over in parts: ``loop`` becomes a group with all that its output ``loop`` leads to."""
    node = board.nodes[loop]
    out, _ = loop_outputs(node)
    body = board.reach([l.dst for l in board.out_of(loop) if l.out == out], past=loop)
    starts = [n for n in board.nodes if not board.into(n)]
    kept = [l for l in board.lines if not (l.src == loop and l.out == out)]
    outside = replace(board, lines=kept).reach([*starts, loop])
    inner = Canvas(nodes={loop: Node(loop, PART, at=node.at), BACK: Node(BACK, BACK),
                          **{n: board.nodes[n] for n in board.nodes if n in body}}, settings=board.settings,
                   parts={n: board.parts[n] for n in body if n in board.parts})
    for l in board.lines:
        if l.src == loop and l.out == out:
            inner.lines.append(Line(loop, 0, l.dst, l.into))
        elif l.src in body:
            inner.lines.append(Line(l.src, l.out, BACK) if l.dst == loop else l)
    board.nodes[loop] = replace(node, type=GROUP, inside=fold(inner, said), made={"over": True})
    _take_out(board, body - outside)
    # what it was given in parts is out of it all at once, by its one exit
    board.lines = [replace(l, out=0) if l.src == loop else l for l in board.lines if not (l.src == loop and l.out == out)]


def _again(board: Canvas, round_: set[str], entry: str, said: dict[str, list[str]]) -> None:
    """Nodes that go round until they are done: they become a group, entered at ``entry``; the rows that would go back to
    it go through the group once more, and each way out of the round is an exit."""
    name = _free(board, f"{entry} …")
    inner = Canvas(nodes={PART: Node(PART, PART), LEAVE: Node(LEAVE, LEAVE), **{n: board.nodes[n] for n in board.nodes
                                                                                if n in round_}},
                   settings=board.settings, parts={n: board.parts[n] for n in round_ if n in board.parts})
    came = [l for l in board.lines if l.dst == entry]
    ports = list(dict.fromkeys(l.into for l in came))
    if len(ports) > 1:
        said.setdefault(entry, []).append("what comes to it first and what comes back to it go into different inputs there; "
                                          "here they come together")
    inner.lines = [Line(PART, 0, entry, ports[0] if ports else 0)]
    ways: dict[tuple[str, int], int] = {}  # each way out of the round, with the number of the exit it has
    lines = []
    for l in board.lines:
        if l.src in round_ and l.dst == entry:
            inner.lines.append(Line(l.src, l.out, LEAVE, 0))
        elif l.src in round_ and l.dst in round_:
            inner.lines.append(l)
        elif l.src in round_:
            way = ways.setdefault((l.src, l.out), len(ways) + 1)
            if Line(l.src, l.out, LEAVE, way) not in inner.lines:
                inner.lines.append(Line(l.src, l.out, LEAVE, way))
            lines.append(Line(name, way - 1, l.dst, l.into))
        elif l.dst == entry:
            lines.append(Line(l.src, l.out, name))
        else:
            lines.append(l)
    at = board.nodes[entry].at
    inner.nodes[LEAVE].made = {"ways": [src for src, _ in ways]}
    board.nodes[name] = Node(name, GROUP, at=at, inside=fold(inner, said), made={"again": True, "exits": len(ways)})
    board.lines = lines
    _take_out(board, round_)


def _take_out(board: Canvas, names: set[str]) -> None:
    for n in names:
        board.nodes.pop(n, None)
    board.lines = [l for l in board.lines if l.src not in names and l.dst not in names]


def _free(board: Canvas, name: str) -> str:
    while name in board.nodes:
        name += "…"
    return name
