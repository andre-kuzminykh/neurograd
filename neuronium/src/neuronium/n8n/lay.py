"""The nodes of a workflow of n8n laid out as the steps of a graph here.

What each kind of node becomes stands in ``nodes``, ``request`` and ``minds``; here is what is common to them: the names
and the ids of the steps, the lines between them, the exits, what a node does with a failure, and the report.

A person is told of every node what became of it (``Told``): it works as it is; it works once a service is connected; it is
to be finished by hand (it stands in the graph as a step that stops the run with a message, and its own settings with it);
or it was left out, and why. Where a step does something in another way than the node did, that is said too.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from .. import script
from ..skills.expr import INPUT
from ..skills.flow import START
from ..skills.ir import RESERVED, SkillGraph
from ..util import clip
from . import texts
from .canvas import BACK, FAILED, GROUP, LEAVE, PART, Canvas, Node, fold

READY, CONNECT, FINISH, LEFT_OUT = "ready", "connect", "finish", "left out"
Maker = Callable[[Node, "Laying"], None]
MAKERS: dict[str, Maker] = {}  # what a node becomes, by its type


class CannotBe(ValueError):
    """A node cannot be a step here; the message says why, and it is left for a person to finish."""


@dataclass
class Told:
    """What became of one node."""

    node: str
    type: str
    state: str = READY
    why: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"node": self.node, "type": self.type, "state": self.state, **({"why": self.why} if self.why else {})}


@dataclass
class Needed:
    """A service that the steps sign in to: the name of the connection they use, and what is known of it."""

    name: str
    how: str  # how it signs in: ``bearer``, ``header``, ``basic``, ``query``, ``oauth2``, or the name of an app
    hosts: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    said: str = ""  # the name that it had there

    def line(self) -> str:
        how = {"bearer": "signs with a token (Bearer)", "header": "signs with a header", "basic": "signs with a name and a password",
               "query": "signs with a key in the address", "oauth2": "signs in through a browser (OAuth 2)",
               "mcp": "a server of tools (MCP)"}.get(self.how, f"signs in to {self.how}")
        return f"{self.name}: {how}" + "".join(f", {word} {', '.join(names)}" for word, names in (
            ("at", self.hosts), ("for", [repr(n) for n in self.nodes])) if names)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v}


class Book:
    """What is common to all the graphs of one workflow: the report, the connections, the ids that are free."""

    def __init__(self, board: Canvas) -> None:
        self.board = board
        self.told: dict[str, Told] = {}
        self.needs: dict[str, Needed] = {}
        self.zone = str(board.settings.get("timezone") or "")
        self.zone = "" if self.zone == "DEFAULT" else self.zone
        self.taken = {"items", "item", "json", "binary"} | set(_names_read(board))
        self.inlined: list[str] = []  # the part of the workflow that it calls itself, while that is laid out
        self.used: set[str] = set()  # the nodes plugged into others that these made something of
        self.notes: list[str] = []  # what is to be said of the workflow as a whole

    def tell(self, n: Node, state: str = "", *why: str) -> Told:
        """Adds to what is said of a node. A node that is in the graph twice is said of once."""
        said = self.told.get(n.name) or Told(n.name, n.type)
        self.told[n.name] = said
        order = (READY, LEFT_OUT, CONNECT, FINISH)
        if state and order.index(state) > order.index(said.state):
            said.state = state
        said.why += [w for w in why if w and w not in said.why]
        return said

    def need(self, n: Node, name: str, how: str, host: str = "", said: str = "") -> str:
        """The connection that a node signs with; its name."""
        name = slug(name, "service")
        found = self.needs.setdefault(name, Needed(name, how, said=said))
        for value, had in ((host, found.hosts), (n.name, found.nodes)):
            if value and value not in had:
                had.append(value)
        self.tell(n, CONNECT)
        return name


def maker(*types: str) -> Callable[[Maker], Maker]:
    def kept(f: Maker) -> Maker:
        MAKERS.update(dict.fromkeys(types, f))
        return f
    return kept


def slug(name: str, other: str = "step", most: int = 32) -> str:
    """A word that a step can be called by in a graph: ``Send the letter`` → ``send_the_letter``."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    words = re.sub(r"[^a-z0-9]+", "_", plain).strip("_")
    if len(words) > most:
        words = words[:most].rpartition("_")[0] or words[:most]
    return words if words and not words[0].isdigit() else f"{other}_{words}".rstrip("_")


class Laying:
    """One board laid out as one graph (of a group: the one inside it)."""

    def __init__(self, board: Canvas, book: Book) -> None:
        self.board, self.book = board, book
        self.steps: list[dict[str, Any]] = []
        self.ids: set[str] = set(RESERVED)
        self.exits: dict[tuple[str, int], str] = {}  # the word for "after" of what a node gives by an output
        self.mine: dict[str, list[dict[str, Any]]] = {}  # the steps of a node, in their order
        self.output = ""

    # -- the graph ------------------------------------------------------------------------------------------------------
    def plan(self) -> dict[str, Any]:
        for name in self.board.order():
            node = self.board.nodes[name]
            self._make(node)
            if self.mine.get(name) and not any(k[0] == name for k in self.exits):
                self.exits[name, 0] = self.mine[name][-1]["id"]
        made: dict[str, Any] = {"steps": self.steps}
        if self.output:
            made["output"] = self.output
        return made

    def _make(self, n: Node) -> None:
        self.mine[n.name] = []
        if n.type == GROUP:
            _group(n, self)
            return
        if n.type in (PART, BACK, LEAVE):
            _wall(n, self)
            return
        self.book.tell(n)
        make = MAKERS.get(n.type)
        texts.UNREAD.set(unread := [])
        try:
            if make is None:
                raise CannotBe(f"there is no step for the node {n.type!r} yet")
            make(n, self)
            self._settings(n)
            if unread:
                self.book.tell(n, FINISH, "write in what is meant: " + ", ".join(clip(u, 60) for u in dict.fromkeys(unread)))
        except CannotBe as exc:
            self._unfinished(n, str(exc))
        for step in self.mine[n.name]:
            meta = step.setdefault("meta", {})
            if n.at:
                meta["at"] = list(n.at)
            if n.note:
                meta["note"] = n.note
            if not meta:
                del step["meta"]

    def _unfinished(self, n: Node, why: str) -> None:
        """A node that a person is to finish: a step that stops the run when it comes to it, with the settings it had."""
        for step in self.mine[n.name]:
            self.steps.remove(step)
            self.ids.discard(step["id"])
        self.mine[n.name] = []
        self.book.tell(n, FINISH, why)
        outs = {l.out for l in self.board.out_of(n.name)} - {FAILED}
        self.step(n, "code", code="fail", args={"message": texts.plain(f"{n.name}: this step is to be finished by hand. {_sentence(why)}")},
                  meta={"was": {"type": n.type, "settings": n.has}}, when=INPUT if self.board.into(n.name) else "")
        for out in outs:
            self.exits[n.name, out] = self.mine[n.name][-1]["id"]

    # -- what a maker of steps uses -----------------------------------------------------------------------------------------
    def step(self, n: Node, kind: str, *, name: str | None = None, after: list[str] | None = None, **fields: Any) -> dict[str, Any]:
        """Adds a step of a node. The last one a node adds bears its name, so that formulas find what it gave; the ones
        before it are named after it. ``after``: what it comes after, else the node's own lines (for its first step) or
        the step before it."""
        had = self.mine.setdefault(n.name, [])
        for i, was in enumerate(had):  # it was not the last
            if was["name"] == n.name:
                was["name"] = f"{n.name} ({i + 1})"
        step: dict[str, Any] = {"id": self.free(n.name), "kind": kind, "name": n.name if name is None else name}
        failed: list[str] = []
        if after is None and not had:
            after, failed = self.came(n), self._after_failures(n)
        came = after if after is not None else [had[-1]["id"]]
        if failed:
            step["on_error"] = failed
        elif came:
            step["after"] = came[0] if len(came) == 1 else came
        step.update({k: v for k, v in fields.items() if v not in (None, "", [], {})})
        had.append(step)
        self.steps.append(step)
        return step

    def _settings(self, n: Node) -> None:
        """What a node says of failures, repeats and empty results, said of its steps."""
        said, steps = n.settings, self.mine[n.name]
        if not steps or steps[0].get("code") == START:
            return
        steps[0].update({"once": True} if said.get("executeOnce") else {})
        steps[-1].update({"never_empty": True} if said.get("alwaysOutputData") else {})
        for step in steps:
            if n.off:
                step["off"] = True
            if said.get("retryOnFail") and step["kind"] != "code":
                tries, pause = _number(said.get("maxTries"), 3), _number(said.get("waitBetweenTries"), 1000)
                step["retries"], step["pause"] = int(max(1, min(5, tries - 1))), min(pause, 5000) / 1000
            if said.get("onError") == "continueRegularOutput" or said.get("continueOnFail") and not said.get("onError"):
                step["on_error"] = [*step["on_error"], "pass"] if isinstance(step.get("on_error"), list) else "pass"

    def free(self, name: str) -> str:
        """An id for a step by the name of its node: one that no other step has and no formula reads as a name."""
        word = slug(name)
        word = f"{word}_step" if word in self.book.taken else word
        made, k = word, 1
        while made in self.ids:
            k += 1
            made = f"{word}_{k}"
        self.ids.add(made)
        return made

    def came(self, n: Node, into: int | None = None) -> list[str]:
        """What a node comes after, in the words of ``after``; ``into``: by one of its inputs. The rows that a node could
        not work on are caught by a step of their own when others come to the same place."""
        lines = [l for l in self.board.into(n.name) if into is None or l.into == into]
        out: list[str] = []
        if into is None and self._after_failures(n):
            return out
        for l in sorted(lines, key=lambda l: l.into):
            word = self._failed(l.src) if l.out == FAILED else self.exits.get((l.src, l.out), "")
            if not word and l.out != FAILED and self.mine.get(l.src):
                word = self.exits.get((l.src, 0), "") or self.mine[l.src][-1]["id"]
                self.book.tell(self.board.nodes[l.src], FINISH, f"its output {l.out + 1} is not known here: {n.name!r} takes the first")
            if word and word not in out:
                out.append(word)
        return out

    def _after_failures(self, n: Node) -> list[str]:
        """The steps whose failures are all that leads to a node."""
        lines = self.board.into(n.name)
        if not lines or any(l.out != FAILED or self._fails_whole(l.src) for l in lines):
            return []
        return [s["id"] for src in dict.fromkeys(l.src for l in lines) for s in self.mine.get(src) or []]

    def _fails_whole(self, src: str) -> bool:
        """Whether a node takes all its rows at once: when it fails, there one row says so, and not each of them."""
        last = (self.mine.get(src) or [{}])[-1]
        return not last.get("foreach") and (last.get("kind") == "skill" or last.get("code") == "script" and not last["args"].get("each"))

    def _failed(self, src: str) -> str:
        """The step that takes what a node could not work on."""
        if (src, FAILED) not in self.exits:
            tried = [s["id"] for s in self.mine.get(src) or []]
            if not tried:
                return ""
            made = {"id": self.free(f"{src} failed"), "kind": "code", "code": "rows.same", "name": f"{src}: failed", "on_error": tried,
                    **({"once": True} if self._fails_whole(src) else {})}
            at = self.board.nodes[src].at if src in self.board.nodes else None
            if at:
                made["meta"] = {"at": [at[0] + 110, at[1] + 110]}
            self.steps.append(made)
            self.exits[src, FAILED] = made["id"]
        return self.exits[src, FAILED]

    def input(self, n: Node, into: int, name: str = "") -> str:
        """One of several inputs of a node, as a reference to a step (``{{orders}}``, ``{{check.yes}}``); "" when nothing
        leads to it. Several lines to one input meet in a step of their own."""
        words = self.came(n, into)
        if len(words) > 1:
            met = {"id": self.free(f"{n.name} input {into + 1}"), "kind": "code", "code": "rows.same", "after": words,
                   "name": f"{n.name}: {name or f'input {into + 1}'}"}
            self.steps.append(met)
            words = [met["id"]]
        return "{{" + words[0] + "}}" if words else ""

    def leaves(self, n: Node, exits: Iterable[str]) -> None:
        """The exits of a node's last step, in the order of its outputs there."""
        last = self.mine[n.name][-1]["id"]
        for i, name in enumerate(exits):
            self.exits[n.name, i] = f"{last}.{name}" if name else last

    def rows(self, n: Node, code: str, args: dict[str, Any] | None = None, **more: Any) -> dict[str, Any]:
        """A step that is an operation on all the rows that came."""
        return self.step(n, "code", code=code, args={k: v for k, v in (args or {}).items() if v not in (None, "", [], {})}, **more)

    def tool(self, n: Node, tool: str, args: dict[str, Any], *, each: bool = True, gives: str = "rows", **more: Any) -> dict[str, Any]:
        """A step that calls a tool, once for every row that came."""
        return self.step(n, "tool", tool=tool, args=args, foreach="$input" if each else "", gives=gives, **more)

    def say(self, n: Node, *why: str) -> None:
        self.book.tell(n, "", *why)

    def part(self, n: Node, kind: str) -> list[Node]:
        """What is plugged into a node from below."""
        found = [self.book.board.nodes[m] for m in self.book.board.parts.get(n.name, {}).get(kind, []) if m in self.book.board.nodes]
        self.book.used.update(m.name for m in found)
        return found


def _number(value: Any, other: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return other


def _sentence(text: str) -> str:
    return (text[:1].upper() + text[1:]).rstrip(".") + "."


def _names_read(board: Canvas) -> set[str]:
    """The bare names that formulas and programs read: a step called by one of them would be taken for it."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if k in ("jsCode", "functionCode") and isinstance(v, str):
                    read(v, "program")
                else:
                    walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)
        elif texts.is_counted(value):
            for code, counted in texts.parts(value[1:]):
                if counted:
                    read(code.strip(), "formula")

    def read(code: str, kind: str) -> None:
        try:
            found.update(script.reads(code, kind)[0])
        except script.ScriptError:
            pass
    for n in board.nodes.values():
        walk(n.has)
    return found


# -- groups ---------------------------------------------------------------------------------------------------------------
AGAIN = "again"  # the exit by which rows go round once more
ROUNDS = 1000  # times round at most: there nothing stops a loop that never ends


def _group(n: Node, b: Laying) -> None:
    """A place where the workflow went round, which is a group here (``canvas.fold``)."""
    assert n.inside is not None
    inner = Laying(n.inside, b.book)
    graph = inner.plan()
    if n.made.get("over"):
        node = Node(n.name, "splitInBatches", n.version, n.has)
        b.book.tell(node)
        size = texts.text(n.has.get("batchSize", 1 if n.version >= 3 else 10))
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            b.say(node, f"how many it takes at a time is counted there ({n.has.get('batchSize')}); here it is a number: it was set to 1")
            size = 1
        if (n.has.get("options") or {}).get("reset"):
            b.say(node, "there it can begin its list anew while it goes over it (reset); here it goes over what came once")
        graph["output"] = inner.mine[BACK][-1]["id"]
        b.step(n, "skill", graph=graph, foreach="$input", batch=max(1, int(size)), at_once=1)
        return
    leave = inner.mine[LEAVE][-1]
    graph["output"] = leave["id"]
    b.step(n, "skill", graph=graph, again=AGAIN, max_iter=ROUNDS)
    b.leaves(n, [e for e in leave["args"]["exits"] if e != AGAIN])


def _wall(n: Node, b: Laying) -> None:
    """The steps that a group begins and ends with."""
    if n.type == PART:
        b.step(n, "code", code="start", name=n.name if n.name != PART else "What came")
    elif n.type == BACK:
        b.step(n, "code", code="rows.same", name="All of them")
    else:
        exits: dict[str, Any] = {AGAIN: ["{{" + w + "}}" for w in b.came(n, 0)]}
        for i, src in enumerate(n.made.get("ways") or [], 1):
            words = b.came(n, i)
            way = words[0].partition(".")[2] if words else ""
            name = re.sub(r"[.\s]+", " ", f"{src} {way}".strip())
            exits[name if name not in exits else f"{name} {i}"] = ["{{" + w + "}}" for w in words]
        b.step(n, "code", code="rows.leave", name="On, or round again", after=[], args={"exits": exits})


# -- where it begins, and what it calls of itself ----------------------------------------------------------------------------
CALLED = "executeWorkflowTrigger"


def begins(n: Node) -> bool:
    """Whether a node is a trigger: something outside begins the process with it."""
    return n.type.endswith("Trigger") or n.type in ("webhook", "start", "cron", "interval", "emailReadImap")


def calls_itself(n: Node) -> bool:
    """Whether a node runs the very workflow it is in, from where that begins when another calls it."""
    said = n.has.get("workflowId")
    value = said.get("value") if isinstance(said, dict) else said
    return n.type in ("executeWorkflow", "toolWorkflow") and texts.is_counted(value) and "$workflow.id" in str(value)


def beginnings(board: Canvas) -> tuple[list[str], set[str]]:
    """The nodes that a board begins with, and the ones of a part that only this workflow calls: that is laid out where it
    is called."""
    first = [n.name for n in board.nodes.values() if begins(n) and not board.into(n.name)]
    called = [n for n in first if board.nodes[n].type == CALLED]
    if called and len(called) < len(first) and any(calls_itself(n) for n in board.nodes.values()):
        first = [n for n in first if n not in called]
        return first, board.reach(called)
    return first, set()


def part_called(b: Laying) -> dict[str, Any]:
    """The part of the workflow that begins where another calls it, as the steps of a group: here it calls itself there."""
    board, book = b.book.board, b.book
    start = next((n.name for n in board.nodes.values() if n.type == CALLED), "")
    if not start:
        raise CannotBe("it calls its own workflow, which does not say where it begins when it is called")
    if start in book.inlined:
        raise CannotBe("it calls the part of the workflow that it stands in: such a round of calls has no end here")
    book.inlined.append(start)
    try:
        return lay(only(board, board.reach([start])), book)
    finally:
        book.inlined.pop()


def only(board: Canvas, names: set[str]) -> Canvas:
    """A board with some of its nodes, and the lines among them."""
    return replace(board, nodes={k: v for k, v in board.nodes.items() if k in names},
                   lines=[l for l in board.lines if l.src in names and l.dst in names])


def lay(board: Canvas, book: Book, *, one_end: bool = True) -> dict[str, Any]:
    """A board as the plan of a graph. ``one_end``: where it ends in several places, their rows come together, since what
    calls it takes them all."""
    said: dict[str, list[str]] = {}
    laying = Laying(fold(board, said), book)
    plan = laying.plan()
    for name, words in said.items():
        if name in board.nodes:
            book.tell(board.nodes[name], "", *words)
    if one_end and not plan.get("output"):
        graph = SkillGraph.from_plan(plan)
        ends = [o.id for o in graph.ops if not any(e.src == o.id for e in graph.edges)]
        if len(ends) > 1:
            plan["steps"].append({"id": laying.free("what it gives"), "kind": "code", "code": "rows.same", "name": "What it gives",
                                  "after": ends})
            ends = [plan["steps"][-1]["id"]]
        plan["output"] = ends[0]
    return plan
