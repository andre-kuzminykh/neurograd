"""What a formula or a program of a step can reach: the record it works on, the records that came to the step, what the
steps before gave, the time, the run. The names are the ones that people who build processes by hand are used to:

``$json`` the record · ``$input.all()``, ``.first()``, ``.last()``, ``.item`` the records that came to the step ·
``$('Orders').item``, ``.first()``, ``.all()`` the records of an earlier step (``.item``: the one that this record came
from) · ``$now``, ``$today`` · ``$itemIndex`` · ``$workflow``, ``$execution``, ``$vars``.

A record is written ``{json: …}`` there, as they expect. Next to them stand the engine's own names, as they are:
``task``, ``inputs``, ``item`` and every step by its id.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol

from .dates import DateTime
from .library import WORLD
from .run import Run
from .values import Native, Thing, error, plain, prop_name, to_int, to_str, undefined

NO_ENV = "the environment holds the server's secrets: a formula reads none of it; give the step what it needs"
NO_NET = "a program has no network: make the request a step of its own"


class Around(Protocol):
    """Where a formula stands: what ``names`` asks about the graph."""

    about: dict[str, Any]

    def came(self) -> list[Any]:
        """The records that came to the step."""

    def records(self, step: str) -> list[Any] | None:
        """The records an earlier step gave; None: it did not run, or there is no such step."""

    def paired(self, step: str, index: int) -> int | None:
        """Which record of an earlier step the step's record ``index`` came from; None when nothing says."""


class Names(dict):
    """Names to values; what costs something is made when it is asked for."""

    def __init__(self, given: dict[str, Any], later: dict[str, Callable[[], Any]]) -> None:
        super().__init__(given)
        self.later = later

    def __contains__(self, name: object) -> bool:
        return dict.__contains__(self, name) or name in self.later

    def __missing__(self, name: str) -> Any:
        value = self[name] = self.later[name]()
        return value


def item(record: Any, index: int = 0) -> dict[str, Any]:
    """A record as formulas have it: its fields under ``json``; a text or a number is the field ``data``."""
    return {"json": record if isinstance(record, dict) else {"data": record}, "binary": {},
            "pairedItem": {"item": index}}


class Step(Thing):
    """``$('Orders')``: an earlier step, by its name."""

    kind = "Step"

    def __init__(self, name: str, around: Around, index: int) -> None:
        self.name, self.around, self.index = name, around, index

    def items(self) -> list[Any]:
        found = self.around.records(self.name)
        if found is None:
            raise error("Error", f"the step {self.name!r} did not run before this one")
        return found

    def one(self, at: int | None) -> Any:
        found = self.items()
        if at is None:
            raise error("Error", f"nothing says which of the {len(found)} records of {self.name!r} this record came "
                                 "from: take .first(), .last() or .all()")
        return item(found[at], at) if -len(found) <= at < len(found) else undefined

    def get(self, key: str) -> Any:
        if key == "item":
            return self.one(self.around.paired(self.name, self.index))
        if key == "all":
            return Native(lambda run, args: [item(r, i) for i, r in enumerate(self.items())], key)
        if key == "first":
            return Native(lambda run, args: self.one(0), key)
        if key == "last":
            return Native(lambda run, args: self.one(-1), key)
        if key in ("itemMatching", "pairedItem"):
            return Native(lambda run, args: self.one(self.around.paired(
                self.name, to_int(args[0]) if args else self.index)), key)
        if key == "isExecuted":
            return self.around.records(self.name) is not None
        if key in ("json", "data"):  # $node["Orders"].json
            return self.one(self.around.paired(self.name, self.index))["json"]
        if key in ("params", "context", "binary"):
            return {}
        if key == "name":
            return self.name
        return undefined

    def plain(self) -> Any:
        return [plain(r) for r in self.around.records(self.name) or []]


class Steps(Thing):
    """``$node``: the steps by their names."""

    kind = "Steps"

    def __init__(self, around: Around, index: int) -> None:
        self.around, self.index = around, index

    def get(self, key: str) -> Any:
        return Step(key, self.around, self.index)


def _refused(why: str) -> Callable[[], Any]:
    def f() -> Any:
        raise error("Error", why)
    return f


def names(around: Around, index: int, run: Run, given: dict[str, Any] | None = None, *, each: bool | None = None,
          kept: dict[str, Any] | None = None) -> Names:
    """The names of a formula, or of a program. ``index``: the record it works on; ``given``: the engine's own names;
    ``each``: for a program, whether it is run once for each record (``item``) or once for all (``items``); ``kept``: what
    the program wrote down in its earlier runs (``$getWorkflowStaticData()``), and writes now."""
    about = around.about
    seen: list[Any] = []

    def came() -> list[Any]:
        if not seen:
            seen.append(around.came())
        return seen[0]

    def current() -> Any:
        found = came()
        return item(found[index], index) if index < len(found) else undefined

    def last() -> Any:
        found = came()
        return item(found[-1], len(found) - 1) if found else undefined

    def record() -> Any:
        found = current()
        return found["json"] if found is not undefined else {}

    def everything() -> list[Any]:
        return [item(r, i) for i, r in enumerate(came())]

    def moment() -> DateTime:
        return DateTime(run.now(), run.zone, run.locale)

    def step(r: Any, args: list[Any]) -> Step:
        return Step(to_str(args[0]) if args else "", around, index)

    def items_of(r: Any, args: list[Any]) -> list[Any]:
        return Step(to_str(args[0]), around, index).get("all").call(r, undefined, []) if args else everything()

    inputs = {"all": Native(lambda r, a: everything(), "all"), "last": Native(lambda r, a: last(), "last"),
              "first": Native(lambda r, a: item(came()[0]) if came() else undefined, "first"),
              "params": {}, "context": {"noItemsLeft": True, "currentRunIndex": 0}}
    later: dict[str, Callable[[], Any]] = {
        "$json": record, "$binary": dict, "$input": lambda: {**inputs, "item": current()}, "$data": record,
        "$node": lambda: Steps(around, index), "$now": moment, "$today": lambda: moment().start("days"),
        "$env": _refused(NO_ENV), "$secrets": _refused(NO_ENV)}
    made = {**(given or {}), "$": Native(step, "$"), "$items": Native(items_of, "$items"), "$itemIndex": index,
            "$position": index, "$runIndex": to_int((given or {}).get("iter") or 0), "$parameter": {},
            "$workflow": {"id": "", "name": "", "active": True, **(about.get("workflow") or {})},
            "$execution": {"id": "", "mode": "production", **(about.get("execution") or {}), "customData": _notes()},
            "$vars": dict(about.get("vars") or {}), "$prevNode": {"name": about.get("before", ""), "outputIndex": 0,
                                                                  "runIndex": 0},
            "$fromAI": Native(lambda r, a: (about.get("ai") or {}).get(
                to_str(a[0]) if a else "", a[3] if len(a) > 3 else undefined), "$fromAI")}
    if each is not None:
        later.update({"item": current} if each else {"items": everything})
        made.pop("item", None)
        notes = kept if kept is not None else {}
        made["$getWorkflowStaticData"] = Native(lambda r, a: notes, "$getWorkflowStaticData")
        made["this"] = {"helpers": {n: Native(_no_net, n) for n in ("httpRequest", "httpRequestWithAuthentication",
                                                                    "request", "requestWithAuthentication")}}
    return Names(made, later)


def _no_net(run: Any, args: list[Any]) -> Any:
    raise error("Error", NO_NET)


def _notes() -> dict[str, Any]:
    """``$execution.customData``: what a program writes about the run; it is not kept."""
    said: dict[str, Any] = {}

    def put(run: Any, args: list[Any]) -> Any:
        said.update(args[0] if args and isinstance(args[0], dict) else {prop_name(args[0]): args[1]} if len(args) > 1
                    else {})
        return undefined
    return {"set": Native(put, "set"), "setAll": Native(put, "setAll"),
            "getAll": Native(lambda r, a: dict(said), "getAll"),
            "get": Native(lambda r, a: said.get(prop_name(a[0]) if a else "", undefined), "get")}


def unwrapped(value: Any) -> Any:
    """What a program returned, with every ``{json: …}`` as the record it holds."""
    if isinstance(value, list):
        return [unwrapped(v) if isinstance(v, dict) else v for v in value]
    if isinstance(value, dict) and isinstance(value.get("json"), dict) and set(value) <= {
            "json", "binary", "pairedItem", "index", "error"}:
        return value["json"]
    return value


def made_of(value: Any) -> list[list[int] | None]:
    """For each row a program returned, the numbers of the rows that it says it was made of (``pairedItem``: a row that is
    passed on as it came has its own); None: it does not say."""
    def numbers(said: Any) -> list[int] | None:
        if isinstance(said, list):
            return [n for s in said for n in numbers(s) or []] or None
        if isinstance(said, dict):
            said = said.get("item")
        return [int(said)] if isinstance(said, (int, float)) and not isinstance(said, bool) else None

    return [numbers(v.get("pairedItem")) if isinstance(v, dict) and "json" in v else None
            for v in (value if isinstance(value, list) else [value])]


def named(tree: Any) -> tuple[frozenset[str], frozenset[str]]:
    """What a formula or a program (a list of statements) names of what it is given: the names it reads (its own
    variables, the functions of the language and the names with ``$`` left out), and the steps (``$('Orders')``,
    ``$node["Orders"]``, ``$items('Orders')``)."""
    steps: set[str] = set()
    read: set[str] = set()
    own = {"undefined", "NaN", "Infinity", "this", "arguments", *(("items", "item") if isinstance(tree, list) else ())}
    stack: list[Any] = [tree]
    while stack:
        n = stack.pop()
        if isinstance(n, list):
            stack.extend(n)
        elif isinstance(n, tuple) and n:
            kind = n[0]
            if kind == "id" and isinstance(n[1], str):
                read.add(n[1])
            elif kind == "call" and n[1] in (("id", "$"), ("id", "$items")) and n[2]:
                steps.update(_said(n[2][0]))
            elif kind == "mem" and n[1] == ("id", "$node"):
                steps.update(_said(n[2]))
            elif kind == "fn":
                own.add(n[1])
                for param in n[2]:
                    own |= _bound(param[1])
            elif kind == "function":
                own.add(n[1])
            elif kind == "decl":
                for target, _ in n[2]:
                    own |= _bound(target)
            elif kind in ("forof", "forin") or kind == "assign":
                own |= _bound(n[2])  # a name that a program puts a value into is its own, declared or not
            elif kind == "try" and n[2] is not None:
                own |= _bound(n[2])
            stack.extend(x for x in n if isinstance(x, (tuple, list)))
    return frozenset(n for n in read - own if n not in WORLD and not n.startswith("$")), frozenset(steps)


def _said(node: Any) -> list[str]:
    """The text a node is, when it is one written out."""
    if node[0] == "str":
        return [node[1]]
    return [node[1][0]] if node[0] == "tpl" and len(node[1]) == 1 else []


def _bound(target: Any) -> set[str]:
    """The names that a declaration puts values into."""
    if target is None:
        return set()
    if target[0] == "id":
        return {target[1]}
    if target[0] == "list":
        return set().union(*[_bound(x[1]) for x in target[1] if x is not None])
    if target[0] == "fields":
        return set().union(_bound(target[2]), *[_bound(f[1]) for f in target[1]])
    return set()


__all__ = ["Around", "Names", "Step", "item", "made_of", "named", "names", "unwrapped"]
