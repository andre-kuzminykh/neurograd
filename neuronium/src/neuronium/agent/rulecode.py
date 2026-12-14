"""Rules as code (``harness.guard_code``): a condition the rules set before an action, written once by a model as
a short expression over the call's arguments and what the run's tools returned, and evaluated here with no model.

An expression is a small subset of Python, parsed with ``ast`` and walked node by node; nothing is ever passed to
``eval``. Its answer has three values: true (the condition holds), false (the records show it does not) and
undecided (``None``: a value it needs is not in the records, or the expression fails on them). ``and``, ``or``,
``not``, ``all`` and ``any`` follow three-valued logic: ``x or y`` is true when either is, whatever the other is.
The check before an action stops a call only on false; undecided leaves the call to the check by a model.

In an expression:

* ``args`` is the call's arguments;
* ``read("tool", name=value, ...)`` is the latest result of a call of that tool that worked and whose arguments
  include those values, ``reads(...)`` all of them, oldest first, and ``called(...)`` whether there was one;
* ``x.field`` and ``x["field"]`` read an object's field, ``x[0]`` a list's item; ``len``, ``sum``, ``min``,
  ``max``, ``abs``, ``round``, ``sorted``, ``set``, ``list``, ``str``, ``int``, ``float``, ``all``, ``any``;
  text has ``lower``, ``upper``, ``strip``, ``startswith``, ``endswith``, ``split``; an object ``keys``,
  ``values``, ``items``, ``get``;
* ``hours(a, b)`` and ``days(a, b)``: the time from ``a`` to ``b``, each a date or a date and time as text.
"""
from __future__ import annotations

import ast
import json
from datetime import datetime
from typing import Any, Iterable

MAX_CHARS = 800  # the longest test kept
MAX_NODES = 300  # nodes in one test
MAX_STEPS = 50_000  # nodes visited in one evaluation, comprehensions included
MAX_ITEMS = 10_000  # items one comprehension or function may walk

BOOL = {"true": True, "false": False, "null": None, "none": None, "True": True, "False": False, "None": None}
STR_METHODS = {"lower", "upper", "strip", "startswith", "endswith", "split"}
DICT_METHODS = {"keys", "values", "items", "get"}
FUNCTIONS = {"len", "sum", "min", "max", "abs", "round", "sorted", "set", "list", "str", "int", "float", "all",
             "any", "read", "reads", "called", "hours", "days"}
NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.BinOp, ast.Add,
         ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
         ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Attribute,
         ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Call, ast.keyword, ast.IfExp,
         ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.comprehension)


class Undecided(Exception):
    """A value the test needs is not in the records, or the test fails on them: it decides nothing."""


class _Missing:
    def __repr__(self) -> str:
        return "missing"


MISSING = _Missing()


def parse(test: str) -> ast.Expression:
    """The test as a tree of allowed nodes; ValueError says why one is refused."""
    text = (test or "").strip()
    if not text:
        raise ValueError("an empty test")
    if len(text) > MAX_CHARS:
        raise ValueError(f"longer than {MAX_CHARS} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not an expression: {exc.msg}") from None
    except (ValueError, RecursionError, MemoryError) as exc:  # a null byte, or nesting the parser refuses
        raise ValueError(f"not an expression: {type(exc).__name__}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise ValueError(f"more than {MAX_NODES} parts")
    for node in nodes:
        if not isinstance(node, NODES):
            raise ValueError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"the field {node.attr} is not allowed")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (str, int, float, bool, type(None))):
            raise ValueError("only text, numbers, true, false and null are allowed as values")
        if isinstance(node, ast.comprehension) and (node.is_async or not _names_only(node.target)):
            raise ValueError("a comprehension takes plain names")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in FUNCTIONS:
                    raise ValueError(f"the function {func.id} is not allowed")
            elif not (isinstance(func, ast.Attribute) and func.attr in STR_METHODS | DICT_METHODS):
                raise ValueError("only the listed functions and methods may be called")
            if any(k.arg is None for k in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args):
                raise ValueError("no unpacking in a call")
    return tree


def check(test: str) -> str:
    """'' when ``test`` is a test this module can evaluate, else why not."""
    try:
        parse(test)
    except ValueError as exc:
        return str(exc)
    return ""


def evaluate(test: str, args: dict[str, Any], records: Iterable[dict[str, Any]]) -> tuple[bool | None, str]:
    """(True, ""), (False, "") or (None, why it decides nothing): ``test`` on the call's ``args`` and the
    ``records`` (each ``{"tool", "args", "result"}``, oldest first; a result in JSON text is read as JSON)."""
    try:
        tree = parse(test)
    except ValueError as exc:
        return None, f"refused: {exc}"
    walker = _Walker(args, [_record(r) for r in records if isinstance(r, dict)])
    try:
        value = walker.truth(walker.eval(tree.body, {}))
    except Undecided as exc:
        return None, str(exc) or "a value it needs is not in the records"
    except (TypeError, ValueError, ArithmeticError, IndexError, KeyError, AttributeError, RecursionError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return value, ""


def _names_only(target: ast.AST) -> bool:
    if isinstance(target, ast.Name):
        return True
    return isinstance(target, ast.Tuple) and all(isinstance(e, ast.Name) for e in target.elts)


def _record(r: dict[str, Any]) -> dict[str, Any]:
    result = r.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            pass
    return {"tool": str(r.get("tool") or ""), "args": r.get("args") if isinstance(r.get("args"), dict) else {},
            "result": result}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return a == b
    return str(a).strip().lower() == str(b).strip().lower()


def _when(text: Any) -> datetime:
    if not isinstance(text, str):
        raise Undecided("a time that is not text")
    value = text.strip().replace("Z", "")
    for cut in (value, value[:19], value[:10]):
        try:
            return datetime.fromisoformat(cut.replace(" ", "T") if len(cut) > 10 else cut)
        except ValueError:
            continue
    raise Undecided(f"not a date or time: {clip_text(text)}")


def clip_text(text: Any, n: int = 60) -> str:
    s = str(text)
    return s if len(s) <= n else s[: n - 1] + "…"


class _Walker:
    def __init__(self, args: dict[str, Any], records: list[dict[str, Any]]) -> None:
        self.args = args if isinstance(args, dict) else {}
        self.records = records
        self.steps = 0

    # -- three-valued logic -----------------------------------------------------------------------------------
    def truth(self, value: Any) -> bool:
        if value is MISSING:
            raise Undecided("a value it needs is not in the records")
        return bool(value)

    def maybe(self, node: ast.AST, scope: dict[str, Any]) -> bool | None:
        """The truth of one operand of ``and``/``or``/``all``/``any``: None when it decides nothing."""
        try:
            return self.truth(self.eval(node, scope))
        except Undecided:
            return None

    @staticmethod
    def combine(values: Iterable[bool | None], *, conj: bool) -> bool:
        unknown = False
        for v in values:
            if v is None:
                unknown = True
            elif v is not conj:  # and: one false decides; or: one true decides
                return v
        if unknown:
            raise Undecided("a value it needs is not in the records")
        return conj

    # -- the walk ---------------------------------------------------------------------------------------------
    def eval(self, node: ast.AST, scope: dict[str, Any]) -> Any:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Undecided("the test takes too many steps")
        method = getattr(self, "_" + type(node).__name__, None)
        if method is None:
            raise Undecided(f"{type(node).__name__} is not allowed")
        return method(node, scope)

    def value(self, node: ast.AST, scope: dict[str, Any]) -> Any:
        """A value an operation needs: missing decides nothing."""
        v = self.eval(node, scope)
        if v is MISSING:
            raise Undecided("a value it needs is not in the records")
        return v

    def _Constant(self, node: ast.Constant, scope: dict[str, Any]) -> Any:
        return node.value

    def _Name(self, node: ast.Name, scope: dict[str, Any]) -> Any:
        if node.id in scope:
            return scope[node.id]
        if node.id == "args":
            return self.args
        if node.id in BOOL:
            return BOOL[node.id]
        raise Undecided(f"the name {node.id} is not known")

    def _BoolOp(self, node: ast.BoolOp, scope: dict[str, Any]) -> bool:
        conj = isinstance(node.op, ast.And)
        return self.combine((self.maybe(v, scope) for v in node.values), conj=conj)

    def _UnaryOp(self, node: ast.UnaryOp, scope: dict[str, Any]) -> Any:
        if isinstance(node.op, ast.Not):
            return not self.truth(self.eval(node.operand, scope))
        v = self.value(node.operand, scope)
        return -v if isinstance(node.op, ast.USub) else +v

    def _BinOp(self, node: ast.BinOp, scope: dict[str, Any]) -> Any:
        a, b = self.value(node.left, scope), self.value(node.right, scope)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            if isinstance(a, (str, list)) or isinstance(b, (str, list)):
                raise Undecided("repeating text or lists is not allowed")
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.FloorDiv):
            return a // b
        if isinstance(op, ast.Mod):
            if isinstance(a, str):
                raise Undecided("formatting text is not allowed")
            return a % b
        raise Undecided(f"{type(op).__name__} is not allowed")

    def _Compare(self, node: ast.Compare, scope: dict[str, Any]) -> bool:
        left = self.value(node.left, scope)
        for op, right_node in zip(node.ops, node.comparators):
            right = self.value(right_node, scope)
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.In):
                ok = left in right
            elif isinstance(op, ast.NotIn):
                ok = left not in right
            elif isinstance(op, ast.Is):
                ok = left is right
            else:
                ok = left is not right
            if not ok:
                return False
            left = right
        return True

    def _IfExp(self, node: ast.IfExp, scope: dict[str, Any]) -> Any:
        return self.eval(node.body if self.truth(self.eval(node.test, scope)) else node.orelse, scope)

    def _Attribute(self, node: ast.Attribute, scope: dict[str, Any]) -> Any:
        base = self.eval(node.value, scope)
        if base is MISSING:
            return MISSING
        if isinstance(base, dict):
            return base.get(node.attr, MISSING)
        return MISSING

    def _Subscript(self, node: ast.Subscript, scope: dict[str, Any]) -> Any:
        base = self.eval(node.value, scope)
        if base is MISSING:
            return MISSING
        if isinstance(node.slice, ast.Slice):
            s = node.slice
            parts = [None if p is None else self.value(p, scope) for p in (s.lower, s.upper, s.step)]
            return base[slice(*parts)]
        key = self.value(node.slice, scope)
        if isinstance(base, dict):
            return base.get(key, base.get(str(key), MISSING)) if not isinstance(key, (dict, list)) else MISSING
        if isinstance(base, (list, tuple, str)) and isinstance(key, int) and not isinstance(key, bool):
            return base[key] if -len(base) <= key < len(base) else MISSING
        return MISSING

    def _List(self, node: ast.List, scope: dict[str, Any]) -> list[Any]:
        return [self.value(e, scope) for e in node.elts]

    def _Tuple(self, node: ast.Tuple, scope: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(self.value(e, scope) for e in node.elts)

    def _Set(self, node: ast.Set, scope: dict[str, Any]) -> set[Any]:
        return {self.value(e, scope) for e in node.elts}

    def _Dict(self, node: ast.Dict, scope: dict[str, Any]) -> dict[Any, Any]:
        if any(k is None for k in node.keys):
            raise Undecided("no unpacking in an object")
        return {self.value(k, scope): self.value(v, scope) for k, v in zip(node.keys, node.values)}  # type: ignore[arg-type]

    # -- comprehensions ---------------------------------------------------------------------------------------
    def _bindings(self, generators: list[ast.comprehension], scope: dict[str, Any]) -> Iterable[dict[str, Any]]:
        """Each binding of the comprehension's names; a filter that decides nothing decides nothing."""
        if not generators:
            yield scope
            return
        first, rest = generators[0], generators[1:]
        items = self.value(first.iter, scope)
        if isinstance(items, dict):
            items = list(items.keys())
        if not isinstance(items, (list, tuple, set, str)):
            raise Undecided("a comprehension over something that is not a list")
        for count, item in enumerate(items):
            if count >= MAX_ITEMS:
                raise Undecided("too many items")
            inner = dict(scope)
            self._bind(first.target, item, inner)
            if all(self.truth(self.eval(cond, inner)) for cond in first.ifs):
                yield from self._bindings(rest, inner)

    @staticmethod
    def _bind(target: ast.AST, item: Any, scope: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            scope[target.id] = item
            return
        names = [e.id for e in target.elts]  # type: ignore[attr-defined]
        if not isinstance(item, (list, tuple)) or len(item) != len(names):
            raise Undecided("an item does not have the parts the comprehension names")
        scope.update(zip(names, item))

    def _GeneratorExp(self, node: ast.GeneratorExp, scope: dict[str, Any]) -> list[Any]:
        return [self.value(node.elt, s) for s in self._bindings(node.generators, scope)]

    def _ListComp(self, node: ast.ListComp, scope: dict[str, Any]) -> list[Any]:
        return [self.value(node.elt, s) for s in self._bindings(node.generators, scope)]

    def _SetComp(self, node: ast.SetComp, scope: dict[str, Any]) -> set[Any]:
        return {self.value(node.elt, s) for s in self._bindings(node.generators, scope)}

    # -- calls ------------------------------------------------------------------------------------------------
    def _Call(self, node: ast.Call, scope: dict[str, Any]) -> Any:
        func = node.func
        if isinstance(func, ast.Attribute):
            return self._method(node, func, scope)
        name = func.id  # type: ignore[attr-defined]
        if name in ("all", "any"):  # three-valued: an item that decides nothing, unless another decides
            if len(node.args) != 1:
                raise Undecided(f"{name} takes one list")
            arg = node.args[0]
            if isinstance(arg, (ast.GeneratorExp, ast.ListComp)):
                truths = [self.maybe(arg.elt, s) for s in self._bindings(arg.generators, scope)]
            else:
                items = self.value(arg, scope)
                if not isinstance(items, (list, tuple, set)):
                    raise Undecided(f"{name} of something that is not a list")
                truths = [None if v is MISSING else bool(v) for v in items]
            return self.combine(truths, conj=name == "all")
        if name in ("read", "reads", "called"):
            return self._records_of(name, node, scope)
        values = [self.value(a, scope) for a in node.args]
        kw = {k.arg: self.value(k.value, scope) for k in node.keywords}
        if name in ("hours", "days"):
            if len(values) != 2 or kw:
                raise Undecided(f"{name} takes two times")
            span = (_when(values[1]) - _when(values[0])).total_seconds()
            return span / 3600 if name == "hours" else span / 86400
        for v in values:
            if isinstance(v, (list, tuple, set)) and len(v) > MAX_ITEMS:
                raise Undecided("too many items")
        fn = {"len": len, "sum": sum, "min": min, "max": max, "abs": abs, "round": round, "sorted": sorted,
              "set": set, "list": list, "str": str, "int": int, "float": float}[name]
        if name in ("min", "max", "sorted") and set(kw) - {"default"}:
            raise Undecided(f"{name} takes no key")
        if kw and name not in ("min", "max"):
            raise Undecided(f"{name} takes no named arguments")
        return fn(*values, **kw)

    def _method(self, node: ast.Call, func: ast.Attribute, scope: dict[str, Any]) -> Any:
        base = self.value(func.value, scope)
        values = [self.value(a, scope) for a in node.args]
        if node.keywords:
            raise Undecided("a method takes no named arguments")
        if isinstance(base, str) and func.attr in STR_METHODS:
            return getattr(base, func.attr)(*values)
        if isinstance(base, dict) and func.attr in DICT_METHODS:
            if func.attr == "get":  # a field that is not there decides nothing, unless a default is given
                return base.get(values[0], MISSING) if len(values) == 1 else base.get(*values)
            return list(getattr(base, func.attr)())
        raise Undecided(f"{func.attr} does not apply to this value")

    def _records_of(self, name: str, node: ast.Call, scope: dict[str, Any]) -> Any:
        if len(node.args) != 1:
            raise Undecided(f"{name} takes the tool's name, then the arguments to match")
        tool = self.value(node.args[0], scope)
        match = {k.arg: self.value(k.value, scope) for k in node.keywords}
        found = [r["result"] for r in self.records
                 if r["tool"] == tool and all(k in r["args"] and _same(r["args"][k], v) for k, v in match.items())]
        if name == "called":
            return bool(found)
        if name == "reads":
            return found
        return found[-1] if found else MISSING
