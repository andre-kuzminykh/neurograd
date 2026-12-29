"""Templates, formulas and conditions inside a skill graph — evaluated safely, never with ``eval``.

Templates: ``{{task}}``, ``{{inputs.name}}``, ``{{s1}}`` (an op's output), ``{{s1.field.0}}`` (into JSON),
``{{nodes.s1.output}}``, ``{{item}}`` / ``{{index}}`` (inside ``foreach``), ``{{iter}}`` / ``{{prev}}`` (inside a
loop), ``{{error}}`` (inside an error handler), ``{{$input}}`` (all the rows that came to the step: ``flow``). A template
that is exactly one reference yields the raw value
(a list stays a list); otherwise values are inserted as text. Unknown references are left visible.

Formulas: ``{{= $json.price * 1.2 }}`` counts with the small language of ``script`` (the everyday part of JavaScript)
over the same names and the rows that came to the step (``flow``). One that cannot be counted fails the step and says
why; ``{{=? … }}`` is lenient: it is empty then. Both kinds and plain references may stand in one text.

Conditions (``when``, ``until``) are Python-like expressions over the same names, restricted to literals,
comparisons, boolean logic, arithmetic, indexing and a fixed set of functions (``contains``, ``route``,
``len``, ``number`` …): no attributes, no imports, no lambdas. One that begins with ``=`` is a formula.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from functools import lru_cache
from typing import Any, Callable

from .. import script
from ..script import apart
from ..util import as_text, clip, extract_json

REF = re.compile(r"\{\{\s*(\$input|[A-Za-z_][\w\-]*)((?:\.[\w\-]+)*)\s*\}\}")
FORMULA = script.OPEN  # {{= … }}
INPUT = "$input"  # what came to a step (``flow``): in ``foreach``, once for each row; in ``when``, only if there is one
_ROUTE = re.compile(r"ROUTE\s*[:=]\s*([\w\-]+)", re.I)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


class StepError(ValueError):
    """Why a step could not be done, in words for a person: shown as it is, without the name of a fault."""


class ExprError(StepError):
    """A template, a formula or a condition of a step cannot be read or counted."""


# --- templates -----------------------------------------------------------------------------------------

def refs(template: Any) -> set[str]:
    """The first names a template refers to (``s1`` in ``{{s1.title}}``), in its formulas too (``{{= s1.total * 2 }}``)."""
    return names(template)[0]


def names(template: Any) -> tuple[set[str], set[str]]:
    """What a template names: values by their names (``refs``), and steps that its formulas read by an id or a name
    (``$('Orders')``)."""
    found: set[str] = set()
    steps: set[str] = set()
    if isinstance(template, str):
        for written in _parts(template):
            if isinstance(written, str):
                found.update(m.group(1) for m in REF.finditer(written) if m.group(1) != INPUT)
            else:
                own, others = named(written[1])
                found |= own
                steps |= others
    elif isinstance(template, (dict, list)):
        for v in template.values() if isinstance(template, dict) else template:
            own, others = names(v)
            found |= own
            steps |= others
    return found, steps


def formulas(template: Any) -> list[str]:
    """The formulas that stand in a template, each as it is written."""
    if isinstance(template, str):
        return [p[1] for p in _parts(template) if not isinstance(p, str)]
    found = template.values() if isinstance(template, dict) else template if isinstance(template, list) else ()
    return [f for v in found for f in formulas(v)]


def _parts(text: str) -> list[str | tuple[bool, str]]:
    """A text as its plain parts and its formulas; one whose formulas cannot be taken apart is all plain (``unread``
    says why)."""
    if FORMULA not in text:
        return [text]
    try:
        return script.split(text)
    except script.ScriptError:
        return [text]


@lru_cache(maxsize=4096)
def named(text: str, kind: str = "formula") -> tuple[frozenset[str], frozenset[str]]:
    """What a formula or a program (``kind``) names, as ``names``; nothing when it cannot be read."""
    try:
        return script.reads(text, kind)
    except script.ScriptError:
        return frozenset(), frozenset()


def unread(template: Any) -> str:
    """Why a formula in a template cannot be read; "" when all can."""
    if isinstance(template, str):
        if FORMULA not in template:
            return ""
        try:
            for written in script.split(template):
                if not isinstance(written, str):
                    script.formula(written[1])
        except script.ScriptError as exc:
            return str(exc)
        return ""
    found = template.values() if isinstance(template, dict) else template if isinstance(template, list) else ()
    return next((why for v in found if (why := unread(v))), "")


MISSING = object()


def lookup(env: dict[str, Any], name: str, path: str = "") -> Any:
    if name not in env and not (name == INPUT and env.get("$")):
        return MISSING
    value = env[name] if name in env else list(env["$"].came())
    for part in [p for p in path.split(".") if p]:
        value = _step(value, part)
        if value is MISSING:
            return MISSING
    return value


def _step(value: Any, part: str) -> Any:
    if isinstance(value, str):
        try:
            value = extract_json(value)
        except ValueError:
            return MISSING
    if isinstance(value, dict):
        if part in value:
            return value[part]
        if part == "output" and "output" not in value:
            return MISSING
        return MISSING
    if isinstance(value, (list, tuple)):
        try:
            return value[int(part)]
        except (ValueError, IndexError):
            return MISSING
    return MISSING


def render(template: Any, env: dict[str, Any], shorten: Callable[[str, str], str] | None = None) -> Any:
    """A template filled in. ``shorten``: what a formula came to goes through it before it stands in a text (a prompt
    has its limit)."""
    if isinstance(template, str):
        if FORMULA in template:
            return _filled(template, env, shorten)
        whole = REF.fullmatch(template.strip())
        if whole:
            value = lookup(env, whole.group(1), whole.group(2))
            return template if value is MISSING else value
        return _put(template, env)
    if isinstance(template, dict):
        return {k: render(v, env, shorten) for k, v in template.items()}
    if isinstance(template, list):
        return [render(v, env, shorten) for v in template]
    return template


def _put(text: str, env: dict[str, Any]) -> str:
    """A text with its plain references filled in."""
    def sub(m: re.Match) -> str:
        value = lookup(env, m.group(1), m.group(2))
        return m.group(0) if value is MISSING else as_text(value)

    return REF.sub(sub, text)


def _filled(text: str, env: dict[str, Any], shorten: Callable[[str, str], str] | None) -> Any:
    """A text with formulas in it, filled in; one that is a single formula gives its value."""
    from .flow import shown

    try:
        parts = script.split(text)
        said = [p for p in parts if not isinstance(p, str) or p.strip()]
        if len(said) == 1 and not isinstance(said[0], str):
            value = formula(said[0][1], env, lenient=said[0][0])
            return shorten(said[0][1], value) if shorten is not None and isinstance(value, str) else value
        out = []
        for p in parts:
            if isinstance(p, str):
                out.append(_put(p, env))
                continue
            told = shown(formula(p[1], env, lenient=p[0]), p[0])
            out.append(shorten(p[1], told) if shorten is not None else told)
        return "".join(out)
    except script.ScriptError as exc:
        raise ExprError(f"the text {clip(' '.join(text.split()), 80)!r} cannot be filled in: {exc}") from exc


def formula(text: str, env: dict[str, Any], *, lenient: bool = False) -> Any:
    """What a formula comes to in a step whose names are ``env``."""
    from .flow import Plain, world

    run = (env.get("$") or Plain(env)).run()
    try:
        try:
            return script.value(text, world(env, run), run, lenient=lenient)
        except script.Risky:
            from . import programs

            return programs.formula(text, env, lenient=lenient)
    except (script.Thrown, script.Limit, script.ScriptError, apart.Failed) as exc:
        raise ExprError(f"the formula {clip(' '.join(text.split()), 120)!r}: {exc}") from exc


# --- conditions ------------------------------------------------------------------------------------------

def route(value: Any) -> str:
    """The branch label an op chose: ``{"route": x}``, a ``ROUTE: x`` line, or a short answer itself."""
    if isinstance(value, dict) and "route" in value:
        return str(value["route"]).strip().lower()
    text = as_text(value)
    m = _ROUTE.search(text)
    if m:
        return m.group(1).strip().lower()
    short = text.strip().strip(".!\"'«»").lower()
    return short if 0 < len(short) <= 40 else ""


def _contains(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple, set, dict)):
        return b in a
    return str(b).lower() in as_text(a).lower()


def _number(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    m = _NUMBER.search(as_text(value))
    if not m:
        raise ExprError(f"no number in {as_text(value)[:60]!r}")
    return float(m.group(0).replace(",", "."))


def _json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return extract_json(as_text(value))
    except ValueError as exc:
        raise ExprError(str(exc)) from exc


FUNCS: dict[str, Any] = {
    "len": lambda x: len(x if isinstance(x, (list, tuple, dict, set)) else as_text(x)),
    "str": as_text, "int": lambda x: int(_number(x)), "float": _number, "number": _number, "bool": bool,
    "min": min, "max": max, "abs": abs, "round": round, "sum": sum, "any": any, "all": all, "sorted": sorted,
    "list": list, "contains": _contains, "route": route, "json": _json,
    "lower": lambda x: as_text(x).lower(), "upper": lambda x: as_text(x).upper(),
    "strip": lambda x: as_text(x).strip(), "startswith": lambda x, p: as_text(x).startswith(p),
    "endswith": lambda x, p: as_text(x).endswith(p),
    "matches": lambda x, pattern: re.search(pattern, as_text(x)) is not None,
    "empty": lambda x: not (x if isinstance(x, (list, dict, tuple, set)) else as_text(x).strip()),
}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
        ast.GtE: operator.ge, ast.In: lambda a, b: _contains(b, a), ast.NotIn: lambda a, b: not _contains(b, a),
        ast.Is: operator.is_, ast.IsNot: operator.is_not}


def evaluate(expr: str, env: dict[str, Any]) -> Any:
    if expr.lstrip().startswith("="):
        return formula(expr.lstrip()[1:], env)
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"cannot parse condition {expr!r}: {exc.msg}") from exc
    return _eval(tree.body, env)


def truthy(expr: str, env: dict[str, Any]) -> bool:
    value = evaluate(expr, env)
    return script.truthy(value) if expr.lstrip().startswith("=") else bool(value)


def _eval(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in ("true", "True"):
            return True
        if node.id in ("false", "False"):
            return False
        if node.id in ("none", "None", "null"):
            return None
        if node.id in env:
            return env[node.id]
        raise ExprError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            result: Any = True
            for v in node.values:
                result = _eval(v, env)
                if not result:
                    return result
            return result
        result = False
        for v in node.values:
            result = _eval(v, env)
            if result:
                return result
        return result
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return +val
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, env)
            if type(op) not in _CMP or not _CMP[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval(node.body, env) if _eval(node.test, env) else _eval(node.orelse, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = FUNCS.get(node.func.id)
        if fn is None:
            raise ExprError(f"unknown function {node.func.id!r}")
        return fn(*[_eval(a, env) for a in node.args])
    if isinstance(node, ast.Subscript):
        base = _eval(node.value, env)
        key = _eval(node.slice, env)
        if isinstance(base, str) and not isinstance(key, int):
            base = _json(base)
        try:
            return base[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise ExprError(f"no item {key!r}") from exc
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e, env) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_eval(k, env): _eval(v, env) for k, v in zip(node.keys, node.values) if k is not None}
    raise ExprError(f"not allowed in a condition: {type(node).__name__}")


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
