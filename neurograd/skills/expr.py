"""Templates and conditions inside a skill graph — evaluated safely, never with ``eval``.

Templates: ``{{task}}``, ``{{inputs.name}}``, ``{{s1}}`` (an op's output), ``{{s1.field.0}}`` (into JSON),
``{{nodes.s1.output}}``, ``{{item}}`` / ``{{index}}`` (inside ``foreach``), ``{{iter}}`` / ``{{prev}}`` (inside a
loop), ``{{error}}`` (inside an error handler). A template that is exactly one reference yields the raw value
(a list stays a list); otherwise values are inserted as text. Unknown references are left visible.

Conditions (``when``, ``until``) are Python-like expressions over the same names, restricted to literals,
comparisons, boolean logic, arithmetic, indexing and a fixed set of functions (``contains``, ``route``,
``len``, ``number`` …). No attributes, no imports, no lambdas.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from typing import Any

from ..util import as_text, extract_json

REF = re.compile(r"\{\{\s*([A-Za-z_][\w\-]*)((?:\.[\w\-]+)*)\s*\}\}")
_ROUTE = re.compile(r"ROUTE\s*[:=]\s*([\w\-]+)", re.I)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


class ExprError(ValueError):
    pass


# --- templates -----------------------------------------------------------------------------------------

def refs(template: Any) -> set[str]:
    """The first names a template refers to (``s1`` in ``{{s1.title}}``)."""
    found: set[str] = set()
    if isinstance(template, str):
        found.update(m.group(1) for m in REF.finditer(template))
    elif isinstance(template, dict):
        for v in template.values():
            found |= refs(v)
    elif isinstance(template, list):
        for v in template:
            found |= refs(v)
    return found


_MISSING = object()


def lookup(env: dict[str, Any], name: str, path: str = "") -> Any:
    if name not in env:
        return _MISSING
    value = env[name]
    for part in [p for p in path.split(".") if p]:
        value = _step(value, part)
        if value is _MISSING:
            return _MISSING
    return value


def _step(value: Any, part: str) -> Any:
    if isinstance(value, str):
        try:
            value = extract_json(value)
        except ValueError:
            return _MISSING
    if isinstance(value, dict):
        if part in value:
            return value[part]
        if part == "output" and "output" not in value:
            return _MISSING
        return _MISSING
    if isinstance(value, (list, tuple)):
        try:
            return value[int(part)]
        except (ValueError, IndexError):
            return _MISSING
    return _MISSING


def render(template: Any, env: dict[str, Any]) -> Any:
    if isinstance(template, str):
        whole = REF.fullmatch(template.strip())
        if whole:
            value = lookup(env, whole.group(1), whole.group(2))
            return template if value is _MISSING else value

        def sub(m: re.Match) -> str:
            value = lookup(env, m.group(1), m.group(2))
            return m.group(0) if value is _MISSING else as_text(value)

        return REF.sub(sub, template)
    if isinstance(template, dict):
        return {k: render(v, env) for k, v in template.items()}
    if isinstance(template, list):
        return [render(v, env) for v in template]
    return template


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
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"cannot parse condition {expr!r}: {exc.msg}") from exc
    return _eval(tree.body, env)


def truthy(expr: str, env: dict[str, Any]) -> bool:
    return bool(evaluate(expr, env))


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
