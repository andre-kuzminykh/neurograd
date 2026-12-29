"""The form of an answer a step asks its model for (``Op.form``), read and checked by code (NG-1702).

A form is a JSON Schema, or an example of the answer (``{"name": "Anna", "score": 7}``), from which the schema is made. The
answer is read out of what the model wrote, and what a model often gets wrong while it means the right thing is mended
here, not asked for: a number written as text, one thing where a list of them is asked for, the whole answer put under one
more name. What is still not in the form is said in words, and the step asks once more.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..util import extract_json

KINDS = ("object", "array", "string", "number", "integer", "boolean", "null")
_INSIDE = ("properties", "items", "enum", "const", "anyOf", "oneOf", "allOf")
_ABOUT = {"title", "description", "default", "examples", "example", "format", "pattern", "required", "nullable", "not",
          "additionalProperties", "definitions", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
          "multipleOf", "minLength", "maxLength", "minItems", "maxItems", "uniqueItems", "minProperties",
          "maxProperties", "readOnly", "writeOnly", "deprecated"}
_YES, _NO = ("true", "yes", "1"), ("false", "no", "0")
_WHOLE = re.compile(r"-?\d+(?:\.0+)?")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


class FormError(ValueError):
    """A form that is no form: neither a schema nor an example."""


def schema_of(form: Any) -> dict[str, Any]:
    """The JSON Schema a form means: the schema it is, or the one its example is of. A field of an example is asked for."""
    if isinstance(form, str):
        try:
            form = json.loads(form)
        except ValueError as exc:
            raise FormError(f"the form of the answer is not JSON: {exc}") from exc
    if form is None or form == {} or form == []:
        raise FormError("the form of the answer is empty")
    return form if _is_schema(form) else _made_of(form)


def _is_schema(form: Any) -> bool:
    if not isinstance(form, dict):
        return False
    if "$ref" in form or isinstance(form.get("properties"), dict) and "type" in form:
        return True
    kind, others = form.get("type"), {k for k in form if k != "type" and not k.startswith("$")}
    known = not others - _ABOUT - set(_INSIDE)
    if kind is None:
        return known and any(isinstance(form.get(k), (dict, list)) for k in _INSIDE if k not in ("items", "const"))
    # an example may have a field called "type" of its own: {"type": "string", "name": "Anna"}
    kinds = kind if isinstance(kind, list) else [kind]
    if not kinds or not all(isinstance(k, str) and k in KINDS for k in kinds):
        return False
    return known and (not {"object", "array"} & set(kinds) or not others or bool(others & set(_INSIDE)))


def _made_of(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {"type": "object", "properties": {k: _made_of(v) for k, v in value.items()}, "required": list(value)}
    if isinstance(value, list):
        return {"type": "array", "items": _made_of(value[0])} if value else {"type": "array"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, (int, float)):
        return {"type": "number"}
    return {"type": "string"} if isinstance(value, str) else {}


def answered(said: Any, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """What a model said, read as the form asks: (the value, what is wrong with it; [] when it is in the form)."""
    value = said
    if isinstance(said, str):
        try:
            value = extract_json(said)
        except ValueError:
            if not (kinds := _kinds(schema)) or "string" in kinds or not said.strip():
                return said, [] if said.strip() and (not kinds or "string" in kinds) else ["there is no answer in it"]
            value = said.strip()
            if kinds & {"object", "array"}:
                return value, ["there is no JSON in it"]
    value = mended(value, schema, schema)
    wrong = faults(value, schema, schema)
    if wrong and isinstance(value, dict) and len(value) == 1:  # {"output": {…}}: the answer under one more name
        inner = mended(next(iter(value.values())), schema, schema)
        if not faults(inner, schema, schema):
            return inner, []
    return value, wrong


# -- reading a schema ------------------------------------------------------------------------------------------------------
def _resolved(sch: Any, root: dict[str, Any]) -> dict[str, Any]:
    """A schema with its ``$ref`` into the same schema followed."""
    for _ in range(20):
        ref = sch.get("$ref") if isinstance(sch, dict) else None
        if not isinstance(ref, str) or not ref.startswith("#/"):
            break
        found: Any = root
        for part in ref[2:].split("/"):
            found = found.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(found, dict) else None
        sch = found if isinstance(found, dict) else {}
    return sch if isinstance(sch, dict) else {}


def _kinds(sch: dict[str, Any]) -> set[str]:
    kind = sch.get("type")
    kinds = {kind} if isinstance(kind, str) else {k for k in kind if isinstance(k, str)} if isinstance(kind, list) else set()
    if not kinds and isinstance(sch.get("properties"), dict):
        kinds = {"object"}
    if kinds and sch.get("nullable") is True:
        kinds.add("null")
    return kinds


def _is(value: Any, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    if kind == "integer":
        return isinstance(value, int) or isinstance(value, float) and value.is_integer()
    types: dict[str, Any] = {"string": str, "boolean": bool, "object": dict, "array": list, "number": (int, float)}
    return kind not in types or isinstance(value, types[kind])


def _branches(sch: dict[str, Any]) -> list[Any]:
    found = sch.get("anyOf") or sch.get("oneOf")
    return found if isinstance(found, list) else []


def mended(value: Any, sch: Any, root: dict[str, Any]) -> Any:
    """A value with what is plainly another writing of the right thing written as the schema asks."""
    sch = _resolved(sch, root)
    for branch in _branches(sch):
        made = mended(value, branch, root)
        if not faults(made, branch, root):
            return made
    kinds = _kinds(sch)
    if kinds and not any(_is(value, k) for k in kinds):
        value = _as_kind(value, kinds, sch, root)
    if isinstance(value, dict) and isinstance(sch.get("properties"), dict):
        asked, props = set(sch.get("required") or ()), sch["properties"]
        out = {k: mended(v, props[k], root) if k in props else v for k, v in value.items()}
        # what need not be there and is nothing is not there
        return {k: v for k, v in out.items() if v is not None or k in asked or k not in props
                or _allows_null(props[k], root)}
    if isinstance(value, list) and isinstance(sch.get("items"), dict):
        return [mended(v, sch["items"], root) for v in value]
    if isinstance(value, float) and "integer" in kinds and value.is_integer():
        return int(value)
    if isinstance(value, str) and isinstance(sch.get("enum"), list) and value not in sch["enum"]:
        same = [e for e in sch["enum"] if isinstance(e, str) and e.strip().lower() == value.strip().lower()]
        return same[0] if len(same) == 1 else value
    return value


def _allows_null(sch: Any, root: dict[str, Any]) -> bool:
    sch = _resolved(sch, root)
    kinds = _kinds(sch)
    return not kinds and not _branches(sch) or "null" in kinds or any(_allows_null(b, root) for b in _branches(sch))


def _as_kind(value: Any, kinds: set[str], sch: dict[str, Any], root: dict[str, Any]) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if "integer" in kinds and _WHOLE.fullmatch(text):
            return int(float(text))
        if "number" in kinds and _NUMBER.fullmatch(text):
            number = float(text)
            return int(number) if number.is_integer() and "." not in text else number
        if "boolean" in kinds and text.lower() in (*_YES, *_NO):
            return text.lower() in _YES
        if kinds & {"object", "array"} and text[:1] in "{[" and text:
            try:
                return mended(json.loads(text), sch, root)
            except ValueError:
                pass
        if "null" in kinds and text.lower() in ("", "null", "none"):
            return None
    if "string" in kinds and isinstance(value, (int, float, bool)):
        return json.dumps(value)
    if "array" in kinds and value is not None and not isinstance(value, list):
        return [value]
    if "object" in kinds and isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        return value[0]
    return value


def faults(value: Any, sch: Any, root: dict[str, Any], at: str = "") -> list[str]:
    """What of a value is not as the schema asks, each in words that name the place."""
    sch = _resolved(sch, root)
    here = at or "the answer"
    if "const" in sch and value != sch["const"]:
        return [f"{here} must be {_shown(sch['const'])}"]
    if isinstance(sch.get("enum"), list) and value not in sch["enum"]:
        return [f"{here} is {_shown(value)}, and must be one of {', '.join(_shown(e) for e in sch['enum'][:12])}"]
    branches = _branches(sch)
    if branches and all(faults(value, b, root, at) for b in branches):
        return min((faults(value, b, root, at) for b in branches), key=len)
    out: list[str] = []
    for part in sch.get("allOf") if isinstance(sch.get("allOf"), list) else []:
        out += faults(value, part, root, at)
    kinds = _kinds(sch)
    if kinds and not any(_is(value, k) for k in kinds):
        return [*out, f"{here} is {_kind_of(value)}, and must be {' or '.join(sorted(kinds))}"]
    if isinstance(value, dict):
        props = sch.get("properties") if isinstance(sch.get("properties"), dict) else {}
        out += [f"{_in(at, k)} is missing" for k in sch.get("required") or [] if k not in value]
        if sch.get("additionalProperties") is False:
            out += [f"{_in(at, k)} is not asked for" for k in value if k not in props]
        for k, v in value.items():
            if k in props:
                out += faults(v, props[k], root, _in(at, k))
    elif isinstance(value, list):
        if len(value) < _whole(sch, "minItems", 0):
            out.append(f"{here} has {len(value)} parts, and must have {sch['minItems']} at least")
        if len(value) > _whole(sch, "maxItems", len(value)):
            out.append(f"{here} has {len(value)} parts, and must have {sch['maxItems']} at most")
        if isinstance(sch.get("items"), dict):
            for i, v in enumerate(value):
                out += faults(v, sch["items"], root, f"{at}[{i}]")
    elif isinstance(value, str):
        if len(value) < _whole(sch, "minLength", 0):
            out.append(f"{here} is shorter than {sch['minLength']} characters")
        if len(value) > _whole(sch, "maxLength", len(value)):
            out.append(f"{here} has {len(value)} characters, and must have {sch['maxLength']} at most")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        for key, wrong, word in (("minimum", lambda x: value < x, "below"), ("maximum", lambda x: value > x, "above")):
            if isinstance(sch.get(key), (int, float)) and wrong(sch[key]):
                out.append(f"{here} is {_shown(value)}, {word} {_shown(sch[key])}")
    return out


def _whole(sch: dict[str, Any], key: str, default: int) -> int:
    return sch[key] if isinstance(sch.get(key), int) else default


def _in(at: str, key: str) -> str:
    return f"{at}.{key}" if at else key


def _shown(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 60 else text[:59] + "…"


def _kind_of(value: Any) -> str:
    return next((k for k in ("null", "boolean", "integer", "number", "string", "array", "object") if _is(value, k)),
                type(value).__name__)
