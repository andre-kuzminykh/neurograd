"""The family's shared contracts, as Syntropy reads them.

The canonical files live in the repository's ``contracts/`` folder. Syntropy keeps byte-identical copies in its
own package (the ``*.schema.json`` files next to this module), so that it can be published and used alone; the
family's integration tests fail when a copy drifts. Nothing here is imported from another framework: the
validator below is a copy of the host's, which the family's rules allow (copying is allowed, importing is not).

* ``neurograd.journal/1`` — one decision: who decided what about which result, why, and by which checklist.
* ``neurograd.artifact/1`` — what a plug-in (an Adapter such as Syntropy) asks the host to put into service.

``validate`` checks an instance against a schema. It implements the part of JSON Schema these contracts use
(``type``, ``required``, ``properties``, ``enum``, ``const``, ``items``, ``minimum``, ``maximum``,
``minLength``, ``pattern``), with the standard library only.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

JOURNAL = "neurograd.journal/1"
ARTIFACT = "neurograd.artifact/1"
_FILES = {JOURNAL: "journal-1.schema.json", ARTIFACT: "artifact-1.schema.json"}
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


@lru_cache(maxsize=None)
def schema(name: str) -> dict[str, Any]:
    """The JSON Schema of a contract by its format name (``neurograd.journal/1``)."""
    if name not in _FILES:
        raise KeyError(f"no contract {name!r}; known: {', '.join(_FILES)}")
    return json.loads((Path(__file__).parent / _FILES[name]).read_text(encoding="utf-8"))


def validate(instance: Any, contract: str | dict[str, Any]) -> list[str]:
    """Problems with ``instance`` under a contract (its name or its schema); ``[]`` when it conforms."""
    sch = schema(contract) if isinstance(contract, str) else contract
    problems: list[str] = []
    _check(instance, sch, "$", problems)
    return problems


def _is(value: Any, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[kind])


def _check(value: Any, sch: dict[str, Any], at: str, out: list[str]) -> None:
    if "const" in sch and value != sch["const"]:
        out.append(f"{at}: must be {sch['const']!r}")
        return
    if "enum" in sch and value not in sch["enum"]:
        out.append(f"{at}: {value!r} is not one of {sch['enum']}")
        return
    kinds = sch.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        if not any(_is(value, k) for k in kinds):
            out.append(f"{at}: expected {' or '.join(kinds)}, got {type(value).__name__}")
            return
    if isinstance(value, dict):
        for key in sch.get("required") or []:
            if key not in value:
                out.append(f"{at}: missing {key!r}")
        for key, sub in (sch.get("properties") or {}).items():
            if key in value:
                _check(value[key], sub, f"{at}.{key}", out)
    elif isinstance(value, list) and isinstance(sch.get("items"), dict):
        for i, item in enumerate(value):
            _check(item, sch["items"], f"{at}[{i}]", out)
    elif isinstance(value, str):
        if len(value) < int(sch.get("minLength", 0)):
            out.append(f"{at}: shorter than {sch['minLength']}")
        if sch.get("pattern") and not re.search(sch["pattern"], value):
            out.append(f"{at}: does not match {sch['pattern']}")
    elif _is(value, "number"):
        if "minimum" in sch and value < sch["minimum"]:
            out.append(f"{at}: below {sch['minimum']}")
        if "maximum" in sch and value > sch["maximum"]:
            out.append(f"{at}: above {sch['maximum']}")
