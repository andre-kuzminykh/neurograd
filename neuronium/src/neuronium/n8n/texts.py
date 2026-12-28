"""The settings of a node of n8n as the steps of a process here have them: texts with formulas, conditions, types.

There a text is a formula when it begins with ``=``, and what is counted stands in ``{{ … }}``; here a formula marks itself
(``{{= … }}``), and one from elsewhere is lenient (``{{=? … }}``): a field that is not there is empty, as it is there.
"""
from __future__ import annotations

import json
import re
from contextvars import ContextVar
from typing import Any

from .. import script
from ..skills.expr import REF

BEGIN, END = "{{=? ", " }}"
# the formulas of a node that cannot be read, while it is laid out: often a place that a person is to fill in
UNREAD: ContextVar[list[str] | None] = ContextVar("unread", default=None)
_MADE = re.compile(r"/\*n8n-auto-generated-fromAI-override\*/\s*")  # a mark of the editor there, for itself
# the reason of a failure: there a record with a message at some nodes and a text at others, here always a text
_REASON = re.compile(r"(\$json|\$input\.(?:item|first\(\)|last\(\))\.json|item\.json)\.error\.(?:message|description)\b")


def text(value: Any) -> Any:
    """A setting as a step has it. A list and a record are read through; what a person picked from a list there
    (``{"__rl": true, "value": …}``) is its value."""
    if isinstance(value, dict):
        if "__rl" in value:
            return text(value.get("value"))
        return {k: text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [text(v) for v in value]
    if not isinstance(value, str):
        return value
    if not value.startswith("="):
        return plain(value)
    out = []
    for part, counted in parts(value[1:]):
        if counted and not _reads(part):
            if (unread := UNREAD.get()) is not None:
                unread.append(part.strip())
            part, counted = "{{" + part + "}}", False
        out.append(formula(part) if counted else plain(part))
    return "".join(out)


def formula(code: str) -> str:
    """A formula with its marks. One that ends with a remark ends with its line: the marks after it would be a part of it."""
    code = _REASON.sub(r"\1.error", _MADE.sub("", code.strip()))
    return BEGIN + code + ("\n" if "//" in code.rpartition("\n")[2] else "") + END


def plain(value: str) -> str:
    """A text that is to stay as it is, though it may look like one with places to fill in."""
    return value.replace("{{", '{{= "{{" }}') if script.OPEN in value or REF.search(value) else value


def parts(value: str) -> list[tuple[str, bool]]:
    """A text with ``{{ … }}`` in it, taken apart: each piece, and whether it is counted. A formula ends at the first
    ``}}`` up to which it can be read."""
    out: list[tuple[str, bool]] = []
    at = 0
    while (begin := value.find("{{", at)) >= 0:
        end = first = value.find("}}", begin + 2)
        if first < 0:
            break
        while end >= 0 and not _reads(value[begin + 2:end]):
            end = value.find("}}", end + 1)
        end = first if end < 0 else end
        if begin > at:
            out.append((value[at:begin], False))
        code = value[begin + 2:end]
        if code.strip():
            out.append((code, True))
        at = end + 2
    if at < len(value):
        out.append((value[at:], False))
    return out


def _reads(code: str) -> bool:
    try:
        script.formula(code.strip())
    except script.ScriptError:
        return False
    return True


def is_counted(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("=") and "{{" in value


def code_of(value: Any) -> str | None:
    """The one formula that a setting is, without its marks; None when it is another text."""
    if not is_counted(value):
        return None
    found = parts(value[1:].strip())
    return found[0][0].strip() if len(found) == 1 and found[0][1] else None


def as_code(value: Any) -> str:
    """A setting as a part of a formula: its own formula in brackets, a text with formulas in it put together, any other
    value written out."""
    if isinstance(value, dict) and "__rl" in value:
        value = value.get("value")
    if not is_counted(value):
        return json.dumps(value[1:] if isinstance(value, str) and value.startswith("=") else value, ensure_ascii=False)
    code = code_of(value)
    if code is not None:
        return f"({code})"
    return "[" + ", ".join(f"({p})" if counted else json.dumps(p, ensure_ascii=False)
                           for p, counted in parts(value[1:])) + '].join("")'


def field(value: Any) -> str:
    """The name of a field: ``customer.name``; a formula that gives one stays a formula."""
    made = text(value)
    return re.sub(r"^\$?json\.", "", made.strip()) if isinstance(made, str) else str(made or "")


def names(value: Any) -> list[str]:
    """Names of fields, written there as a text with commas."""
    value = value.get("value") if isinstance(value, dict) else value
    found = value if isinstance(value, list) else str(value or "").removeprefix("=").split(",")
    return [n for v in found if (n := field(str(v).strip()))]


def group(value: Any, name: str) -> list[dict[str, Any]]:
    """The entries that a person added one by one there: ``{"values": [{…}, …]}``."""
    found = value.get(name) if isinstance(value, dict) else None
    return [v for v in found if isinstance(v, dict)] if isinstance(found, list) else [found] if isinstance(found, dict) else []


# -- types ------------------------------------------------------------------------------------------------------------------
TYPES = {"string": "text", "number": "number", "boolean": "yesno", "array": "list", "object": "record", "dateTime": "date",
         "stringValue": "text", "numberValue": "number", "booleanValue": "yesno", "arrayValue": "list", "objectValue": "record",
         "binary": ""}

# -- conditions ---------------------------------------------------------------------------------------------------------------
# what a condition asks there, and here: the word, and what both sides are read as
_ORDER = {"equals": "=", "notEquals": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "after": ">", "afterOrEquals": ">=",
          "before": "<", "beforeOrEquals": "<="}
_TEXTS = {"contains": "has", "notContains": "has not", "startsWith": "starts", "notStartsWith": "starts not",
          "endsWith": "ends", "notEndsWith": "ends not", "regex": "matches", "notRegex": "matches not"}
_ALONE = {"exists": "exists", "notExists": "missing", "empty": "empty", "notEmpty": "filled", "true": "true",
          "false": "false"}
_LENGTH = {"lengthEquals": "=", "lengthNotEquals": "!=", "lengthGt": ">", "lengthLt": "<", "lengthGte": ">=",
           "lengthLte": "<="}
_AS = {"string": "text", "number": "number", "dateTime": "date", "boolean": "yesno"}
# the same as they were written in the first versions of the nodes
_OLD = {"equal": "equals", "notEqual": "notEquals", "larger": "gt", "largerEqual": "gte", "smaller": "lt",
        "smallerEqual": "lte", "isEmpty": "empty", "isNotEmpty": "notEmpty"}


def condition(value: Any) -> Any:
    """What a node asks of an item, in the form that ``rows.keep`` and ``rows.split`` read."""
    value = value if isinstance(value, dict) else {}
    if not isinstance(value.get("conditions"), list):
        return _old(value)
    options = value.get("options") if isinstance(value.get("options"), dict) else {}
    case = bool(options.get("caseSensitive"))
    asked = [_asked(c, case) for c in value["conditions"] if isinstance(c, dict)]
    return _together(asked, str(value.get("combinator") or "and") == "or")


def _together(asked: list[Any], any_: bool) -> Any:
    return asked[0] if len(asked) == 1 else {"any" if any_ else "all": asked}


def _asked(c: dict[str, Any], case: bool) -> dict[str, Any]:
    operator = c.get("operator") if isinstance(c.get("operator"), dict) else {}
    kind, what = str(operator.get("type") or "string"), str(operator.get("operation") or "equals")
    return one(kind, what, c.get("leftValue"), c.get("rightValue"), case)


def one(kind: str, what: str, left: Any, right: Any, case: bool = True) -> dict[str, Any]:
    """One question about two values. ``kind``: what they are; ``what``: the question, as it is called there."""
    made: dict[str, Any] = {"left": text(left)}
    what = _OLD.get(what, what[:1].lower() + what[1:])
    if what in _ALONE:
        made["is"] = _ALONE[what]
        return made
    if what in _LENGTH:
        return {**made, "is": _LENGTH[what], "right": text(right), "as": "length"}
    if what in _TEXTS:
        made.update({"is": _TEXTS[what], "right": text(right)})
    elif what in _ORDER:
        made.update({"is": _ORDER[what], "right": text(right)})
        if kind in _AS:
            made["as"] = _AS[kind]
    else:
        raise ValueError(f"a condition asks {what!r}, which is not known here")
    if not case and kind in ("string", "array"):
        made["case"] = False
    return made


def _old(value: dict[str, Any], any_: bool = False) -> Any:
    """``{"string": [{"value1", "operation", "value2"}], "number": [...]}``: the first versions."""
    asked = [one(kind, str(c.get("operation") or _FIRST.get(kind, "equal")), c.get("value1"), c.get("value2"))
             for kind, group_ in value.items() if isinstance(group_, list) for c in group_ if isinstance(c, dict)]
    return _together(asked, any_)


_FIRST = {"number": "smaller", "dateTime": "after"}  # what a question is when the file leaves it out


def old_condition(value: Any, any_: bool) -> Any:
    return _old(value if isinstance(value, dict) else {}, any_)
