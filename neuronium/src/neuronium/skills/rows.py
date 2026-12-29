"""Operations on rows: the ``rows.*`` kind of code operations, with which a process is put together by hand (NG-1702).

Each takes the rows that came to its step (``flow``) and gives rows, or sorts them into exits (``rows.split``: the edges
after it are named by them). It works on all of them at once, costs no model call, and its texts are filled in for every
row: ``{"fields": {"total": "{{= $json.price * $json.count }}"}}``.

A field is named by its path: ``customer.address.city``, ``lines.0.sum``. A condition is a formula (``= $json.total >
100``), or parts a person can choose on a page: ``{"left": "{{= $json.total }}", "is": ">", "right": 100}``; several are
put together with ``{"all": [...]}`` and ``{"any": [...]}``.
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .. import script
from ..attached import is_card
from ..script import Run, apart
from ..script.dates import DateTime, moment
from ..script.values import to_str
from ..tools.base import ToolError
from ..util import as_text, clip
from .expr import FORMULA, INPUT, REF, StepError, render, truthy
from .flow import SECONDS, STEPS, UNSAID, Exits, Place, Plain, Rows, read, rows, shown, some_failed, with_error
from .remembered import MOST, who

if TYPE_CHECKING:  # pragma: no cover
    from .flow import Flow


class RowsError(StepError):
    """An operation on rows cannot be done as it is written, or not on this row; the message says why."""


# what an operation says of a row it cannot work on
FAILS = (StepError, ToolError, KeyError, TypeError, ValueError, ZeroDivisionError, re.error)


class At:
    """Where such an operation stands: the rows that came to it, and what its texts come to for each of them."""

    def __init__(self, env: dict[str, Any], ctx: Any = None) -> None:
        self.env, self.ctx = env, ctx  # ``ctx``: the run, where the operation needs it (a wait that a person ends)
        self.flow: Flow | Plain = env.get("$") or Plain(env)

    def rows(self, template: Any = None) -> tuple[list[Any], list[Place]]:
        """The rows that came, or the ones a template gives, and where each stands."""
        if template in (None, "", INPUT):
            return self.flow.came(), self.flow.places(self.flow.op)
        if self.flow.unmade(template):
            return [], []
        return rows(render(template, self.env)), self.flow.of(template)

    def fill(self, template: Any, index: int = 0, row: Any = None, over: list[Any] | None = None) -> Any:
        """A template filled in for one row."""
        if not _to_fill(template):
            return template
        here = self.flow if over is None or self.flow.items is over else self.flow.over(over)
        return render(template, {**self.env, "item": row, "index": index, "$": here})


def each(at: At, came: list[Any], where: list[Place], make: Callable[[int, Any], Any]) -> Rows:
    """What an operation makes of every row by itself: ``make(i, row)`` gives a row, or a list of them. A row it cannot
    work on goes its own way when the step has one for it (``Flow.lets``), and is no failure of the others."""
    out: list[Any] = []
    origin: list[list[Place]] = []
    aside: list[tuple[int, Any]] = []
    failed: list[str] = []
    for i, row in enumerate(came):
        try:
            made = make(i, row)
        except FAILS as exc:
            if not at.flow.lets:
                raise
            failed.append(str(exc))
            if at.flow.lets == "edge":
                aside.append((i, with_error(row, failed[-1])))
                continue
            made = with_error(row, failed[-1])
        for r in made if isinstance(made, list) else [made]:
            out.append(r)
            origin.append([where[i]] if i < len(where) else [])
    return Rows(out, origin if where else None, aside, some_failed(len(failed), len(came), failed[0]) if failed else "")


def _to_fill(value: Any) -> bool:
    if isinstance(value, str):
        return FORMULA in value or REF.search(value) is not None
    return any(_to_fill(v) for v in (value.values() if isinstance(value, dict) else value)) \
        if isinstance(value, (dict, list)) else False


# -- fields by their paths ----------------------------------------------------------------------------------------------
_PATH = re.compile(r"\[\s*(?:'([^']*)'|\"([^\"]*)\"|(\d+))\s*\]|([^.\[\]]+)")
_NONE = object()


def path_of(name: Any) -> list[str]:
    """The parts of a field's name: ``a.b[0]['c d']``; ``$json.`` before it is left out."""
    text = re.sub(r"^\$json\.", "", str(name).strip())
    return [next(p for p in m.groups() if p is not None) for m in _PATH.finditer(text)]


def get(row: Any, name: Any, default: Any = None) -> Any:
    """A field of a row, by its name as it is, or by its path."""
    if isinstance(row, dict) and name in row:
        return row[name]
    for key in path_of(name):
        if isinstance(row, dict) and key in row:
            row = row[key]
        elif isinstance(row, list) and key.isdigit() and int(key) < len(row):
            row = row[int(key)]
        else:
            return default
    return row


def put(row: dict[str, Any], name: Any, value: Any, *, whole: bool = False) -> None:
    """Writes a field, making the records on its way; ``whole``: the name is one field, whatever dots it has."""
    path = [str(name)] if whole else path_of(name) or [str(name)]
    for i, key in enumerate(path[:-1]):
        inner = row[int(key)] if isinstance(row, list) and key.isdigit() and int(key) < len(row) else \
            row.get(key) if isinstance(row, dict) else None
        if not isinstance(inner, (dict, list)):
            inner = [] if path[i + 1].isdigit() else {}
            _write(row, key, inner)
        row = inner  # type: ignore[assignment]
    _write(row, path[-1], value)


def _write(where: Any, key: str, value: Any) -> None:
    if isinstance(where, dict):
        where[key] = value
    elif key.isdigit() and int(key) < 100_000:
        where.extend([None] * (int(key) + 1 - len(where)))
        where[int(key)] = value
    else:
        raise RowsError(f"a list has no field {key!r}")


def drop(row: Any, name: Any) -> None:
    """Takes a field out."""
    if isinstance(row, dict) and name in row:
        del row[name]
        return
    path = path_of(name)
    inner = get(row, ".".join(path[:-1])) if len(path) > 1 else row
    if isinstance(inner, dict) and path:
        inner.pop(path[-1], None)


def copied(row: Any) -> Any:
    """A row that can be changed: the parts of it are copies."""
    if isinstance(row, dict):
        return {k: copied(v) for k, v in row.items()}
    return [copied(v) for v in row] if isinstance(row, list) else row


def as_row(row: Any) -> dict[str, Any]:
    return row if isinstance(row, dict) else {"data": row}


def listed(value: Any) -> list[str]:
    """Names of fields written as a list or as a text with commas."""
    if isinstance(value, str):
        value = value.split(",")
    return [str(v).strip() for v in value or [] if str(v).strip()]


# -- types ----------------------------------------------------------------------------------------------------------------
TYPES = ("text", "number", "yesno", "list", "record", "date")


def typed(value: Any, kind: str, name: str = "") -> Any:
    """A value as its field is to have it; ``RowsError`` when it cannot be that."""
    if value is None or not kind:
        return value
    try:
        if kind == "text":
            return value if isinstance(value, str) else as_text(value) if isinstance(value, (dict, list)) else to_str(value)
        if kind == "number":
            return number(value)
        if kind == "yesno":
            return yesno(value)
        if kind in ("list", "record"):
            made = read(value) if isinstance(value, str) else value
            if isinstance(made, list if kind == "list" else dict):
                return made
            raise ValueError
        if kind == "date":
            return to_str(date(value))
    except (ValueError, TypeError):
        pass
    wanted = {"text": "a text", "number": "a number", "yesno": "yes or no", "list": "a list", "record": "a record",
              "date": "a date"}.get(kind, kind)
    raise RowsError((f"the field {name!r} is to be " if name else "") + f"{wanted}, and it is {clip(as_text(value), 80)!r}")


def number(value: Any) -> int | float:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip() if isinstance(value, str) else ""
    if not text and not isinstance(value, str):
        raise ValueError(value)
    made = float(text or 0) if not re.fullmatch(r"0[xob][\da-f]+", text, re.I) else int(text, 0)
    if made != made or made in (float("inf"), float("-inf")):
        raise ValueError(value)
    return int(made) if made == int(made) and abs(made) < 2 ** 53 else made


def yesno(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    said = str(value).strip().lower() if isinstance(value, (str, int, float)) else ""
    if said in ("true", "1", "yes"):
        return True
    if said in ("false", "0", "no"):
        return False
    raise ValueError(value)


def date(value: Any) -> DateTime:
    """A point in time, however it is written; ``ValueError`` when it is none."""
    made = moment(value)
    if made is None or not made.valid:
        raise ValueError(value)
    return made


# -- conditions -------------------------------------------------------------------------------------------------------------
# what a condition may ask, by its left side alone, and against its right side
ALONE: dict[str, Callable[[Any], bool]] = {
    "exists": lambda a: a is not None, "missing": lambda a: a is None,
    "empty": lambda a: a is None or a == "" or isinstance(a, (list, dict)) and not a,
    "filled": lambda a: not (a is None or a == "" or isinstance(a, (list, dict)) and not a),
}
TEXTS: dict[str, Callable[[str, str], bool]] = {
    "has": lambda a, b: b in a, "starts": lambda a, b: a.startswith(b), "ends": lambda a, b: a.endswith(b),
}
ORDER: dict[str, Callable[[Any, Any], bool]] = {
    "=": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
}
ASKS = (*ALONE, "true", "false", *ORDER, *TEXTS, *(f"{k} not" for k in TEXTS), "matches", "matches not")
AS = ("", "text", "number", "date", "yesno", "length")


def holds(where: Any, at: At, row: Any, index: int = 0, over: list[Any] | None = None) -> bool:
    """Whether a condition is true of a row."""
    if where in (None, "", [], {}):
        return True
    if isinstance(where, str):
        env = {**at.env, "item": row, "index": index, "$": at.flow if over is None else at.flow.over(over)}
        return truthy(where, env)
    if isinstance(where, list):
        return all(holds(w, at, row, index, over) for w in where)
    if "all" in where:
        return all(holds(w, at, row, index, over) for w in where["all"])
    if "any" in where:
        return any(holds(w, at, row, index, over) for w in where["any"])
    left, right = at.fill(where.get("left"), index, row, over), at.fill(where.get("right"), index, row, over)
    return judged(left, str(where.get("is") or "="), right, str(where.get("as") or ""), bool(where.get("case", True)))


def judged(left: Any, asks: str, right: Any = None, kind: str = "", case: bool = True) -> bool:
    """One question about two values. ``kind``: what both are read as; ``case``: whether capital letters count."""
    if asks in ALONE:
        return ALONE[asks](left)
    if asks in ("true", "false"):
        try:
            said = yesno(left)
        except ValueError:
            said = script.truthy(left)
        return said is (asks == "true")
    name, _, no = asks.rpartition(" ")
    if no == "not" and name in (*TEXTS, "matches"):
        return not judged(left, name, right, kind, case)
    if asks == "has" and isinstance(left, list):
        return any(_same(a, right, case) for a in left)
    if asks in TEXTS or asks == "matches":
        a, b = _words(left), _words(right)
        if asks == "matches":
            return _matches(a, b, case)
        return TEXTS[asks](*((a, b) if case else (a.lower(), b.lower())))
    if asks not in ORDER:
        raise RowsError(f"a condition cannot ask {asks!r}: use one of {', '.join(ASKS)}")
    return _ordered(left, asks, right, kind, case)


def _ordered(left: Any, asks: str, right: Any, kind: str, case: bool) -> bool:
    if kind == "length":
        left, kind = len(left) if isinstance(left, (list, dict, str)) else 0, "number"
    if kind == "text":
        left, right = _words(left), _words(right)
    elif kind in ("number", "date", "yesno"):
        if left is None or right is None:
            return (left is None) == (right is None) if asks == "=" else (left is None) != (right is None) \
                if asks == "!=" else False
        read_as: Any = {"number": number, "date": lambda v: date(v).ms, "yesno": yesno}[kind]
        try:
            left, right = read_as(left), read_as(right)
        except (ValueError, TypeError):
            raise RowsError(f"a condition compares {clip(as_text(left), 60)!r} with {clip(as_text(right), 60)!r} as "
                            f"{'numbers' if kind == 'number' else 'dates' if kind == 'date' else 'yes or no'}") from None
    elif asks in ("=", "!="):
        return _same(left, right, case) is (asks == "=")
    else:
        try:
            left, right = number(left), number(right)
        except (ValueError, TypeError):
            left, right = _words(left), _words(right)
    if not case and isinstance(left, str) and isinstance(right, str):
        left, right = left.lower(), right.lower()
    return ORDER[asks](left, right)


def _same(a: Any, b: Any, case: bool = True) -> bool:
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return read(a) == read(b)
    if a is None or b is None:
        return a is b or (a in (None, "") and b in (None, ""))
    x, y = to_str(a), to_str(b)
    return x == y or not case and x.lower() == y.lower()


def _words(value: Any) -> str:
    return "" if value is None else value if isinstance(value, str) else as_text(value) \
        if isinstance(value, (dict, list)) else to_str(value)


def _matches(text: str, pattern: str, case: bool) -> bool:
    m = re.fullmatch(r"/(.*)/([a-z]*)", pattern, re.S)
    source, flags = (m.group(1), m.group(2)) if m else (pattern, "")
    if not case and "i" not in flags:
        flags += "i"
    given = {"source": source, "flags": "".join(f for f in flags if f in "imsu"), "text": text}
    test = "RegExp(source, flags).test(text)"
    try:
        try:
            return script.value(test, given, Run(steps=STEPS, seconds=SECONDS))
        except script.Risky:  # it may take for ever: in a process of its own, which is stopped in time
            return apart.run({"formula": test, "given": given, "came": []}, seconds=SECONDS)["value"]
    except (script.Thrown, script.Limit, apart.Failed) as exc:
        raise RowsError(f"the pattern {clip(pattern, 80)!r}: {exc}") from exc


# -- the operations -----------------------------------------------------------------------------------------------------------
def start(a: dict[str, Any], at: At) -> Any:
    """What the process was started with: the rows it was given (``rows``), or one record with its inputs, or its task.
    One that was given nothing begins with the ``sample``: a record, or a list of them."""
    given = at.env.get("inputs") or {}
    if "rows" in given:
        return Rows(rows(given["rows"]))
    record = {k: v for k, v in given.items() if not k.startswith("$") and k != "task"}
    if not record and at.env.get("task") and not given.get(UNSAID):
        said = read(at.env["task"])
        record = said if isinstance(said, dict) else {"task": at.env["task"]}
    return [record] if record or not isinstance(a.get("sample"), (dict, list)) else rows(copied(a["sample"]))


def same(a: dict[str, Any], at: At) -> Any:
    """The rows as they came."""
    came, where = at.rows(a.get("rows"))
    return Rows(came, [[p] for p in where] if where else None)


def fields(a: dict[str, Any], at: At) -> Any:
    """Writes fields into every row; ``keep``: which of its own fields a row keeps."""
    came, where = at.rows(a.get("rows"))
    wanted = a.get("fields") or {}
    if isinstance(wanted, dict):
        wanted = [{"name": k, "value": v} for k, v in wanted.items()]
    types, keep, loose = a.get("types") or {}, a.get("keep", "all"), bool(a.get("loose"))
    whole = a.get("paths") is False  # a name with dots is one field

    def make(i: int, was: Any) -> dict[str, Any]:
        row = as_row(was)
        made = copied(row) if keep in ("all", True, None) else {}
        if isinstance(keep, (list, tuple)) or isinstance(keep, str) and keep not in ("all", "none"):
            for name in listed(keep):
                if (value := get(row, name, _NONE)) is not _NONE:
                    put(made, name if whole else path_of(name)[-1], copied(value), whole=whole)
        for name in listed(a.get("drop")):
            drop(made, name)
        if a.get("json") not in (None, ""):
            given = read(at.fill(a["json"], i, was, came))
            if not isinstance(given, dict):
                raise RowsError(f"row {i + 1}: the text of the new row is no record: {clip(as_text(given), 120)!r}")
            made.update(given)
        for f in wanted:
            name = str(at.fill(f.get("name"), i, was, came))
            value, kind = at.fill(f.get("value"), i, was, came), str(f.get("type") or types.get(name) or "")
            try:
                value = typed(value, kind, name)
            except RowsError as exc:
                if not loose:
                    raise RowsError(f"row {i + 1}: {exc}") from None
            put(made, name, copied(value), whole=whole)
        return made
    return each(at, came, where, make)


def keep(a: dict[str, Any], at: At) -> Any:
    """The rows for which a condition is true."""
    came, where = at.rows(a.get("rows"))
    return each(at, came, where, lambda i, r: [r] if _of_row(i, lambda: holds(a.get("where"), at, r, i, came)) else [])


def _of_row(i: int, ask: Callable[[], bool]) -> bool:
    try:
        return ask()
    except ValueError as exc:  # it says which row it could not judge
        raise RowsError(f"row {i + 1}: {exc}") from None


def leave(a: dict[str, Any], at: At) -> dict[str, Rows]:
    """The rows of several steps, each by an exit of its own: how a group is left from more places than one (``exits``:
    ``{"done": "{{check.yes}}", "again": ["{{pause}}", "{{check.no}}"]}``)."""
    out = {}
    for name, sources in (a.get("exits") or {}).items():
        lists = [at.rows(t) for t in (sources if isinstance(sources, list) else [sources])]
        out[str(name)] = Rows([r for found, _ in lists for r in found], _joined(lists))
    return out


def split(a: dict[str, Any], at: At) -> dict[str, Rows]:
    """Sorts rows into exits: the first whose condition is true takes a row (``every``: each of them does); ``else``: the
    exit of the ones no condition took. ``by``: a text that gives the exit's name, or its number from 0."""
    came, where = at.rows(a.get("rows"))
    exits = [e if isinstance(e, dict) else {"name": e} for e in a.get("exits") or []]
    names_ = [str(e.get("name")) for e in exits]
    rest = str(a.get("else") or "")
    out: dict[str, Any] = {n: Rows([], [] if where else None) for n in [*names_, *([rest] if rest else [])]}

    def taken(i: int, r: Any) -> list[str]:
        if a.get("by") not in (None, ""):
            said = at.fill(a["by"], i, r, came)
            said = names_[said] if isinstance(said, int) and not isinstance(said, bool) and 0 <= said < len(names_) \
                else to_str(said)
            return [said] if said in names_ else []
        found = []
        for e in exits:
            if _of_row(i, lambda e=e: holds(e.get("where"), at, r, i, came)):
                found.append(str(e.get("name")))
                if not a.get("every"):
                    break
        return found
    failed: list[tuple[int, Any]] = []
    for i, r in enumerate(came):
        try:
            names = taken(i, r)
        except FAILS as exc:
            if not at.flow.lets:
                raise
            failed.append((i, with_error(r, str(exc))))
            continue
        for name in names or ([rest] if rest else []):
            out[name].append(r)
            if where:
                out[name].origin.append([where[i]])
    return Exits(out, failed, some_failed(len(failed), len(came), failed[0][1]["error"])) if failed else out


def sort(a: dict[str, Any], at: At) -> Any:
    """Puts rows in order by fields; one with ``-`` before its name goes down. ``shuffle``: by chance."""
    came, where = at.rows(a.get("rows"))
    order = list(range(len(came)))
    if a.get("shuffle"):
        random.shuffle(order)
    for name in reversed(listed(a.get("by"))):
        down = name.startswith("-")
        order.sort(key=lambda i, name=name.lstrip("-"): _rank(get(came[i], name)), reverse=down)
        order.sort(key=lambda i, name=name.lstrip("-"): get(came[i], name) is None)  # the ones without it stand last
    return Rows([came[i] for i in order], [[where[i]] for i in order] if where else None)


def _rank(value: Any) -> tuple[int, Any]:
    if isinstance(value, bool):
        return 0, int(value)
    if isinstance(value, (int, float)):
        return 0, value
    return 1, _words(value).lower()


def limit(a: dict[str, Any], at: At) -> Any:
    """The first rows, or the last."""
    came, where = at.rows(a.get("rows"))
    most = max(0, int(number(at.fill(a.get("most", 1)))))
    part = slice(-most if most else len(came), None) if a.get("from") == "end" else slice(0, most)
    return Rows(came[part], [[p] for p in where[part]] if where else None)


def _key(row: Any, by: list[str], without: list[str]) -> str:
    if by:
        row = [get(row, n) for n in by]
    elif without:
        row = copied(row)
        for n in without:
            drop(row, n)
    return json.dumps(row, sort_keys=True, default=str)


def unique(a: dict[str, Any], at: At) -> Any:
    """Takes out the rows that repeat an earlier one, in all their fields or in the ones named."""
    came, where = at.rows(a.get("rows"))
    by, without, seen, kept = listed(a.get("by")), listed(a.get("without")), set(), []
    for i, r in enumerate(came):
        key = _key(r, by, without)
        if key not in seen:
            seen.add(key)
            kept.append(i)
    return Rows([came[i] for i in kept], [[where[i]] for i in kept] if where else None)


def spread(a: dict[str, Any], at: At) -> Any:
    """Makes a row of every part of a list that a row has in a field. ``as``: the field the part goes into (a part that
    is a record is the new row itself without it); ``keep``: the fields of the old row that each new one has too."""
    came, where = at.rows(a.get("rows"))
    keep_ = a.get("keep", "none")
    into = listed(a.get("as"))

    def make(i: int, r: Any) -> list[Any]:
        names_ = listed(at.fill(a.get("field"), i, r, came))
        lists, out = [], []
        for name in names_:
            value = r if name in ("data", "$json") and not isinstance(r, dict) else read(get(r, name))
            lists.append(value if isinstance(value, list) else list(value.values()) if isinstance(value, dict)
                         else [] if value is None else [value])
        for k in range(max(map(len, lists), default=0)):
            made: dict[str, Any] = {}
            if keep_ == "all":
                made = copied(as_row(r))
                for name in names_:
                    drop(made, name)
            for n, (name, values) in enumerate(zip(names_, lists)):
                if k >= len(values):
                    continue
                if isinstance(values[k], dict) and len(names_) == 1 and not into and keep_ == "none":
                    made.update(copied(values[k]))
                else:
                    target = into[n] if n < len(into) else name
                    put(made, target, copied(values[k]), whole=n >= len(into))
            for name in listed(keep_) if keep_ not in ("all", "none") else []:
                put(made, name, copied(get(r, name)), whole=True)
            out.append(made)
        return out
    return each(at, came, where, make)


def gather(a: dict[str, Any], at: At) -> Any:
    """Makes one row of all. ``into``: a field with the list of the rows (``fields``, ``without``: which of their fields);
    or ``fields``: ``{"names": "customer.name"}``, a list of each field's values (``flat``: lists in one; ``missing``: a
    row without the field gives nothing in its place)."""
    came, where = at.rows(a.get("rows"))
    out: dict[str, Any] = {}
    if a.get("into") or not a.get("fields"):
        only, without = listed(a.get("fields") if not isinstance(a.get("fields"), dict) else []), listed(a.get("without"))
        found = []
        for r in came:
            if isinstance(r, dict) and (only or without):
                r = {k: v for k, v in r.items() if (not only or k in only) and k not in without}
                if not r:
                    continue
            found.append(copied(r))
        put(out, str(a.get("into") or "data"), found, whole=True)
    else:
        wanted = a["fields"] if isinstance(a["fields"], dict) else {path_of(n)[-1]: n for n in listed(a["fields"])}
        for name, field_ in wanted.items():
            values: list[Any] = []
            for r in came:
                value = get(r, field_)
                if not a.get("missing"):
                    if value is None:
                        continue
                    value = [v for v in value if v is not None] if isinstance(value, list) else value
                values += value if isinstance(value, list) and a.get("flat") else [value]
            put(out, name, copied(values))
    return Rows([out], [list(where)] if where else None)


COUNTS: dict[str, Callable[[list[Any]], Any]] = {
    "count": len, "different": lambda v: len({_key(x, [], []) for x in v}),
    "sum": lambda v: _tidy(sum(number(x) for x in v)),
    "average": lambda v: _tidy(sum(number(x) for x in v) / len(v)) if v else None,
    "least": lambda v: min(v, key=_rank, default=None), "most": lambda v: max(v, key=_rank, default=None),
    "list": list, "first": lambda v: v[0] if v else None, "last": lambda v: v[-1] if v else None,
}


def _tidy(value: float) -> int | float:
    return int(value) if value == int(value) and abs(value) < 2 ** 53 else round(value, 12)


def group(a: dict[str, Any], at: At) -> Any:
    """Counts over the rows, for each group of them that has the same values in the fields ``by``: ``{"by": ["city"],
    "count": [{"how": "sum", "field": "total", "as": "sales"}]}``."""
    came, where = at.rows(a.get("rows"))
    by, groups = listed(a.get("by")), {}
    for i, r in enumerate(came):
        groups.setdefault(_key(r, by, []) if by else "", []).append(i)
    out, origin = [], []
    for mine in groups.values():
        made: dict[str, Any] = {}
        for name in by:
            put(made, name, copied(get(came[mine[0]], name)))
        for c in a.get("count") or []:
            how, name = str(c.get("how") or "count"), str(c.get("field") or "")
            values = [came[i] for i in mine] if not name else [
                v for i in mine if (v := get(came[i], name)) is not None and (v != "" or c.get("empty"))]
            label = str(c.get("as") or "_".join(filter(None, (how, name.replace(".", "_")))))
            if how == "join":
                put(made, label, str(c.get("sep", ", ")).join(_words(v) for v in values), whole=True)
                continue
            if how not in COUNTS:
                raise RowsError(f"rows cannot be counted by {how!r}: use one of {', '.join([*COUNTS, 'join'])}")
            try:
                put(made, label, copied(COUNTS[how](values)), whole=True)
            except ValueError as exc:
                raise RowsError(f"{how} of {name!r}: {clip(str(exc), 80)!r} is no number") from None
        out.append(made)
        origin.append([where[i] for i in mine] if where else [])
    if not by and not came:
        return []
    return Rows(out, origin if where else None)


def rename(a: dict[str, Any], at: At) -> Any:
    """Gives fields other names."""
    came, where = at.rows(a.get("rows"))
    out = []
    for r in came:
        made = copied(as_row(r))
        for old, new in (a.get("names") or {}).items():
            if (value := get(made, old, _NONE)) is not _NONE and old != new:
                drop(made, old)
                put(made, new, value)
        out.append(made)
    return Rows(out, [[p] for p in where] if where else None)


# -- two lists and more ---------------------------------------------------------------------------------------------------------
def merge(a: dict[str, Any], at: At) -> Any:
    """Puts several lists together (``inputs``). ``how``: ``append``: one after another; ``place``: the first row with the
    first; ``all``: each with each; ``key``: the ones with the same values in the fields ``on``; ``sql``: as a query says
    over ``input1``, ``input2`` …"""
    lists = [at.rows(t) for t in a.get("inputs") or []]
    how = str(a.get("how") or "append")
    if how == "append":
        return Rows([r for found, _ in lists for r in found], _joined(lists))
    if how == "sql":
        return query(str(at.fill(a.get("query") or "")), [found for found, _ in lists])
    if how == "place":
        return _by_place(a, lists)
    if len(lists) != 2:
        raise RowsError(f"two lists are joined by {how!r}, not {len(lists)}")
    pairs: list[tuple[int | None, int | None]]
    (one, _), (two, _) = lists
    if how == "all":
        pairs = [(i, k) for i in range(len(one)) for k in range(len(two))]
    elif how == "key":
        pairs = _by_key(a, one, two)
    else:
        raise RowsError(f"lists are not joined by {how!r}: use append, place, all, key or sql")
    return _paired(a, lists, pairs)


def _joined(lists: list[tuple[list[Any], list[Place]]]) -> list[list[Place]] | None:
    """Where the rows are from when lists stand one after another; None when it is not known of all."""
    return [[p] for _, where in lists for p in where] if all(len(f) == len(w) for f, w in lists) else None


def _by_place(a: dict[str, Any], lists: list[tuple[list[Any], list[Place]]]) -> Rows:
    sizes = [len(found) for found, _ in lists]
    out, origin = [], []
    for i in range((max if a.get("keep") == "all" else min)(sizes, default=0)):
        made: dict[str, Any] = {}
        for found, _ in _order(a, [(found, where) for found, where in lists if i < len(found)]):
            made = _mixed(made, as_row(found[i]), a)
        out.append(_suffixed(a, [found[i] if i < len(found) else None for found, _ in lists]) if a.get("clash") == "both"
                   else made)
        origin.append([where[i] for _, where in lists if i < len(where)])
    return Rows(out, origin)


def _order(a: dict[str, Any], lists: list[Any]) -> list[Any]:
    """The rows in the order in which they are written over each other: the one that counts comes last."""
    first = a.get("clash") == "first"
    return [*lists[1:], lists[0]] if first and lists else lists


def _by_key(a: dict[str, Any], one: list[Any], two: list[Any]) -> list[tuple[int | None, int | None]]:
    on = [(p, p) if isinstance(p, str) else (str(p[0]), str(p[-1])) for p in
          (a["on"] if isinstance(a.get("on"), list) else listed(a.get("on")))]
    if not on:
        raise RowsError("name the fields by which the rows are joined (on)")
    loose = bool(a.get("loose"))

    def key(row: Any, side: int) -> str | None:
        values = [get(row, p[side]) for p in on]
        if any(v is None for v in values) and not loose:
            return None
        return json.dumps([_words(v).strip().lower() if loose else v for v in values], sort_keys=True, default=str)

    places: dict[str, list[int]] = {}
    for k, r in enumerate(two):
        if (at_ := key(r, 1)) is not None:
            places.setdefault(at_, []).append(k)
    matched: list[tuple[int | None, int | None]] = []
    alone, met = [], set()
    for i, r in enumerate(one):
        at_ = key(r, 0)
        found = places.get(at_, []) if at_ is not None else []
        if a.get("matches") == "first":
            found = found[:1]
        met.update(found)
        if found:
            matched += [(i, k) for k in found]
        else:
            alone.append(i)
    other = [k for k in range(len(two)) if k not in met]
    keep_ = str(a.get("keep") or "both")
    if keep_ not in ("both", "all", "first", "second", "rest"):
        raise RowsError(f"a join keeps both, all, first, second or rest, not {keep_!r}")
    if keep_ == "first":  # every row of the first list, in its order
        return sorted([*matched, *((i, None) for i in alone)], key=lambda p: (p[0], -1 if p[1] is None else p[1]))
    if keep_ == "second":
        return sorted([*matched, *((None, k) for k in other)], key=lambda p: (p[1], -1 if p[0] is None else p[0]))
    rest: list[tuple[int | None, int | None]] = [*((i, None) for i in alone), *((None, k) for k in other)]
    return rest if keep_ == "rest" else [*matched, *rest] if keep_ == "all" else matched


def _paired(a: dict[str, Any], lists: list[tuple[list[Any], list[Place]]],
            pairs: list[tuple[int | None, int | None]]) -> Rows:
    (one, at1), (two, at2) = lists
    give, out, origin, seen = str(a.get("give") or "both"), [], [], set()
    for i, k in pairs:
        left, right = as_row(one[i]) if i is not None else None, as_row(two[k]) if k is not None else None
        if give in ("first", "second"):
            side = i if give == "first" else k
            if side is None or side in seen:
                continue
            seen.add(side)
            made = copied(left if give == "first" else right)
        elif left is None or right is None:
            made = copied(left if right is None else right)
        elif a.get("clash") == "both":
            made = _suffixed(a, [left, right])
        else:
            made = {}
            for r in _order(a, [left, right]):
                made = _mixed(made, r, a)
        out.append(made)
        origin.append([w[x] for w, x in ((at1, i), (at2, k)) if x is not None and x < len(w)])
    return Rows(out, origin)


def _mixed(row: dict[str, Any], over: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
    """One row written over another: a field that both have is the second's (``deep``: records inside are mixed too;
    ``fill``: one that is empty does not cover one that is not)."""
    deep, fill = a.get("deep", True), bool(a.get("fill"))
    made = dict(row)
    for k, v in over.items():
        was = made.get(k)
        if fill and v in (None, "") and k in made:
            continue
        made[k] = _mixed(was, v, a) if deep and isinstance(was, dict) and isinstance(v, dict) else copied(v)
    return made


def _suffixed(a: dict[str, Any], parts: list[Any]) -> dict[str, Any]:
    """Rows side by side in one, each field with the number of its list."""
    return {f"{k}_{n}": copied(v) for n, row in enumerate(parts, 1) if row is not None for k, v in as_row(row).items()}


def query(text: str, lists: list[list[Any]]) -> list[Any]:
    """A query in SQL over the lists ``input1``, ``input2`` …, each a table with a column for every field. It only reads
    them, and is stopped when its time is over."""
    db, until = sqlite3.connect(":memory:"), time.monotonic() + SECONDS
    try:
        db.row_factory = sqlite3.Row
        inside: set[str] = set()
        for n, found in enumerate(lists, 1):
            cols = list(dict.fromkeys(k for r in found for k in as_row(r))) or ["data"]
            quoted = [c.replace('"', '""') for c in cols]
            db.execute(f"CREATE TABLE input{n} ({', '.join(chr(34) + c + chr(34) for c in quoted)})")
            for r in found:
                cells = [as_row(r).get(c) for c in cols]
                inside.update(c for c, v in zip(cols, cells) if isinstance(v, (dict, list)))
                db.execute(f"INSERT INTO input{n} VALUES ({', '.join('?' * len(cols))})",
                           [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else int(v)
                            if isinstance(v, bool) else v for v in cells])
        db.set_authorizer(lambda act, *_: sqlite3.SQLITE_OK if act in (
            sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, 33) else sqlite3.SQLITE_DENY)
        db.set_progress_handler(lambda: time.monotonic() > until, 10_000)
        if hasattr(db, "setlimit"):  # Python 3.11: no text or number of bytes over 20 million
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 20_000_000)
        return [{k: read(v) if k in inside else v for k, v in zip(r.keys(), r)} for r in db.execute(text)]
    except (sqlite3.Error, sqlite3.Warning, OverflowError) as exc:
        raise RowsError(f"the query: {f'it takes longer than {SECONDS:g} seconds' if time.monotonic() > until else exc}"
                        ) from None
    finally:
        db.close()


def compare(a: dict[str, Any], at: At) -> dict[str, Rows]:
    """Compares two lists by the fields ``on``: the exits ``first`` (only there), ``same``, ``different`` and
    ``second``."""
    lists = [at.rows(t) for t in a.get("inputs") or []]
    if len(lists) != 2:
        raise RowsError("two lists are compared")
    (one, at1), (two, at2) = lists
    without = listed(a.get("without"))
    out = {n: Rows([], []) for n in ("first", "same", "different", "second")}
    for i, k in _by_key({**a, "keep": "all"}, one, two):
        if k is None:
            name, made = "first", one[i]
        elif i is None:
            name, made = "second", two[k]
        else:
            x, y = as_row(one[i]), as_row(two[k])
            other = [f for f in dict.fromkeys([*x, *y]) if f not in without and x.get(f) != y.get(f)]
            name = "different" if other else "same"
            made = {"keys": {p if isinstance(p, str) else p[0]: get(x, p if isinstance(p, str) else p[0])
                             for p in (a["on"] if isinstance(a["on"], list) else listed(a["on"]))},
                    "same": {f: v for f, v in x.items() if f not in other},
                    "different": {f: {"first": x.get(f), "second": y.get(f)} for f in other}} if other else x
        out[name].append(copied(made))
        out[name].origin.append([w[p] for w, p in ((at1, i), (at2, k))  # type: ignore[union-attr]
                                 if p is not None and p < len(w)])
    return out


ANSWERS = ("first", "all", "json", "text", "html", "file", "redirect", "none")


def answer(a: dict[str, Any], at: At) -> Any:
    """What the process answers whoever began it (a request from outside, a form, another process), said as soon as the step
    is done, while the steps after it go on; the rows go on as they came. ``as``: the ``first`` row or ``all`` of them, or what
    ``body`` says: ``json``, ``text``, ``html``, a ``file``, an address to go to (``redirect``), ``none``. ``status`` and
    ``headers`` are for a request over HTTP, ``title`` for a page that shows the answer."""
    came, where = at.rows(a.get("rows"))
    row, kind = came[0] if came else None, str(a.get("as") or ("json" if a.get("body") not in (None, "") else "first"))
    if kind not in ANSWERS:
        raise RowsError(f"a process answers with one of {', '.join(ANSWERS)}, not with {kind!r}")
    body: Any = at.fill(a.get("body"), 0, row, came)
    if kind == "json" and isinstance(body, str):
        try:
            body = json.loads(body, strict=False)
        except ValueError as exc:
            raise RowsError(f"the answer is not JSON ({exc}): {clip(body, 120)!r}") from None
    elif kind in ("text", "html", "redirect"):
        body = shown(body).strip() if kind == "redirect" else shown(body)
        if kind == "redirect" and not re.match(r"https?://\S+$", body):
            raise RowsError(f"{clip(body, 80)!r} is no address to send whoever asked to")
    elif kind == "file" and not is_card(body):
        raise RowsError("\"body\" is to be a file that the row carries: {{= $binary.bill }}")
    elif kind in ("first", "all", "none"):
        body = {"first": row if row is not None else {}, "all": came, "none": None}[kind]
    headers = at.fill(a.get("headers") or {}, 0, row, came)
    try:
        status = int(number(at.fill(a.get("status"), 0, row, came) or (302 if kind == "redirect" else 200)))
        if not 100 <= status <= 599:
            raise ValueError
    except (ValueError, TypeError):
        raise RowsError(f"{clip(as_text(a.get('status')), 40)!r} is no status of an answer: it is a number such as 200") from None
    said = {"as": kind, "status": status, "headers": {str(k): shown(v) for k, v in headers.items()} if isinstance(headers, dict)
            else {}, "body": body, **({"title": shown(at.fill(a["title"], 0, row, came))} if a.get("title") else {})}
    return Rows(came, [[p] for p in where] if where else None, answer=said)


def new(a: dict[str, Any], at: At) -> Any:
    """The rows that no earlier run of the process had. ``by``: what tells one from another (without it the whole row does);
    ``after``: ``number`` or ``date``: only what is larger than all that came before; ``most``: how many are remembered;
    ``name``: steps of one name share what they remember; ``forget``: it lets all of them through and remembers none."""
    came, where = at.rows(a.get("rows"))
    of, after = who(at.ctx), str(a.get("after") or "")
    if after not in ("", "number", "date"):
        raise RowsError(f"rows come after a number or a date, not after {after!r}")
    if of is None:
        return Rows(came, [[p] for p in where] if where else None,
                    note="this run is of no process: nothing is remembered, and every row is new")
    memory, name = at.ctx.engine.processes.remembered, str(a.get("name") or of.step)
    if yesno(a.get("forget") or False):
        if of.keeps:
            memory.forget(of.process, name)
        return same({}, at) if a.get("rows") is None else Rows(came, [[p] for p in where] if where else None)
    by = a.get("by")
    if after and by in (None, ""):
        raise RowsError(f"say which {after} of a row is compared with the ones before (by)")
    found = [at.fill(by, i, r, came) if by not in (None, "") else r for i, r in enumerate(came)]
    if after:
        read_as = number if after == "number" else lambda v: date(v).ms
        sizes = []
        for i, v in enumerate(found):
            try:
                if v in (None, ""):
                    raise ValueError
                sizes.append(float(read_as(v)))
            except (ValueError, TypeError):
                raise RowsError(f"row {i + 1}: {clip(as_text(v), 60)!r} is no {after}") from None
        kept = memory.past(of, name, sizes)
    else:
        kept = memory.new(of, name, [_key(v, [], []) for v in found], most=int(number(a.get("most") or MOST)))
    return Rows([came[i] for i in kept], [[where[i]] for i in kept] if where else None)


def fail(a: dict[str, Any], at: At) -> Any:
    """Stops the process with a message."""
    came, _ = at.rows()
    said = at.fill(a.get("message") or "the process was stopped here", 0, came[0] if came else None, came)
    raise RowsError(as_text(said))


def names_of(found: Iterable[Any], limit_: int = 60) -> list[str]:
    """The fields that rows have, in the order they are met, with their paths: what a person can choose from."""
    out: dict[str, None] = {}

    def walk(row: Any, before: str) -> None:
        if len(out) >= limit_:
            return
        for k, v in row.items():
            out[before + str(k)] = None
            if isinstance(v, dict):
                walk(v, f"{before}{k}.")
    for r in found:
        if isinstance(r, dict):
            walk(r, "")
    return list(out)[:limit_]
