"""Deterministic code operations: the ``code`` kind of a skill graph.

Pure functions over JSON-like values — parsing, text, lists, math, tables. They cost no model call and
always give the same result, so a skill that moves its plumbing into code ops gets cheaper and more stable.
Anything with side effects (files, commands, the network) is a tool and goes through the permission policy.
Register your own with ``engine.ops.register(name, fn, description)``.

Some work on the rows that come to their step (``rows``, ``programs``): those get their arguments as they are written,
fill them in for every row themselves, and stand in the list only where a process is put together by hand (``here``):
a planner is not offered them.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Any, Callable

from ..tools.base import ToolError
from ..tools.builtin import safe_eval_math
from ..util import as_text, extract_json
from . import papers, programs, rows
from .expr import StepError
from .rows import At


class CodeOpError(StepError):
    pass


@dataclass
class CodeOp:
    name: str
    fn: Callable[[dict[str, Any]], Any]
    description: str
    params: str = ""
    here: bool = False  # it works on the rows that came: ``fn(args, at)`` with the arguments as they are written

    def line(self) -> str:
        return f"- {self.name}({self.params}): {self.description}"


def _items(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, dict):
        return [value]
    text = as_text(value).strip()
    if not text:
        return []
    try:
        parsed = extract_json(text)
        if isinstance(parsed, list):
            return parsed
    except ValueError:
        pass
    return [line for line in text.splitlines() if line.strip()]


def _get(data: Any, path: str) -> Any:
    value = data
    if isinstance(value, str):
        value = extract_json(value)
    for part in [p for p in re.split(r"[.\[\]]", path or "") if p]:
        if isinstance(value, dict):
            if part not in value:
                raise CodeOpError(f"no key {part!r}")
            value = value[part]
        elif isinstance(value, list):
            try:
                value = value[int(part)]
            except (ValueError, IndexError) as exc:
                raise CodeOpError(f"no index {part!r}") from exc
        else:
            raise CodeOpError(f"cannot step into {type(value).__name__} with {part!r}")
    return value


def _table(rows: Any) -> str:
    rows = _items(rows)
    rows = [r if isinstance(r, dict) else {"value": r} for r in rows]
    if not rows:
        return "(no rows)"
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(str(k))
    cell = lambda v: as_text(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _regex(a: dict[str, Any]) -> Any:
    pattern = re.compile(str(a["pattern"]), re.M | (re.I if a.get("ignore_case") else 0))
    text = as_text(a.get("text"))
    group = int(a.get("group", 0) or 0)
    if a.get("all", True):
        return [m.group(group) for m in pattern.finditer(text)]
    m = pattern.search(text)
    return m.group(group) if m else ""


def _filter(a: dict[str, Any]) -> list[Any]:
    items = _items(a.get("items"))
    needle = str(a.get("contains") or "").lower()
    pattern = re.compile(str(a["regex"])) if a.get("regex") else None
    out = []
    for it in items:
        text = as_text(it)
        if needle and needle not in text.lower():
            continue
        if pattern and not pattern.search(text):
            continue
        out.append(it)
    return out


def _sort(a: dict[str, Any]) -> list[Any]:
    items = _items(a.get("items"))
    key = a.get("key")

    def k(it: Any) -> Any:
        v = it.get(key) if key and isinstance(it, dict) else it
        return (0, float(v)) if isinstance(v, (int, float)) else (1, as_text(v))
    return sorted(items, key=k, reverse=bool(a.get("reverse")))


def _flatten(a: dict[str, Any]) -> list[Any]:
    out = []
    for it in _items(a.get("items")):
        if isinstance(it, list):
            out.extend(it)
        else:
            out.append(it)
    return out


BUILTIN: list[CodeOp] = [
    CodeOp("template", lambda a: as_text(a.get("text")), "return the text with {{refs}} filled in", "text"),
    CodeOp("json.parse", lambda a: extract_json(as_text(a.get("text"))), "parse JSON from text", "text"),
    CodeOp("json.get", lambda a: _get(a.get("data"), str(a.get("path", ""))),
           "take a value by path like 'items.0.title'", "data, path"),
    CodeOp("json.dump", lambda a: as_text(a.get("data")), "serialize a value as JSON text", "data"),
    CodeOp("text.split", lambda a: [p.strip() for p in as_text(a.get("text")).split(str(a.get("sep") or "\n"))
                                    if p.strip()], "split text into a list (sep default newline)", "text, sep?"),
    CodeOp("text.join", lambda a: str(a.get("sep", "\n")).join(as_text(x) for x in _items(a.get("items"))),
           "join a list into text", "items, sep?"),
    CodeOp("text.regex", _regex, "regular-expression matches (all=true) or the first match", "text, pattern, group?, all?"),
    CodeOp("text.replace", lambda a: as_text(a.get("text")).replace(str(a.get("old", "")), str(a.get("new", ""))),
           "replace a substring", "text, old, new"),
    CodeOp("text.truncate", lambda a: as_text(a.get("text"))[: int(a.get("chars") or 2000)],
           "keep the first N characters", "text, chars"),
    CodeOp("list.filter", _filter, "keep items containing a substring or matching a regex", "items, contains?, regex?"),
    CodeOp("list.unique", lambda a: list(dict.fromkeys(as_text(x) for x in _items(a.get("items")))),
           "drop duplicate items", "items"),
    CodeOp("list.sort", _sort, "sort items (by a key of dict items)", "items, key?, reverse?"),
    CodeOp("list.take", lambda a: _items(a.get("items"))[: int(a.get("n") or 10)], "first N items", "items, n"),
    CodeOp("list.flatten", _flatten, "flatten a list of lists", "items"),
    CodeOp("list.count", lambda a: len(_items(a.get("items"))), "number of items", "items"),
    CodeOp("math.eval", lambda a: safe_eval_math(str(a.get("expression", ""))),
           "evaluate arithmetic exactly", "expression"),
    CodeOp("data.csv", lambda a: list(csv.DictReader(io.StringIO(as_text(a.get("text"))),
                                                     delimiter=str(a.get("delimiter") or ",")[:1])),
           "parse CSV text into rows (dicts)", "text, delimiter?"),
    CodeOp("data.table", lambda a: _table(a.get("rows")), "render rows as a markdown table", "rows"),
]


# what works on the rows that came to a step: a process put together by hand is made of these, the tools and the models
HERE: list[CodeOp] = [CodeOp(name, fn, description, params, True) for name, fn, description, params in (
    ("start", rows.start, "what the process was started with", "by, sample?"),
    ("script", programs.step, "a program in the everyday part of JavaScript over the rows", "program, each?"),
    ("rows.same", rows.same, "the rows as they came", ""),
    ("rows.set", rows.fields, "write fields into every row", "fields, keep?, drop?, types?, json?"),
    ("rows.keep", rows.keep, "keep the rows for which a condition is true", "where"),
    ("rows.split", rows.split, "sort rows into exits by conditions", "exits, else?, every?, by?"),
    ("rows.leave", rows.leave, "the rows of several steps, each by an exit of its own", "exits"),
    ("rows.sort", rows.sort, "put rows in order", "by, shuffle?"),
    ("rows.limit", rows.limit, "the first rows, or the last", "most, from?"),
    ("rows.unique", rows.unique, "take out rows that repeat", "by?, without?"),
    ("rows.new", rows.new, "the rows that no earlier run of the process had", "by?, after?, most?, name?, forget?"),
    ("rows.spread", rows.spread, "make a row of every part of a list", "field, as?, keep?"),
    ("rows.gather", rows.gather, "make one row of all", "into?, fields?, without?, flat?, missing?"),
    ("rows.group", rows.group, "count over groups of rows", "by?, count"),
    ("rows.merge", rows.merge, "put several lists together", "inputs, how, on?, keep?, give?, clash?"),
    ("rows.compare", rows.compare, "compare two lists", "inputs, on, without?"),
    ("rows.rename", rows.rename, "give fields other names", "names"),
    ("file.read", papers.read_file, "what is in the file a row carries: a table, JSON or a text", "file?, as?, into?, keep?"),
    ("file.make", papers.make_file, "make a file: a table of the rows, or one of a text for each", "as, text?, name?, into?"),
    ("html.pick", papers.pick, "take parts of a page by selectors", "from, take, keep?"),
    ("convert", papers.convert, "turn a page into Markdown, XML into records, and back", "how, from?, into?, keep?"),
    ("wait", programs.wait, "wait before going on", "seconds"),
    ("answer", rows.answer, "what the process answers whoever began it", "as, body?, status?, headers?, title?"),
    ("fail", rows.fail, "stop with a message", "message"),
)]


class CodeOps:
    def __init__(self) -> None:
        self._ops: dict[str, CodeOp] = {op.name: op for op in (*BUILTIN, *HERE)}

    def register(self, name: str, fn: Callable[[dict[str, Any]], Any], description: str, params: str = "") -> None:
        self._ops[name] = CodeOp(name, fn, description, params)

    def get(self, name: str) -> CodeOp | None:
        return self._ops.get(name)

    def names(self) -> list[str]:
        return sorted(self._ops)

    def lines(self) -> str:
        return "\n".join(op.line() for op in sorted(self._ops.values(), key=lambda o: o.name) if not op.here)

    def here(self, name: str) -> bool:
        """Whether an operation works on the rows that came to its step."""
        return name in self._ops and self._ops[name].here

    def run(self, name: str, args: dict[str, Any], env: dict[str, Any] | None = None, ctx: Any = None) -> Any:
        """``env``: the names of the step and ``ctx`` its run, for the operations that work on the rows that came."""
        op = self._ops.get(name)
        if op is None:
            raise CodeOpError(f"unknown code op {name!r}; known: {', '.join(self.names())}")
        try:
            return op.fn(dict(args or {}), At(env or {}, ctx)) if op.here else op.fn(dict(args or {}))
        except StepError:
            raise
        except ToolError as exc:  # a file that is gone, or cannot be read
            raise CodeOpError(str(exc)) from None
        except (KeyError, TypeError, ValueError, ZeroDivisionError, re.error, csv.Error) as exc:
            raise CodeOpError(f"{name}: {type(exc).__name__}: {exc}") from exc
