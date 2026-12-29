"""A small language for the formulas and programs that people write into the steps of a process: the everyday part of
JavaScript, with dates, patterns and the helper functions that people who build processes are used to.

It is interpreted here, in plain Python, and reaches nothing but what it is given: no files, no network, no Python. A
program has a limit on steps, on time and on the size of what it makes. What is left out: classes, generators, modules.

* ``value("$json.price * 1.2", {"$json": {"price": 5}})``: what a formula comes to, as plain data;
* ``fill("Hello, {{= $json.name }}", names)``: a text with formulas in it; a text that is one formula gives its value;
* ``program("return items.length", {"items": []})``: what a program returns, and what it said to the console.
"""
from __future__ import annotations

from typing import Any

from . import parse, world
from .patterns import Risky
from .run import Program, Run, result
from .values import Limit, Native, ScriptError, Thrown, nullish, to_str, truthy

__all__ = ["OPEN", "Limit", "Native", "Program", "Risky", "Run", "ScriptError", "Thrown", "asked", "fill", "formula", "program",
           "reads", "split", "truthy", "value"]
OPEN = "{{="  # where a formula in a text begins; it ends with }}
split = parse.split
_READ: dict[tuple[str, str], Any] = {}  # what was read before: a process runs the same formulas many times


def _kept(kind: str, text: str) -> Any:
    made = _READ.get((kind, text))
    if made is None:
        if len(_READ) > 2_000:
            _READ.clear()
        made = _READ[kind, text] = Program(parse.program(text) if kind == "program" else parse.formula(text))
    return made


def formula(text: str) -> Program:
    """A formula, read and ready to run; ``ScriptError`` if it cannot be read."""
    return _kept("formula", text)


def reads(text: str, kind: str = "formula") -> tuple[frozenset[str], frozenset[str]]:
    """What a formula or a program (``kind``) names of what it is given: the names it reads (its own variables, the
    language's functions and the names with ``$`` left out), and the steps of a process (``$('Orders')``)."""
    return world.named(parse.program(text) if kind == "program" else parse.formula(text))


def asked(text: str, kind: str = "formula") -> list[dict[str, Any]]:
    """What a formula or a program asks a model to fill in (``$fromAI('city', 'where the client lives')``)."""
    return world.asked(parse.program(text) if kind == "program" else parse.formula(text))


def value(text: str, names: dict[str, Any], run: Run | None = None, *, lenient: bool = False) -> Any:
    """What a formula comes to. ``lenient``: a field that is not there makes it empty (``None``) and not an error."""
    run = run or Run()
    try:
        return result(formula(text).run(names, run), run)
    except Thrown as exc:
        if lenient and not exc.stops:
            return None
        raise


def fill(text: str, names: dict[str, Any], run: Run | None = None) -> Any:
    """A text with ``{{= formula }}`` and ``{{=? formula }}`` in it, filled in: the second kind is empty where it cannot
    be counted. A text that is exactly one formula gives the value itself, whatever its type."""
    parts = parse.split(text)
    if len(parts) == 1 and not isinstance(parts[0], str):
        return value(parts[0][1], names, run, lenient=parts[0][0])
    out = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
            continue
        got = value(part[1], names, run, lenient=part[0])
        out.append("" if nullish(got) else to_str(got))
    return "".join(out)


def program(text: str, names: dict[str, Any], run: Run | None = None) -> tuple[Any, list[str]]:
    """What a program returns, and what it said to the console."""
    run = run or Run()
    return result(_kept("program", text).run(names, run), run), run.logs
