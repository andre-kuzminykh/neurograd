"""The language of the formulas and programs that people write into the steps of a process (``neuronium.script``)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest

from neuronium import script
from neuronium.script import apart, dates, library, run
from neuronium.script.values import Native, to_json, to_str, undefined

CASES = json.loads((Path(__file__).parent / "script_cases.json").read_text(encoding="utf-8"))


def ready(**more: Any) -> run.Run:
    return run.Run(zone=CASES["zone"], now=CASES["now"], **more)


def shown(value: Any) -> str:
    """A result as the reference wrote it: JSON, a moment as its milliseconds and its zone."""
    if value is undefined:
        return "undefined"
    if isinstance(value, float) and not math.isfinite(value):
        return to_str(value)
    if isinstance(value, dates.DateTime):
        zone = "UTC" if value.zone == "utc" else value.zone
        return f"DT {value.ms} {zone}" if value.valid else "DT invalid"
    text = to_json(run.Run(), value)
    return "undefined" if text is undefined else text


def test_a_formula_comes_to_what_the_language_gives() -> None:
    """Each formula of ``script_cases.json`` with the same data, at the same moment, in the same time zone. One that
    cannot be counted there cannot be counted here."""
    now = dates.DateTime(CASES["now"], CASES["zone"])
    wrong = []
    for text, want in CASES["formulas"]:
        names = {"$json": json.loads(json.dumps(CASES["data"])), "$now": now, "$today": now.start("days")}
        try:
            got = shown(script.formula(text).run(names, ready()))
        except script.Thrown as exc:
            got = "error" if exc.stops else "undefined"
        if got != want:
            wrong.append((text, want, got))
    assert not wrong


def test_a_program_comes_to_what_the_language_gives() -> None:
    wrong = []
    for text, want in CASES["programs"]:
        got = json.dumps(script.program(text, {}, ready())[0])
        if want.startswith("ERR") or json.loads(got) != json.loads(want):
            wrong.append((text.split("\n")[0], want, got))
    assert not wrong


# == what it reaches: nothing but what it is given ======================================================================
@pytest.mark.parametrize("text", [
    "$json.__class__", "$json['__class__']", "''.__class__.__mro__", "(1).__reduce__", "[].__init__.__globals__",
    "(() => 1).constructor", "(() => 1).__closure__", "''.constructor.constructor('return 1')()", "$json.items.__self__",
    "[].map.constructor", "Object.getPrototypeOf($json).__subclasses__", "$json.name.format.__globals__",
])
def test_nothing_of_python_can_be_reached(text: str) -> None:
    """A field that is not there is not there, whatever Python has under that name."""
    try:
        made = script.value(text, {"$json": {"name": "a", "items": [1]}}, ready())
    except script.Thrown:
        return
    assert made is None


@pytest.mark.parametrize("text", ["process.env", "require('fs')", "fetch('http://a.b')", "globalThis.process", "eval('1')",
                                  "Function('return 1')()", "import('fs')", "window", "module", "Buffer.from"])
def test_names_of_the_world_outside_are_not_there(text: str) -> None:
    try:
        assert script.value(text, {}, ready()) in (None, {})
    except (script.Thrown, script.ScriptError):
        pass


def test_a_program_cannot_change_what_the_next_one_reads() -> None:
    """The built-in names are shared by every formula of every process: one program must not write into them.
    Regression: a name set at the top of a program was written into the shared world of the language."""
    for text in ("Math.max = () => 7; return 1", "Object.keys = 1; return 1", "Math = 5; return 1", "JSON.mine = 1; return 1",
                 "Array.prototype.first = () => 9; return 1", "String.prototype.x = 1; return 1"):
        try:
            script.program(text, {}, ready())
        except script.Thrown:
            pass
    assert script.value("[Math.max(1, 2), Object.keys({a: 1}).length, typeof JSON.mine, [4].first(), typeof ''.x]", {}, ready()) \
        == [2, 1, "undefined", 4, "undefined"]


# == its limits =========================================================================================================
HUNGRY = {
    "steps": ["while (true) {}", "for (;;) { [1].map(x => x) }", "let a = []; for (;;) a.push(a)",
              "let s = 'ab'; for (let i = 0; i < 40; i++) s = s.replace(/a/g, 'aa'); return s"],
    "deep": ["const f = n => f(n + 1); return f(0)"],
    "grew over": ["return 'x'.repeat(1e9)", "return Array(1e9).fill(0)",
                  "return 'a'.padStart(2e9)", "let a = []; a.length = 4294967295; return a", "let a = []; a[4e9] = 1; return a",
                  "const a = 'x'.repeat(1e6); return Array(1e5).fill(a).join('')"],
    "too much data": ["let a = ['x']; while (true) a = a.concat(a)", "let a = [1]; while (true) a = [...a, ...a]",
                      "let s = 'x'; for (;;) s += s", "return `${'x'.repeat(1e7)}${'x'.repeat(1.5e7)}`",
                      "return 'x'.repeat(1e6).split('').map(x => x.repeat(1e4))",
                      "let a = [1]; for (let i = 0; i < 40; i++) a = [a, a]; return a",
                      "let a = [1]; for (let i = 0; i < 40; i++) a = [a, a]; return a.flat(Infinity)",
                      "let a = [1]; for (let i = 0; i < 40; i++) a = [a, a]; return JSON.stringify(a)",
                      "let a = [1]; for (let i = 0; i < 40; i++) a = [a, a]; return '' + a"],
}


@pytest.mark.parametrize("why,text", [(why, text) for why, texts in HUNGRY.items() for text in texts])
def test_what_would_not_end_or_takes_too_much_is_stopped(why: str, text: str) -> None:
    """A formula is counted where the engine runs: it must not hold it up, nor take its memory. A tenth of the room a
    formula has is enough here."""
    with pytest.raises(script.Limit) as said:
        script.program("try { " + text + " } catch (e) { return 'caught' }", {}, ready(steps=100_000, seconds=30, depth=200,
                                                                                      room=25_000_000))
    assert why in str(said.value)


@pytest.mark.parametrize("text", ["/(a+)+$/.test('a'.repeat(40) + '!')", "/^(\\w+\\s?)*$/.test('several words, and a mark that ends it')",
                                  "/(a|a)*$/.exec('a'.repeat(40) + '!')", "'b'.repeat(60_000).split(/a*$/)",
                                  "/(?:x{0,3}y?){10,}z/.test('x'.repeat(20))"])
def test_a_pattern_that_may_take_for_ever_is_not_tried_where_the_engine_runs(text: str) -> None:
    """Regression: nothing can stop a search that Python has begun: a formula with such a pattern held up the engine."""
    with pytest.raises(script.Risky):
        script.value(text, {}, ready())


def test_a_pattern_that_may_take_for_ever_is_tried_in_a_process_of_its_own() -> None:
    """A formula whose pattern is a risk comes to the same as any other; when it does take for ever, it is stopped."""
    from neuronium.skills import expr
    from neuronium.skills.rows import RowsError, _matches

    env = {"item": {"t": "one two three four five six", "u": "[1, 2]"}, "rate": 3, "index": 7}
    assert expr.render("{{= /^(\\w+\\s?)+$/.test($json.t) ? $json.t.length * rate : $itemIndex }}", env) == 81
    assert expr.render("{{=? /^(\\w+\\s?)+$/.exec($json.t).no.such }}|{{= /^(\\w+\\s?)+$/.test($json.t) && $itemIndex }}", env) == "|7"
    assert _matches("one two three four five six", r"^(\w+\s?)+$", True) and not _matches('{"a": "b"}', "^A", True)
    assert _matches('{"a": "b"}', "/^..A/", False)
    with pytest.raises(expr.ExprError, match="undefined"):
        expr.render("{{= /^(\\w+\\s?)+$/.exec($json.t).no.such }}", env)
    with pytest.raises(RowsError, match="Invalid"):
        _matches("text", "(", True)


def test_a_search_that_takes_for_ever_is_stopped(monkeypatch) -> None:
    from neuronium.skills import expr, programs

    monkeypatch.setattr(programs, "SECONDS", 0.5)
    monkeypatch.setattr(apart, "LATE", 0.5)
    with pytest.raises(expr.ExprError, match="longer than 0.5 seconds"):
        expr.render("{{= /(a+)+$/.test('a'.repeat(60) + '!') }}", {})


def test_most_patterns_are_no_risk() -> None:
    text = "Order 1024: 3 pcs, a@b.example, tel +7 (900) 123-45-67; " * 40
    for source, found in (("/(\\d+) pcs/", ["3 pcs", "3"]), ("/[\\w.]+@[\\w.]+/", ["a@b.example"]), ("/(?:a|o)rder/i", ["Order"]),
                          ("/(\\d{3}-)?(\\d{2}-){1,2}\\d{2}/", ["123-45-67", "123-", "45-"])):
        assert script.value(f"{source}.exec(t)", {"t": text}, ready()) == found


def test_a_program_that_runs_apart_has_nothing_of_the_engine_and_is_stopped_in_time(monkeypatch) -> None:
    monkeypatch.setenv("SOME_KEY", "secret")
    job = {"program": "console.log('n', items.length); return items.map(i => ({json: {b: i.json.a * 2}, pairedItem: 1 - i.json.a}))",
           "came": [{"a": 0}, {"a": 1}]}
    answer = apart.run(job)
    assert answer["rows"] == [{"b": 0}, {"b": 2}] and answer["logs"] == ["n 2"] and answer["of"] == [[1], [0]]
    assert apart.run({**job, "program": "return {json: {c: $json.a + $itemIndex}}", "each": True})["rows"] == [{"c": 0}, {"c": 2}]
    assert apart.run({**job, "program": "const k = $getWorkflowStaticData('global'); k.n += 1; return {k: k.n}",
                      "kept": {"global": {"n": 4}, "node": {}}})["kept"] == {"global": {"n": 5}, "node": {}}
    for program, why in (("return {e: $env.SOME_KEY}", "secrets"), ("return this.helpers.httpRequest({url: 'x'})", "network"),
                         ("return items[5].json.x", "undefined"), ("retrun 1", ""), ("while (true) {}", ""),
                         ("throw new Error('no stock')", "no stock")):
        with pytest.raises(apart.Failed) as said:
            apart.run({**job, "program": program}, seconds=2)
        assert why in str(said.value)


# == in a text ==========================================================================================================
def test_a_text_with_formulas_is_filled_in() -> None:
    names = {"$json": {"name": "Anna", "n": 3, "rows": [1, 2]}}
    assert script.fill("Hello, {{= $json.name }}! {{= $json.n + 1 }}", names) == "Hello, Anna! 4"
    assert script.fill("{{= $json.rows }}", names) == [1, 2]  # a text that is one formula gives the value itself
    assert script.fill("{{= '}}' + \"{{\" }}|{{= {a: {b: 1}}.a.b }}", names) == "}}{{|1"  # braces inside a formula
    assert script.fill("a {{=? $json.no.such }} b", names) == "a  b"  # one marked so is empty when it cannot be counted
    with pytest.raises(script.Thrown):
        script.fill("a {{= $json.no.such }} b", names)
    with pytest.raises(script.ScriptError):
        script.fill("a {{= $json. }} b", names)


def test_a_formula_says_what_it_reads() -> None:
    names, steps = script.reads("$('Orders').first().json.n + rate * $json.x + Math.max(1, $node['Old one'].json.y) + (a => a)(1)")
    assert names == {"rate"} and steps == {"Orders", "Old one"}
    names, steps = script.reads("const a = b; let c = 1; for (const d of e) { c += d } return {f: c, [g]: a}", "program")
    assert names == {"b", "e", "g"} and not steps


def test_what_a_formula_gives_is_plain_data() -> None:
    """What goes on to the next step is what JSON can hold: a moment is a text, a set a list, nothing is null."""
    names = {"$now": dates.DateTime(CASES["now"], "UTC")}
    assert script.value("({d: $now, s: new Set([1]), m: new Map([['a', 1]]), u: undefined, f: () => 1, n: 5 / 1})", names, ready()) \
        in ({"d": "2026-12-27T15:54:56.789Z", "s": {}, "m": {}, "n": 5}, {"d": "2026-12-27T15:54:56.789Z", "s": [1], "m": {"a": 1}, "n": 5},
            {"d": "2026-12-27T12:34:56.789Z", "s": {}, "m": {}, "n": 5})
    assert json.dumps(script.value("[1.0, 2.5, '3', true, null]", {}, ready())) == '[1, 2.5, "3", true, null]'


def test_chance_is_the_languages_own() -> None:
    """A test may not depend on it, and a formula may."""
    kept, library.MATH["random"] = library.MATH["random"], Native(lambda r, a: 0.25, "random")
    try:
        assert script.value("Math.floor(Math.random() * 8)", {}, ready()) == 2
    finally:
        library.MATH["random"] = kept
    assert 0 <= script.value("Math.random()", {}, ready()) < 1
