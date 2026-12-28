"""What passes between the steps of a process, read as rows, and the operations that work on them (NG-1702)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest
from conftest import FakeCtx

from neuronium.events import BudgetExceeded
from neuronium.skills.expr import render
from neuronium.skills.flow import Plain
from neuronium.skills.form import FormError, answered, schema_of
from neuronium.skills.ir import Op, SkillGraph
from neuronium.skills.ops import CodeOps
from neuronium.skills.rows import At, RowsError, judged, names_of, typed
from neuronium.skills.runtime import Runtime, join_part

OPS = CodeOps()
START = {"id": "start", "kind": "code", "code": "start"}
ORDERS = [{"id": 1, "city": "Paris", "price": 10, "count": 3, "lines": [{"sku": "a"}, {"sku": "b"}]},
          {"id": 2, "city": "Rome", "price": 50, "count": 4, "lines": []},
          {"id": 3, "city": "Paris", "price": 7.5, "count": 2, "lines": [{"sku": "c"}]}]


def code(id_: str, name: str, after: str | list[str] = "start", /, **args: Any) -> dict[str, Any]:
    return {"id": id_, "kind": "code", "code": name, "args": args, "after": after}


def execute(op: Op, env: dict[str, Any], ctx: Any) -> Any:
    """What the agent does with a step, with no model and no tool: a prompt is what it says."""
    if op.kind == "code":
        return OPS.run(op.code, op.args, env, ctx) if OPS.here(op.code) else OPS.run(op.code, render(op.args, env))
    return render(op.prompt or op.args, env)


def go(*steps: dict[str, Any], rows: Any = None, output: str = "", run: Any = execute, ctx: Any = None, **inputs: Any) -> Any:
    g = SkillGraph.from_plan({"steps": list(steps), "output": output or steps[-1]["id"]})
    assert not g.validate(code=OPS.names())
    return Runtime(run).run(g, ctx or FakeCtx(), inputs={**inputs, **({} if rows is None else {"rows": rows})})


def one(name: str, rows: list[Any], **args: Any) -> Any:
    """One operation over rows, as a step after the start."""
    out = go(START, code("x", name, **args), rows=rows)
    if out.status != "ok":
        raise RowsError(out.states["x"].error)
    return out.output


# == a process of such steps ============================================================================================
def test_rows_go_from_step_to_step_through_branches_and_come_together() -> None:
    out = go(START, code("total", "rows.set", fields={"total": "{{= $json.price * $json.count }}"}),
             code("big", "rows.split", "total", exits=[{"name": "yes", "where": "= $json.total > 20"}], **{"else": "no"}),
             code("vip", "rows.set", "big.yes", fields={"kind": "big"}, keep="id,total"),
             code("small", "rows.set", "big.no", fields={"kind": "small", "was": "{{= $('total').item.json.total }}"}, keep=["id"]),
             code("all", "rows.merge", ["vip", "small"], inputs=["{{vip}}", "{{small}}"]),
             code("sum", "rows.group", "all", by=["kind"], count=[{"how": "sum", "field": "total"}, {"how": "count", "as": "n"}]),
             rows=ORDERS)
    assert out.states["all"].output == [{"id": 1, "total": 30, "kind": "big"}, {"id": 2, "total": 200, "kind": "big"},
                                        {"id": 3, "kind": "small", "was": 15}]
    assert out.output == [{"kind": "big", "sum_total": 230, "n": 2}, {"kind": "small", "sum_total": 0, "n": 1}]


def test_a_step_may_take_all_the_rows_that_came_in_one_of_its_fields() -> None:
    """A service that writes ten rows in one request is given the ten of them, and each knows the order it came from."""
    save = {"id": "save", "kind": "tool", "tool": "x", "args": {"rows": "{{$input}}", "first": "{{$input.0.city}}"}, "gives": "rows", "after": "big.yes", "when": "{{$input}}"}
    steps = [START, code("big", "rows.split", exits=[{"name": "yes", "where": "= $json.price > 9"}], **{"else": "no"}), save,
             code("told", "rows.set", "save", fields={"was": "{{= $('start').item.json.id }}"}, keep=[])]
    out = go(*steps, rows=ORDERS)
    assert out.states["save"].output == [{"rows": ORDERS[:2], "first": "Paris"}]
    out = go(*steps, rows=ORDERS, run=lambda op, env, ctx: execute(op, env, ctx) if op.kind == "code" else render(op.args, env)["rows"])
    assert out.output == [{"was": 1}, {"was": 2}]
    assert go(*steps[:3], rows=ORDERS[2:]).states["save"].status == "skipped"
    say = {"id": "say", "kind": "llm", "prompt": "Orders: {{$input}}", "after": "start"}
    assert go(START, say, rows=[{"id": 1}]).output == 'Orders: [{"id": 1}]'
    assert SkillGraph.from_plan({"steps": [START, {**save, "after": "start", "foreach": "{{ $input }}"}]}).op("save").foreach == "$input"
    assert Op.from_dict({"id": "s", "kind": "tool", "args": {"rows": "{{$input}}"}}).takes_rows() and not Op.from_dict(
        {"id": "s", "kind": "tool", "args": {"rows": "$input"}}).takes_rows()


def test_a_branch_nothing_goes_by_is_not_run_and_the_steps_after_it_go_on() -> None:
    out = go(START, code("i", "rows.split", exits=[{"name": "none", "where": "= $json.id > 9"}], **{"else": "rest"}),
             {"id": "never", "kind": "llm", "prompt": "no", "after": "i.none"},
             {"id": "say", "kind": "llm", "prompt": "{{= $input.all().length }} rows, the first is {{= $json.id }}", "after": "i.rest"},
             {"id": "end", "kind": "llm", "prompt": "{{say}}!", "after": ["never", "say"]}, rows=ORDERS)
    assert out.states["never"].status == "skipped" and "i.none" in out.states["never"].note
    assert out.output == "3 rows, the first is 1!"


@pytest.mark.parametrize("step,want", [
    (code("s", "rows.spread", field="lines"), ["Paris", "Paris", "Paris"]),
    (code("s", "rows.sort", by="-price"), ["Rome", "Paris", "Paris"]),
    (code("s", "rows.keep", where="= $json.id != 1"), ["Rome", "Paris"]),
    (code("s", "rows.limit", most=1, **{"from": "end"}), ["Paris"]),
    (code("s", "rows.unique", by="city"), ["Paris", "Rome"]),
    (code("s", "rows.group", by="city", count=[]), ["Paris", "Rome"]),
    (code("s", "script", program="return $input.all().filter(i => i.json.id > 1).map(i => ({json: {n: 1}, pairedItem: i.pairedItem}))"),
     ["Rome", "Paris"]),
    (code("s", "script", program="return $input.all().sort((a, b) => b.json.id - a.json.id)"), ["Paris", "Rome", "Paris"]),
    (code("s", "script", program="return {json: {n: $itemIndex}}", each=True), ["Paris", "Rome", "Paris"]),
    (code("s", "script", program="return $itemIndex == 1 ? [] : [{a: 1}, {a: 2}]", each=True), ["Paris"] * 4),
])
def test_a_row_knows_the_row_of_an_earlier_step_it_came_from(step: dict[str, Any], want: list[str]) -> None:
    """``$('start').item``: after rows were spread, sorted, dropped or made anew, it is still the right one."""
    out = go(START, step, code("c", "rows.set", "s", fields={"city": "{{= $('start').item.json.city }}"}, keep="none"), rows=ORDERS)
    assert [r["city"] for r in out.output] == want, out.states["c"].error


def test_a_step_named_only_in_a_formula_is_waited_for_and_passes_no_rows() -> None:
    """The step ``c`` takes the rows of ``a``; what it reads of ``b`` by name does not add rows to them."""
    g = SkillGraph.from_plan({"steps": [START, code("a", "rows.limit", most=1), code("b", "rows.same"),
                                        code("c", "rows.set", "a", fields={"n": "{{= $('b').all().length + rate }}"}),
                                        code("d", "rows.split", "a", exits=[{"name": "x", "where": "= $('b').first().json.id == 1"}])]})
    assert [(e.src, e.dst, e.kind) for e in g.edges if e.src == "b"] == [("b", "c", "read"), ("b", "d", "read")]
    assert g.free_refs() == ["rate"]
    out = Runtime(execute).run(g, FakeCtx(), inputs={"rows": ORDERS, "rate": 10})
    assert [r["n"] for r in out.states["c"].output] == [13] and len(out.states["d"].output["x"]) == 1


def test_a_text_that_begins_with_equals_signs_is_no_formula() -> None:
    """Regression: a step that writes "=== Title ===" was taken for one that works on rows."""
    assert not Op.from_dict({"id": "w", "kind": "tool", "tool": "fs_write", "args": {"content": "=== Title ==="}}).takes_rows()
    assert Op.from_dict({"id": "w", "kind": "llm", "prompt": "a", "when": "= $json.x > 1"}).takes_rows()


def test_a_process_with_several_starts_is_begun_by_one_of_them() -> None:
    steps = [{**START, "id": "form", "name": "By form"}, {**START, "id": "clock", "name": "Every day"},
             {"id": "f", "kind": "llm", "prompt": "from the form", "after": "form"},
             {"id": "c", "kind": "llm", "prompt": "by the clock", "after": "clock"},
             {"id": "end", "kind": "llm", "prompt": "{{= $input.all().map(i => i.json.data).join() }}", "after": ["f", "c"]}]
    assert go(*steps, x=1).output == "from the form"
    assert go(*steps, **{"$start": "Every day"}).output == go(*steps, **{"$start": "clock"}).output == "by the clock"


# == a step for each row ================================================================================================
def test_a_step_runs_once_for_each_row_that_came() -> None:
    say = {"id": "say", "kind": "llm", "prompt": "{{= $json.city }} {{= $itemIndex }}", "foreach": "$input", "after": "start"}
    assert go(START, say, rows=ORDERS).output == ["Paris 0", "Rome 1", "Paris 2"]
    assert go(START, {**say, "gives": "text"}, rows=ORDERS).output[1] == {"text": "Rome 1"}
    assert go(START, {**say, "when": "$input"}, rows=[]).states["say"].status == "skipped"
    some = {**say, "prompt": '{{= $input.all().map(i => ({n: i.json.id})) }}', "batch": 2, "gives": "rows"}
    out = go(START, some, code("b", "rows.set", "say", fields={"city": "{{= $('start').item?.json.city ?? '' }}"}), rows=ORDERS)
    assert [r["n"] for r in out.states["say"].output] == [1, 2, 3] and [r["city"] for r in out.output] == ["Paris", "Rome", "Paris"]


def test_at_once_says_how_many_run_side_by_side() -> None:
    running, most, lock = [0], [0], threading.Lock()

    def slow(op: Op, env: dict[str, Any], ctx: Any) -> Any:
        if op.kind == "code":
            return execute(op, env, ctx)
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.01)
        with lock:
            running[0] -= 1
        return env["index"]
    step = {"id": "t", "kind": "llm", "prompt": "x", "foreach": "$input", "at_once": 1, "after": "start"}
    assert go(START, step, rows=list(range(5)), run=slow).output == [0, 1, 2, 3, 4] and most == [1]


def picky(op: Op, env: dict[str, Any], ctx: Any) -> Any:
    """A tool that does not work on Rome."""
    if op.kind != "tool":
        return execute(op, env, ctx)
    if env["item"]["city"] == "Rome":
        raise ValueError("closed today")
    return {"sent": env["item"]["id"]}


SEND = {"id": "send", "kind": "tool", "tool": "send", "args": {}, "foreach": "$input", "gives": "rows", "after": "start"}


def test_a_row_that_failed_is_never_taken_for_a_result() -> None:
    """Regression: an item that failed went on as the text "ERROR: …", and the next step worked on it as on any other. A
    step that takes rows stops at it; with ``on_error`` its row goes on and says why; with an edge for them, it goes there."""
    out = go(START, SEND, rows=ORDERS, run=picky)
    assert out.status == "failed" and out.states["send"].error == "item 1: closed today"
    out = go(START, {**SEND, "on_error": "pass"}, rows=ORDERS, run=picky)
    assert out.output == [{"sent": 1}, {**ORDERS[1], "error": "closed today"}, {"sent": 3}]
    assert out.states["send"].note == "1 of 3 items failed: closed today"
    out = go(START, SEND, {"id": "bad", "kind": "llm", "prompt": "{{= $input.all().map(i => i.json.id + ' ' + i.json.error) }}", "on_error": "send"},
             {"id": "good", "kind": "llm", "prompt": "{{= $input.all().map(i => i.json.sent + $('start').itemMatching($itemIndex).json.city) }}",
              "after": "send"}, rows=ORDERS, run=picky)
    assert out.states["bad"].output == ["2 closed today"] and out.output == ["1Paris", "3Paris"]


MIXED = [{"id": 1, "city": "Paris", "a": '{"n": 1}', "l": [1]}, {"id": 2, "a": "{broken"}, {"id": 3, "city": "Rome", "a": '{"n": 3}', "l": [3, 4]}]


@pytest.mark.parametrize("name, args, good", [
    ("rows.set", {"fields": {"c": "{{= $json.city.length }}"}, "keep": ["id"]}, [{"id": 1, "c": 5}, {"id": 3, "c": 4}]),
    ("rows.keep", {"where": "= $json.city.length > 4"}, [MIXED[0]]),
    ("rows.split", {"exits": [{"name": "long", "where": "= $json.city.length > 4"}], "else": "short"}, {"long": [MIXED[0]], "short": [MIXED[2]]}),
    ("rows.spread", {"field": "{{= 'city' in $json ? 'l' : $json.none.x }}", "keep": ["id"]}, [{"id": 1, "l": 1}, {"id": 3, "l": 3}, {"id": 3, "l": 4}]),
    ("convert", {"how": "json to records", "from": "a", "keep": ["id"]}, [{"id": 1, "n": 1}, {"id": 3, "n": 3}]),
    ("html.pick", {"text": "<p>{{= $json.city.length }}</p>", "take": [{"name": "p", "select": "p"}], "keep": ["id"]}, [{"id": 1, "p": "5"}, {"id": 3, "p": "4"}]),
    ("script", {"program": "if (!$json.city) throw new Error('no city'); return {id: $json.id};", "each": True}, [{"id": 1}, {"id": 3}]),
])
def test_a_row_an_operation_cannot_work_on_is_no_failure_of_the_others(name: str, args: dict[str, Any], good: Any) -> None:
    """Regression: only a step that is made for every row could let one of them go: an operation that takes them all at once
    failed as a whole for one bad row, though it was told to let such rows pass, or had a line for them."""
    step = code("x", name, **args)
    assert go(START, step, rows=MIXED).status == "failed"  # nothing was said of such rows: it stops, and says at which
    out = go(START, step, {"id": "bad", "kind": "code", "code": "rows.set", "args": {"fields": {"why": "{{= $json.error.length > 5 }}"}, "keep": ["id"]}, "on_error": "x"},
             rows=MIXED, output="bad")
    assert out.status == "ok" and out.output == [{"id": 2, "why": True}], out.error
    assert out.states["x"].output == good and out.states["x"].note.startswith("1 of 3 rows failed: ")
    if name == "rows.split":
        return  # its rows leave by its exits: one that failed has a line of its own, or is only counted
    out = go(START, {**step, "on_error": "pass"}, code("after", "rows.set", "x", fields={"was": "{{= $('start').item.json.id }}"}), rows=MIXED)
    whole = [{**r, "was": r.get("id")} for r in good]
    at = next((i for i, r in enumerate(good) if r["id"] > 2), len(good))
    assert out.output == whole[:at] + [{**MIXED[1], "error": out.output[at]["error"], "was": 2}] + whole[at:]


def test_a_step_that_failed_as_a_whole_goes_on_as_one_row_that_says_why() -> None:
    """Regression: a program over all the rows, or a group made once, could not go on however it was told to."""
    program = code("x", "script", program="throw new Error('no ' + $input.all().length)") | {"on_error": "pass"}
    out = go(START, program, code("after", "rows.set", "x", fields={"first": "{{= $('start').first().json.id }}"}), rows=ORDERS)
    assert out.status == "ok" and out.output == [{"error": out.output[0]["error"], "first": 1}] and "no 3" in out.output[0]["error"]
    assert out.states["x"].note.startswith("it failed: ") and out.states["x"].status == "done"
    out = go(START, {"id": "g", "kind": "skill", "graph": {"steps": [START, code("bad", "fail", message="closed")]}, "after": "start", "on_error": "pass"}, rows=ORDERS,
             run=lambda op, env, ctx: (_ for _ in ()).throw(RowsError("closed")) if op.id == "g" else execute(op, env, ctx))
    assert out.output == [{"error": "closed"}]


def test_the_list_of_a_plan_goes_on_without_the_items_that_failed_and_says_so() -> None:
    step = {"id": "t", "kind": "tool", "tool": "t", "args": {}, "foreach": "{{list}}"}
    out = go(step, {"id": "e", "kind": "llm", "prompt": "{{t}}"}, list=[ORDERS[0], ORDERS[1]], run=picky)
    assert out.states["t"].output == [{"sent": 1}, {"error": "closed today"}]
    assert go(step, list=[ORDERS[1]] * 2, run=picky).states["t"].error.startswith("every item failed: item 0")


def choosy(op: Op, env: dict[str, Any], ctx: Any) -> Any:
    """A model that will not write "bad"."""
    made = execute(op, env, ctx)
    if op.kind == "llm" and made == "bad":
        raise ValueError("no such thing")
    return made


def test_one_step_takes_what_several_others_could_not_work_on() -> None:
    """Regression: it ran as soon as the first of them had failed, and the rows of the others were lost without a word."""
    def each(id_: str, after: str) -> dict[str, Any]:
        return {"id": id_, "kind": "llm", "prompt": "{{= $json.id }}", "foreach": "$input", "gives": "v", "after": after}
    out = go(START, each("a", "start"), code("wait", "rows.same"), code("wait2", "rows.same", "wait"), each("b", "wait2"),
             {"id": "bad", "kind": "code", "code": "rows.set", "args": {"fields": {"why": "{{= $json.error }}"}, "keep": ["id"]},
              "on_error": ["a", "b"]}, code("end", "rows.same", ["a", "b"]),
             rows=[{"id": 1}, {"id": "bad"}], run=choosy, output="bad")
    assert out.status == "ok", out.error
    assert out.output == [{"id": "bad", "why": "no such thing"}] * 2
    assert out.states["end"].output == [{"v": 1}] * 2


def test_a_step_that_handles_failures_may_let_its_own_pass() -> None:
    out = go(START, {"id": "a", "kind": "llm", "prompt": "bad", "foreach": "$input", "after": "start"},
             {"id": "h", "kind": "llm", "prompt": "bad", "foreach": "$input", "gives": "v", "on_error": ["a", "pass"]},
             code("end", "rows.same", "h"), rows=[{"id": 1}], run=choosy)
    assert out.status == "ok" and out.output == [{"id": 1, "error": "no such thing"}]


def test_a_step_off_the_way_that_failed_fails_the_run() -> None:
    """Regression: the letters were not sent, and the process said that all was well, for the step it ends with was done."""
    side = {"id": "send", "kind": "llm", "prompt": "bad", "foreach": "$input", "after": "start"}
    out = go(START, code("end", "rows.same"), side, rows=[{"id": 1}], run=choosy, output="end")
    assert out.status == "failed" and "send: item 0: no such thing" in out.error and out.states["end"].status == "done"
    out = go(START, code("end", "rows.same"), side, code("told", "rows.same", []) | {"on_error": "send"}, rows=[{"id": 1}],
             run=choosy, output="end")
    assert out.status == "ok" and out.states["told"].output == [{"id": 1, "error": "no such thing"}]  # it is dealt with


def test_a_process_with_nothing_to_do_did_well() -> None:
    """No row got as far as its end: that is no failure, as a condition nothing answers to is. A branch that was taken gives
    the result in place of the one that was not."""
    steps = [START, code("big", "rows.split", exits=[{"name": "yes", "where": "= $json.id > 9"}]),
             code("name", "rows.set", "big.yes", fields={"x": 1}), code("end", "rows.same", "name")]
    out = go(*steps, rows=ORDERS)
    assert (out.status, out.output) == ("ok", []) and out.states["end"].status == "skipped"
    out = go(*steps, code("small", "rows.limit", most=1), rows=ORDERS, output="end")
    assert out.status == "ok" and out.output == ORDERS[:1]


def test_what_a_step_made_may_go_into_a_field_inside_another() -> None:
    out = go(START, {"id": "a", "kind": "llm", "prompt": "Dear {{= $json.city }}", "foreach": "$input", "after": "start",
                     "gives": "message.parts.0.text"}, code("b", "rows.set", "a", fields={"t": "{{= $json.message.parts[0].text }}"}, keep="none"),
             rows=ORDERS[:2])
    assert out.states["a"].output[0] == {"message": {"parts": [{"text": "Dear Paris"}]}}
    assert out.output == [{"t": "Dear Paris"}, {"t": "Dear Rome"}]


def test_one_row_begins_so_many_seconds_after_the_one_before() -> None:
    """A service that takes so many calls a minute: they may overlap, and none begins too soon after another."""
    begun: list[float] = []

    def run(op: Op, env: dict[str, Any], ctx: Any) -> Any:
        if op.id == "a":
            begun.append(time.monotonic())
            time.sleep(0.12)
        return execute(op, env, ctx)
    out = go(START, {"id": "a", "kind": "llm", "prompt": "x", "foreach": "$input", "after": "start", "pace": 0.05, "at_once": 3},
             rows=ORDERS, run=run)
    assert out.status == "ok"
    gaps = [b - a for a, b in zip(begun, begun[1:])]
    assert all(g >= 0.045 for g in gaps) and begun[-1] - begun[0] < 0.24, gaps  # one after another it would take 0.24


def test_what_a_person_wrote_on_the_board_is_kept_with_the_steps() -> None:
    notes = [{"text": "Ask Ann before the first run", "at": [10, 20], "size": [200, 100]}]
    g = SkillGraph.from_plan({"steps": [START, code("a", "rows.same")], "notes": [*notes, {"at": [1, 1]}, "words"]})
    assert g.notes == notes and SkillGraph.from_dict(g.to_dict()).notes == notes and not g.doubts


def test_a_list_longer_than_a_step_takes_is_never_cut_in_silence() -> None:
    """Regression: a step went over the first 20 items of a list, and nothing said that there were more."""
    many = [{"city": "Paris", "id": i} for i in range(30)]
    model = {"id": "m", "kind": "llm", "prompt": "{{= $json.id }}", "foreach": "$input", "after": "start"}
    out = go(START, model, rows=many)
    assert out.status == "failed" and "30 items" in out.states["m"].error and "harness.max_foreach" in out.states["m"].error
    assert len(go(START, SEND, rows=many, run=picky).output) == 30  # one that calls no model may take more
    assert "harness.max_rows" in go(START, SEND, rows=many, run=picky, ctx=FakeCtx(max_rows=25)).states["send"].error
    out = go({"id": "m", "kind": "llm", "prompt": "{{item.id}}", "foreach": "{{list}}"}, list=many)
    assert len(out.output) == 21 and "the last 10 were not taken" in out.states["m"].note and "30 items" in out.output[-1]["error"]


def test_a_step_is_tried_again_after_a_pause_that_grows() -> None:
    tried: list[float] = []

    def shaky(op: Op, env: dict[str, Any], ctx: Any) -> Any:
        tried.append(time.monotonic())
        if len(tried) < 3:
            raise ValueError("busy")
        return "done"
    assert go({"id": "t", "kind": "tool", "tool": "t", "args": {}, "retries": 2, "pause": 0.02}, run=shaky).output == "done"
    assert tried[1] - tried[0] >= 0.02 and tried[2] - tried[1] >= 0.04


# == the operations =====================================================================================================
N = [{"id": 1, "n": 5}, {"id": 2, "n": 9}, {"id": 3, "n": 1}]


@pytest.mark.parametrize("name,rows,args,want", [
    ("rows.same", N, {}, N),
    ("rows.set", N[:1], {"fields": {"a.b": 1, "n": "7"}, "types": {"n": "number"}, "drop": "id"}, [{"n": 7, "a": {"b": 1}}]),
    ("rows.set", N[:1], {"fields": {"a.b": 1}, "paths": False}, [{"id": 1, "n": 5, "a.b": 1}]),
    ("rows.set", N[:1], {"json": '{"id": {{= $json.id + 1 }}, "t": "x"}', "keep": "none"}, [{"id": 2, "t": "x"}]),
    ("rows.set", [{"a": {"b": 1, "c": 2}}], {"keep": "a.b"}, [{"b": 1}]),
    ("rows.set", ["a text"], {"fields": {"size": "{{= $json.data.length }}"}}, [{"data": "a text", "size": 6}]),
    ("rows.set", [{"n": 1}], {"fields": [{"name": "n", "value": "many", "type": "number"}], "loose": True}, [{"n": "many"}]),
    ("rows.keep", N, {"where": {"left": "{{= $json.n }}", "is": ">=", "right": 5, "as": "number"}}, N[:2]),
    ("rows.keep", N, {"where": {"any": ["= $json.n == 1", {"left": "{{= $json.id }}", "is": "=", "right": 1}]}}, [N[0], N[2]]),
    ("rows.keep", N, {"where": ["= $json.n % 2 == 1", "= $itemIndex > 0"]}, N[1:]),
    ("rows.split", N, {"exits": ["a", "b"], "by": "{{= $json.n > 5 ? 'b' : 'a' }}"}, {"a": [N[0], N[2]], "b": [N[1]]}),
    ("rows.split", N, {"exits": ["a", "b"], "by": "{{= $itemIndex }}", "else": "c"}, {"a": [N[0]], "b": [N[1]], "c": [N[2]]}),
    ("rows.split", N, {"exits": [{"name": "odd", "where": "= $json.n % 2"}, {"name": "big", "where": "= $json.n > 5"}], "every": True},
     {"odd": N, "big": [N[1]]}),
    ("rows.sort", [*N, {"id": 4}], {"by": "-n"}, [N[1], N[0], N[2], {"id": 4}]),
    ("rows.sort", [{"a": 1, "b": "x"}, {"a": 1, "b": "B"}, {"a": 0, "b": "c"}], {"by": ["a", "b"]},
     [{"a": 0, "b": "c"}, {"a": 1, "b": "B"}, {"a": 1, "b": "x"}]),
    ("rows.limit", N, {"most": 2}, N[:2]), ("rows.limit", N, {"most": "{{= 1 + 1 }}", "from": "end"}, N[1:]), ("rows.limit", N, {"most": 0}, []),
    ("rows.unique", [*N, N[0]], {}, N), ("rows.unique", [*N, {"id": 7, "n": 1}], {"without": "id"}, N),
    ("rows.spread", [{"t": ["x", "y"], "k": 1}], {"field": "t", "keep": "all"}, [{"k": 1, "t": "x"}, {"k": 1, "t": "y"}]),
    ("rows.spread", [{"a": [1, 2], "b": [3]}], {"field": "a, b"}, [{"a": 1, "b": 3}, {"a": 2}]),
    ("rows.spread", [{"r": '[{"q": 1}]', "k": 2}], {"field": "r", "as": "one", "keep": "k"}, [{"one": {"q": 1}, "k": 2}]),
    ("rows.gather", N, {}, [{"data": N}]), ("rows.gather", N, {"into": "all", "without": "n"}, [{"all": [{"id": 1}, {"id": 2}, {"id": 3}]}]),
    ("rows.gather", N, {"fields": ["id", "n"]}, [{"id": [1, 2, 3], "n": [5, 9, 1]}]),
    ("rows.gather", [{"t": [1, 2]}, {"t": [3]}, {}], {"fields": {"all": "t"}, "flat": True, "missing": True}, [{"all": [1, 2, 3, None]}]),
    ("rows.group", N, {"count": [{"how": "average", "field": "n"}, {"how": "join", "field": "id", "as": "ids"}, {"how": "most", "field": "n"}]},
     [{"average_n": 5, "ids": "1, 2, 3", "most_n": 9}]),
    ("rows.rename", N[:1], {"names": {"n": "price.net", "no": "x"}}, [{"id": 1, "price": {"net": 5}}]),
    ("wait", N, {"seconds": 0}, N),
])
def test_an_operation_on_rows(name: str, rows: list[Any], args: dict[str, Any], want: Any) -> None:
    before = json.dumps(rows)
    assert one(name, rows, **args) == want
    assert json.dumps(rows) == before  # what came is as it was: another branch reads it too


LEFT = [{"k": 1, "x": "a"}, {"k": 2, "x": "b"}, {"k": 3, "x": "c"}]
RIGHT = [{"k": 2, "y": "B", "x": "?"}, {"k": 3, "y": "C"}, {"k": 9, "y": "Z"}]


@pytest.mark.parametrize("args,want", [
    ({"how": "append"}, [*LEFT, *RIGHT]),
    ({"how": "key", "on": "k"}, [{"k": 2, "x": "?", "y": "B"}, {"k": 3, "x": "c", "y": "C"}]),
    ({"how": "key", "on": "k", "clash": "first"}, [{"k": 2, "x": "b", "y": "B"}, {"k": 3, "x": "c", "y": "C"}]),
    ({"how": "key", "on": "k", "clash": "both", "matches": "first"},
     [{"k_1": 2, "x_1": "b", "k_2": 2, "y_2": "B", "x_2": "?"}, {"k_1": 3, "x_1": "c", "k_2": 3, "y_2": "C"}]),
    ({"how": "key", "on": "k", "keep": "first", "give": "first"}, LEFT),
    ({"how": "key", "on": "k", "keep": "second", "give": "second"}, RIGHT),
    ({"how": "key", "on": "k", "keep": "rest"}, [LEFT[0], RIGHT[2]]),
    ({"how": "key", "on": [["x", "y"]], "loose": True}, [{"k": 2, "x": "?", "y": "B"}, {"k": 3, "x": "c", "y": "C"}]),
    ({"how": "place"}, [{"k": 2, "x": "?", "y": "B"}, {"k": 3, "x": "b", "y": "C"}, {"k": 9, "x": "c", "y": "Z"}]),
    ({"how": "sql", "query": "SELECT a.k, b.y FROM input1 a LEFT JOIN input2 b ON a.k = b.k ORDER BY a.k DESC"},
     [{"k": 3, "y": "C"}, {"k": 2, "y": "B"}, {"k": 1, "y": None}]),
])
def test_two_lists_are_put_together(args: dict[str, Any], want: Any) -> None:
    out = go(START, code("l", "rows.spread", field="a"), code("r", "rows.spread", field="b"),
             code("m", "rows.merge", ["l", "r"], inputs=["{{l}}", "{{r}}"], **args), rows=[{"a": LEFT, "b": RIGHT}])
    assert out.output == want, out.error


def test_all_pairs_of_two_lists_and_what_a_join_without_a_key_says() -> None:
    at = At({"a": [1, 2], "b": [3, 4, 5]})
    made = OPS.run("rows.merge", {"inputs": ["{{a}}", "{{b}}"], "how": "all", "clash": "both"}, at.env)
    assert len(made) == 6 and made[1] == {"data_1": 1, "data_2": 4}
    for args, why in (({"how": "key"}, "name the fields"), ({"how": "zip"}, "not joined by 'zip'"), ({"how": "key", "on": "k", "keep": "x"}, "not 'x'")):
        with pytest.raises(RowsError, match=why):
            OPS.run("rows.merge", {"inputs": ["{{a}}", "{{b}}"], **args}, at.env)


def test_two_lists_compared_come_out_by_four_exits() -> None:
    out = go(START, code("l", "rows.spread", field="a"), code("r", "rows.spread", field="b"),
             code("m", "rows.compare", ["l", "r"], inputs=["{{l}}", "{{r}}"], on="k", without="y"),
             {"id": "new", "kind": "llm", "prompt": "{{= $json.k }}", "after": "m.second"},
             {"id": "same", "kind": "llm", "prompt": "never", "after": "m.same"}, rows=[{"a": LEFT[:2], "b": RIGHT}], output="new")
    made = out.states["m"].output
    assert made["first"] == [LEFT[0]] and made["same"] == [] and made["second"] == RIGHT[1:]
    assert made["different"] == [{"keys": {"k": 2}, "same": {"k": 2}, "different": {"x": {"first": "b", "second": "?"}}}]
    assert out.output == 3 and out.states["same"].status == "skipped"


def test_a_query_only_reads_the_rows_and_is_stopped_in_time(monkeypatch) -> None:
    env = {"a": [{"k": 1, "in": {"x": 1}, "yes": True}, {"k": 2}]}

    def ask(query: str) -> Any:
        return OPS.run("rows.merge", {"inputs": ["{{a}}"], "how": "sql", "query": query}, env)
    assert ask('SELECT k, "in", yes FROM input1 WHERE k = 1') == [{"k": 1, "in": {"x": 1}, "yes": 1}]
    for bad in ("DROP TABLE input1", "ATTACH 'x.db' AS x", "INSERT INTO input1 (k) VALUES (3)", "PRAGMA user_version = 1", "SELECT 1; SELECT 2",
                "SELECT load_extension('x')", "SELECT no FROM input1"):
        with pytest.raises(RowsError, match="the query"):
            ask(bad)
    monkeypatch.setattr("neuronium.skills.rows.SECONDS", 0.2)
    with pytest.raises(RowsError, match="longer than 0.2 seconds"):
        ask("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n")


@pytest.mark.parametrize("left,asks,right,more,want", [
    (5, ">", "3", {}, True), ("10", "<", "9", {}, False), ("b", ">", "a", {}, True), ("10", "=", 10, {}, True), (None, "=", "", {}, True),
    ("Text", "has", "ex", {}, True), ("Text", "starts", "t", {}, False), ("Text", "starts", "t", {"case": False}, True), ([1, 2], "has", "2", {}, True),
    ("Text", "ends not", "xt", {}, False), ("a1", "matches", r"^\w\d$", {}, True), ("A1", "matches not", "/^a/", {"case": False}, False),
    (None, "missing", None, {}, True), ("", "exists", None, {}, True), ([], "empty", None, {}, True), (0, "filled", None, {}, True),
    ("yes", "true", None, {}, True), ("false", "true", None, {}, False), ("text", "true", None, {}, True),
    ("2026-01-02", ">", "2026-01-01T23:00:00Z", {"kind": "date"}, True), ([1, 2, 3], ">=", 3, {"kind": "length"}, True),
    (None, "<", 5, {"kind": "number"}, False), ({"a": 1}, "=", '{"a": 1}', {}, True), ("1", "=", "true", {"kind": "yesno"}, True),
])
def test_what_a_condition_asks(left: Any, asks: str, right: Any, more: dict[str, Any], want: bool) -> None:
    assert judged(left, asks, right, **more) is want


def test_what_cannot_be_done_is_said_in_plain_words() -> None:
    """The message of a step that failed is read by a person: it names the row, and no fault of ours."""
    for name, args, why in (
            ("rows.set", {"fields": {"x": "{{= $json.nothing.deep }}"}}, "undefined"),
            ("rows.set", {"fields": {"n": "many"}, "types": {"n": "number"}}, "row 1: the field 'n' is to be a number, and it is 'many'"),
            ("rows.keep", {"where": {"left": "{{= $json.id }}", "is": ">", "right": "x", "as": "number"}}, "row 1: a condition compares '1' with 'x' as numbers"),
            ("rows.keep", {"where": {"left": 1, "is": "like", "right": 1}}, "cannot ask 'like'"),
            ("rows.group", {"count": [{"how": "middle", "field": "n"}]}, "cannot be counted by 'middle'"),
            ("rows.set", {"json": "{{= $json.n }}"}, "row 1: the text of the new row is no record"),
            ("script", {"program": "throw new Error('no stock')"}, "no stock"), ("script", {"program": "let a = 1"}, "end it with return"),
            ("wait", {"seconds": "soon"}, "how many seconds"), ("wait", {"seconds": 90_000}, "3600 seconds at most"),
            ("fail", {"message": "Too few: {{= $input.all().length }}"}, "Too few: 3")):
        with pytest.raises(RowsError) as said:
            one(name, N, **args)
        assert why in str(said.value) and "RowsError" not in str(said.value)
    with pytest.raises(RowsError, match="yes or no"):
        typed("maybe", "yesno")


def test_a_wait_ends_when_the_run_is_stopped() -> None:
    ctx = FakeCtx()
    threading.Timer(0.05, ctx.budget.cancel, ["stopped by a person"]).start()
    t0 = time.monotonic()
    with pytest.raises(BudgetExceeded, match="stopped by a person"):
        go(START, code("w", "wait", seconds=30), code("b", "rows.same"), rows=N, ctx=ctx)
    assert time.monotonic() - t0 < 10


def test_steps_that_cost_nothing_stop_with_the_run_too() -> None:
    """Regression: only steps that were counted asked whether the run was stopped, so one of operations on rows alone went
    on to its end after a person had stopped it."""
    ctx, ran = FakeCtx(), []

    def stopping(op: Any, env: dict[str, Any], c: Any) -> Any:
        ran.append(op.id)
        if op.id == "a":
            ctx.budget.cancel("stopped by a person")
        return execute(op, env, c)
    with pytest.raises(BudgetExceeded, match="stopped by a person"):
        Runtime(stopping).run(SkillGraph.from_plan({"steps": [START, code("a", "rows.same"), code("b", "rows.same", "a")]}), ctx,
                              inputs={"rows": N})
    assert ran == ["start", "a"]


def test_what_cannot_be_read_is_said_before_the_run() -> None:
    g = SkillGraph.from_plan({"steps": [
        START, code("a", "rows.set", fields={"x": "{{= $json. }}"}), code("b", "script", program="retrun 1 +"),
        code("c", "rows.split", exits=[{"name": "x", "where": "= )"}]), {"id": "d", "kind": "llm", "prompt": "x", "when": "= a b"},
        {"id": "e", "kind": "llm", "prompt": "x", "form": "{broken"}]})
    said = "\n".join(g.validate(code=OPS.names()))
    assert all(part in said for part in ("a: a formula cannot be read", "b: the program cannot be read", "c: the condition 'where'",
                                         "d: the condition 'when'", "e: the form of the answer is not JSON"))


def test_the_fields_a_person_can_choose_from() -> None:
    assert names_of([{"a": 1, "b": {"c": 2}}, "text", {"d": 3}]) == ["a", "b", "b.c", "d"]


def test_the_steps_a_plan_adds_name_each_other_in_their_formulas_too() -> None:
    """A part of a plan that is joined on has its steps renamed when their ids are taken: so are the names in formulas,
    conditions and programs."""
    g = SkillGraph.from_plan({"steps": [{"id": "s1", "kind": "llm", "prompt": "a"}]})
    done = Runtime(execute).run(g, FakeCtx(), inputs={})
    part = SkillGraph.from_plan({"steps": [
        {"id": "s1", "kind": "llm", "prompt": "b"},
        {"id": "s2", "kind": "llm", "prompt": "{{= s1.length + $('s1').all().length }} {{s1}}", "when": "= s1 != ''"},
        code("s3", "rows.keep", "s2", where="= $('s1').first().json.data == 'b'")]})
    assert join_part(g, part, done.states, prefix="w2_") == ["w2_s1", "s2", "s3"]
    assert g.op("s2").prompt == "{{= w2_s1.length + $('w2_s1').all().length }} {{w2_s1}}" and g.op("s2").when == "= w2_s1 != ''"
    assert g.op("s3").args["where"] == "= $('w2_s1').first().json.data == 'b'"


def test_a_formula_where_no_graph_runs_reads_what_it_is_given() -> None:
    assert render("{{= $json.a + item.a + b }} {{= $itemIndex }}", {"item": {"a": 1}, "b": 2, "index": 3}) == "4 3"
    assert Plain({"orders": [1, 2]}).records("orders") == [1, 2] and Plain({}).records("orders") is None


# == the form of an answer ==============================================================================================
EXAMPLE = {"name": "Anna", "score": 7, "tags": ["new"], "paid": True, "type": "client"}
SCHEMA = {"type": "object", "required": ["kind", "lines"], "additionalProperties": False, "properties": {
    "kind": {"type": "string", "enum": ["order", "question"]}, "sum": {"type": ["number", "null"], "minimum": 0},
    "lines": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/line"}}, "note": {"type": "string", "maxLength": 10}},
    "$defs": {"line": {"type": "object", "properties": {"sku": {"type": "string"}, "n": {"type": "integer"}}, "required": ["sku"]}}}


def test_a_form_is_a_schema_or_an_example_of_the_answer() -> None:
    made = schema_of(EXAMPLE)
    assert made["required"] == list(EXAMPLE) and made["properties"]["score"] == {"type": "number"}
    assert made["properties"]["tags"] == {"type": "array", "items": {"type": "string"}} and made["properties"]["type"] == {"type": "string"}
    assert schema_of(SCHEMA) is SCHEMA and schema_of(json.dumps(SCHEMA)) == SCHEMA
    assert schema_of({"type": "string", "description": "a name"})["type"] == "string"  # a schema of a text
    assert schema_of({"type": "string", "name": "Anna"})["required"] == ["type", "name"]  # an example with a field "type"
    assert schema_of({"anyOf": [{"type": "string"}, {"type": "null"}]}).get("anyOf") and schema_of([{"a": 1}])["type"] == "array"
    for bad in ("{broken", {}, None, "[]"):
        with pytest.raises(FormError):
            schema_of(bad)


@pytest.mark.parametrize("said,want", [
    ('{"kind": "order", "lines": [{"sku": "a"}]}', {"kind": "order", "lines": [{"sku": "a"}]}),
    ('Here it is:\n```json\n{"kind": "Order", "sum": "12.50", "lines": {"sku": 5, "n": "2"}}\n```', {"kind": "order", "sum": 12.5, "lines": [{"sku": "5", "n": 2}]}),
    ('{"output": {"kind": "order", "lines": [{"sku": "a", "n": 2.0}], "note": null, "sum": null}}', {"kind": "order", "lines": [{"sku": "a", "n": 2}], "sum": None}),
    ('{"kind": "question", "lines": "[{\\"sku\\": \\"a\\"}]"}', {"kind": "question", "lines": [{"sku": "a"}]}),
])
def test_what_means_the_right_thing_is_written_the_right_way(said: str, want: Any) -> None:
    value, wrong = answered(said, SCHEMA)
    assert value == want and not wrong


@pytest.mark.parametrize("said,why", [
    ("I cannot say", "there is no JSON in it"), ("", "there is no answer in it"),
    ('{"kind": "order"}', "lines is missing"), ('{"kind": "gift", "lines": [{"sku": "a"}]}', 'kind is "gift", and must be one of "order", "question"'),
    ('{"kind": "order", "lines": []}', "lines has 0 parts, and must have 1 at least"), ('{"kind": "order", "lines": [{"n": 1}]}', "lines[0].sku is missing"),
    ('{"kind": "order", "lines": [{"sku": "a", "n": 1.5}]}', "lines[0].n is number, and must be integer"),
    ('{"kind": "order", "lines": [{"sku": "a"}], "sum": -1}', "sum is -1, below 0"), ('{"kind": "order", "lines": [{"sku": "a"}], "x": 1}', "x is not asked for"),
    ('{"kind": "order", "lines": [{"sku": "a"}], "note": "a long, long note"}', "note has 17 characters, and must have 10 at most"),
])
def test_what_is_not_in_the_form_is_said(said: str, why: str) -> None:
    assert why in "; ".join(answered(said, SCHEMA)[1])
