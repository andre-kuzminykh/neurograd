"""Steps inside a step (NG-1703): a list gone over in parts, rows that go round until they are done, what the steps inside
read of the ones around them, and how it goes on after a stop."""
from __future__ import annotations

from typing import Any

import pytest

from neuronium.skills.ir import MissingInputs, SkillGraph
from neuronium.skills.ops import CodeOps
from neuronium.tools.base import Tool, ToolError, schema
from neuronium.web import outline

from scripts import NO_EXPLORE
from stopped import Died, buried
from test_by_hand import ORDERS, by_hand, sender
from test_opgraph import drawn
from test_rows import START, code


def group(id_: str, *steps: dict[str, Any], after: Any = "start", **more: Any) -> dict[str, Any]:
    return {"id": id_, "kind": "skill", "graph": {"steps": list(steps)}, "after": after, **more}


def run(e: Any, steps: list[dict[str, Any]], rows: Any, name: str = "p") -> Any:
    by_hand(e, name, steps)
    return e.processes.run(name, "", {"rows": rows})["result"]


def states(e: Any, out: Any) -> dict[str, Any]:
    return e.runs.graph(out["run_id"])["states"]


def checker(e: Any, ready: dict[str, int], asked: list[str], die: int = 0) -> None:
    """A tool that says "ready" of an id once it has answered about it as many times as ``ready`` says."""
    answered: list[str] = []

    def check(args: dict[str, Any], _t: Any) -> Any:
        asked.append(args["id"])
        if len(asked) == die:
            raise Died()
        answered.append(args["id"])
        return {"id": args["id"], "state": "ready" if answered.count(args["id"]) >= ready[args["id"]] else "wait"}
    e.tools.add(Tool("check", "Check.", schema({"id": "string"}), check, "read"))


POLL = group("poll",
             START,
             {"id": "ask", "kind": "tool", "tool": "check", "args": {"id": "{{= $json.id }}"}, "foreach": "$input",
              "gives": "rows", "after": "start"},
             code("ready", "rows.split", "ask", exits=[{"name": "yes", "where": "= $json.state == 'ready'"}], **{"else": "no"}),
             again="no")


# == in parts ===============================================================================================================
def test_a_list_is_gone_over_in_parts_and_each_row_still_knows_where_it_is_from(make_engine) -> None:
    """Two orders at a time, one part after another. A step inside reads the order a row came from by the name of the step
    around it, and so does a step after the group."""
    sent: list[tuple[str, str]] = []
    e, model = make_engine({}, NO_EXPLORE)
    sender(e, sent)
    rows = [{"id": n, "city": f"City {n}", "lines": [{"sku": f"{n}{x}"} for x in "ab"]} for n in range(1, 6)]
    out = run(e, [{**START, "name": "Orders"}, code("line", "rows.spread", field="lines"),
                  group("each", START, code("n", "rows.set", fields={
                      "part": "{{= $input.all().length }}", "city": "{{= $('Orders').item.json.city }}"}),
                        {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "at_once": 1, "gives": "rows",
                         "after": "n", "args": {"to": "{{= $json.city }}", "text": "{{= $json.sku }} of {{= $json.part }}"}},
                        after="line", foreach="$input", batch=4, at_once=1),
                  code("end", "rows.set", "each", fields={"id": "{{= $('Orders').item.json.id }}", "sku": "{{= $('line').item.json.sku }}"})],
              rows)
    assert out["ok"], out["error"]
    assert sent == [(f"City {n}", f"{n}{x} of {4 if n < 5 else 2}") for n in range(1, 6) for x in "ab"]
    assert out["output"] == [{"sent_to": f"City {n}", "id": n, "sku": f"{n}{x}"} for n in range(1, 6) for x in "ab"]
    assert not model.calls and len(e.runs.children(out["run_id"])) == 3


def test_a_part_that_gives_nothing_does_not_stop_the_others(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, group("each", START, code("k", "rows.keep", where="= $json.total > 10"), foreach="$input")],
              [ORDERS[2], ORDERS[0], ORDERS[2], ORDERS[1]])
    assert out["output"] == [ORDERS[0], ORDERS[1]]


def test_a_group_with_exits_has_them_for_all_parts_together(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, group("each", START, code("big", "rows.split", exits=[{"name": "yes", "where": "= $json.total >= 30"}], **{"else": "no"}),
                               foreach="$input", batch=2),
                  code("a", "rows.set", "each.yes", fields={"was": "{{= $('start').item.json.id }}"}, keep="none"),
                  code("b", "rows.set", "each.no", fields={"small": "{{= $('start').item.json.id }}"}, keep="none"),
                  code("all", "rows.merge", ["a", "b"], inputs=["{{a}}", "{{b}}"])], ORDERS)
    assert out["output"] == [{"was": 1}, {"was": 2}, {"small": 3}]


def test_a_list_in_a_list(make_engine) -> None:
    """A group in a group: the inner steps read the steps around both."""
    e, _ = make_engine({}, NO_EXPLORE)
    inner = group("lines", START, code("say", "rows.set", keep="none", fields={
        "said": "{{= $('Orders').item.json.city }}/{{= $('start').item.json.id }}: {{= $json.lines.sku }} for {{= rate }}"}),
                  after="spread", foreach="$input")
    by_hand(e, "p", [{**START, "name": "Orders", "id": "orders"},
                     group("each", START, code("spread", "rows.spread", field="lines", keep="id"), inner, after="orders",
                           foreach="$input", batch=2)])
    rows = [{"id": 1, "city": "Paris", "lines": [{"sku": "a"}, {"sku": "b"}]}, {"id": 2, "city": "Rome", "lines": [{"sku": "c"}]}]
    with pytest.raises(MissingInputs, match="rate"):  # what only the innermost step reads is asked for before the run
        e.processes.run("p", "", {"rows": rows})
    out = e.processes.run("p", "", {"rate": 3, "rows": rows})["result"]
    assert [r["said"] for r in out["output"]] == ["Paris/1: a for 3", "Paris/1: b for 3", "Rome/2: c for 3"], out["error"]


# == round until it is done ====================================================================================================
def test_rows_go_round_until_they_are_done(make_engine) -> None:
    """Three reports: one is ready at once, one the second time it is asked about, one the third. Each is asked about only
    until it is ready, and keeps the row it came from."""
    asked: list[str] = []
    e, _ = make_engine({}, NO_EXPLORE)
    checker(e, {"a": 2, "b": 1, "c": 3}, asked)
    out = run(e, [START, POLL, code("end", "rows.set", "poll.yes", fields={"n": "{{= $('start').item.json.n }}"}, keep="id")],
              [{"id": "a", "n": 1}, {"id": "b", "n": 2}, {"id": "c", "n": 3}])
    assert out["output"] == [{"id": "b", "n": 2}, {"id": "a", "n": 1}, {"id": "c", "n": 3}], out["error"]
    assert sorted(asked) == ["a", "a", "b", "c", "c", "c"]
    g = drawn(e, out["run_id"])
    assert g.nodes["r1.poll"]["rounds"] == 3 and g.nodes["r1.poll"]["status"] == "done"


def test_rows_that_never_are_done_fail_the_step_and_say_so(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    checker(e, {"a": 99}, [])
    out = run(e, [START, {**POLL, "max_iter": 4}], [{"id": "a"}])
    assert not out["ok"] and "it went round 4 times (max_iter), and 1 row is still to go round" in out["error"]


def test_a_group_is_left_from_several_places(make_engine) -> None:
    """``rows.leave``: a page of a list is read, and there is a next one or not; what is wrong leaves by an exit of its own."""
    pages = {"1": {"items": [1, 2], "next": "2"}, "2": {"items": [3], "next": ""}, "9": {"items": None}}
    e, _ = make_engine({}, NO_EXPLORE)
    e.tools.add(Tool("page", "Read.", schema({"n": "string"}), lambda a, _t: pages[a["n"]], "read"))
    out = run(e, [START, group(
        "read", START,
        {"id": "get", "kind": "tool", "tool": "page", "args": {"n": "{{= $json.page }}"}, "foreach": "$input", "gives": "rows", "after": "start"},
        code("ok", "rows.split", "get", exits=[{"name": "yes", "where": "= $json.items"}], **{"else": "no"}),
        code("more", "rows.keep", "ok.yes", where="= $json.next"),
        code("next", "rows.set", "more", fields={"page": "{{= $json.next }}"}, keep="none"),
        code("item", "rows.spread", "ok.yes", field="items"),
        code("out", "rows.leave", ["next", "item", "ok"], exits={"next": "{{next}}", "items": "{{item}}", "bad": "{{ok.no}}"}),
        again="next"),
        code("a", "rows.gather", "read.items", fields=["items"]), code("b", "rows.same", "read.bad"),
        code("all", "rows.leave", ["a", "b"], exits={"a": "{{a}}", "b": "{{b}}"})], [{"page": "1"}])
    assert out["output"] == {"a": [{"items": [1, 2, 3]}], "b": []}, out["error"]


# == what fails, and what is stopped ============================================================================================
def test_what_fails_inside_fails_the_part_and_goes_where_the_step_says(make_engine) -> None:
    sent: list[tuple[str, str]] = []
    e, _ = make_engine({}, NO_EXPLORE)
    sender(e, sent, fail="Rome")
    send = {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "start",
            "args": {"to": "{{= $json.city }}", "text": "hello"}}
    each = group("each", START, send, foreach="$input", at_once=1)
    out = run(e, [START, each], ORDERS)
    assert not out["ok"] and "no such address" in out["error"] and len(sent) == 1
    out = run(e, [START, {**each, "on_error": "pass"}], ORDERS, "q")
    assert ["error" in r for r in out["output"]] == [False, True, False], out["error"]
    assert "no such address" in out["output"][1]["error"] and out["output"][1]["city"] == "Rome"
    out = run(e, [START, each, code("bad", "rows.set", [], fields={"id": "{{= $('start').item.json.id }}"}, keep="none") | {"on_error": "each"},
                  code("all", "rows.merge", ["each", "bad"], inputs=["{{each}}", "{{bad}}"])], ORDERS, "r")
    assert out["output"] == [{"sent_to": "Paris"}, {"sent_to": "Oslo"}, {"id": 2}], out["error"]


@pytest.mark.parametrize("die", [2, 4, 5])
def test_it_goes_on_from_the_round_and_the_row_it_was_at(make_engine, die: int) -> None:
    """The process dies in the first round, in the second, in the third: nothing that was asked about and answered is asked
    about again, and what had left the group before is not lost."""
    asked: list[str] = []
    e, _ = make_engine({}, {**NO_EXPLORE, "harness": {"fast_path": False, "parallel": 1}})
    checker(e, {"a": 2, "b": 1, "c": 3}, asked, die=die)
    by_hand(e, "p", [START, POLL, code("end", "rows.set", "poll.yes", fields={"n": "{{= $('start').item.json.n }}"}, keep="id")])
    with pytest.raises(Died):
        e.processes.run("p", "", {"rows": [{"id": "a", "n": 1}, {"id": "b", "n": 2}, {"id": "c", "n": 3}]})
    top = next(r for r in e.runs.list(9) if not r["parent_id"])
    buried(e, top["id"])
    r = e.resume(top["id"])
    assert r.status == "ok", r.error
    assert r.output == [{"id": "b", "n": 2}, {"id": "a", "n": 1}, {"id": "c", "n": 3}]
    assert len(asked) == 7  # six answers and the question the process died with


def test_a_part_that_was_done_is_not_done_again_after_a_stop(make_engine) -> None:
    sent: list[tuple[str, str]] = []
    e, _ = make_engine({}, {**NO_EXPLORE, "harness": {"fast_path": False, "parallel": 1}})
    sender(e, sent, die=4)
    send = {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "start",
            "args": {"to": "{{= $('start').item.json.city }}", "text": "{{= $json.sku }}"}}
    by_hand(e, "p", [START, code("line", "rows.spread", field="lines"),
                     group("each", {**START, "id": "part"}, {**send, "after": "part"}, after="line", foreach="$input", batch=2, at_once=1),
                     code("end", "rows.set", "each", fields={"id": "{{= $('start').item.json.id }}"})])
    rows = [{"id": n, "city": f"City {n}", "lines": [{"sku": f"{n}{x}"} for x in "abc"]} for n in (1, 2)]
    with pytest.raises(Died):
        e.processes.run("p", "", {"rows": rows})
    top = next(r for r in e.runs.list(9) if not r["parent_id"])
    buried(e, top["id"])
    e.ask_person = lambda q, *a, **k: type("Asked", (), {"state": "answered", "answer": "Yes, it was done"})()
    r = e.resume(top["id"])
    assert r.status == "ok", r.error
    assert [s for _, s in sent] == ["1a", "1b", "1c", "2a", "2b", "2c"] and [x["id"] for x in r.output] == [1, 1, 1, 2, 2, 2]


# == switches of a step ============================================================================================================
def test_a_step_that_is_switched_off_lets_the_rows_by(make_engine) -> None:
    e, model = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("half", "rows.limit", most=1) | {"off": True},
                  code("s", "rows.split", "half", exits=[{"name": "x", "where": "= false"}, {"name": "y", "where": "= true"}]) | {"off": True},
                  {"id": "ask", "kind": "llm", "prompt": "never asked", "foreach": "$input", "after": "s.x", "off": True},
                  code("end", "rows.set", "ask", fields={"n": "{{= $('start').item.json.id }}"}, keep="none")], ORDERS)
    assert out["output"] == [{"n": 1}, {"n": 2}, {"n": 3}] and not model.calls, out["error"]


def test_a_step_that_takes_only_the_first_row_and_one_that_is_never_empty(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("k", "rows.keep", where="= false") | {"never_empty": True},
                  code("first", "rows.set", fields={"n": "{{= $input.all().length }}"}, keep="id") | {"once": True},
                  code("all", "rows.merge", ["k", "first"], inputs=["{{k}}", "{{first}}"])], ORDERS)
    assert out["output"] == [{}, {"id": 1, "n": 1}], out["error"]


def test_a_list_from_a_branch_that_was_not_taken_has_no_rows(make_engine) -> None:
    """Regression: a step that read the rows of one that did not run got the words "{{never}}" for a row."""
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("i", "rows.split", exits=[{"name": "none", "where": "= false"}], **{"else": "rest"}),
                  code("never", "rows.same", "i.none"), code("some", "rows.same", "i.rest"),
                  code("m", "rows.merge", ["never", "some"], inputs=["{{never}}", "{{some}}"]),
                  {"id": "say", "kind": "code", "code": "template", "args": {"text": "{{item.id}}"}, "foreach": "{{never}}", "after": ["never", "m"]},
                  code("end", "rows.leave", ["say", "m"], exits={"say": "{{say}}", "m": "{{m}}"})], ORDERS)
    assert out["output"] == {"say": [], "m": ORDERS}, out["error"]


# == before it runs, and on the page ==================================================================================================
def test_what_is_wrong_with_a_group_is_said_before_it_runs() -> None:
    ops = CodeOps().names()
    g = SkillGraph.from_plan({"steps": [START, {**POLL, "again": "maybe"}, code("x", "rows.same", "poll.yess"),
                                        group("g", START, code("s", "rows.sortt"), code("t", "rows.same", "nowhere"))]})
    said = " | ".join(g.validate(code=ops))
    assert "poll: its rows are to go round by the exit 'maybe', which its last step (ready) does not have" in said
    assert "x takes the exit 'yess' of poll, which has yes, no" in said
    assert "g/s: unknown code op 'rows.sortt'" in said and "g/t waits for 'nowhere', which is not a step" in said


def test_the_way_a_step_treats_a_failure_is_no_step_it_waits_for(make_engine) -> None:
    """Regression: ``"on_error": "pass"`` of a step was also read as "runs when the step 'pass' fails", and a process laid
    out in a file with it was refused."""
    g = SkillGraph.from_plan({"steps": [START, code("a", "rows.same") | {"on_error": "pass"}, code("b", "rows.same", []) | {"on_error": ["a"]}]})
    assert not g.doubts and [(e.src, e.dst) for e in g.edges if e.kind == "error"] == [("a", "b")] and g.op("a").on_error == "pass"
    e, _ = make_engine({}, NO_EXPLORE)
    assert e.processes.lay_out("p", {"steps": [START, code("a", "rows.same") | {"on_error": "pass"}]})


def test_the_steps_inside_are_drawn_in_their_step(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, group("each", START, code("n", "rows.set", fields={"a": 1}), name="Every order", foreach="$input", batch=2)], ORDERS)
    g = drawn(e, out["run_id"])
    inner = [r for r in g.runs.values() if r.get("in") == "r1.each"]
    assert len(inner) == 2 and all(r["status"] == "ok" for r in inner)
    assert g.nodes["r1.each"]["what"] == "n" and g.nodes["r1.each"]["ticks"] == [1, 1]
    assert "Every order" in "\n".join(outline(g))


def test_formulas_inside_count_in_the_zone_of_the_process_and_know_its_run(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START | {"args": {"zone": "Asia/Tokyo"}},
                  group("g", START, code("t", "rows.set", keep="none", fields={"zone": "{{= $now.zoneName }}", "run": "{{= $execution.id }}", "of": "{{= $workflow.name }}"})),
                  code("end", "rows.set", "g", fields={"after": "{{= $execution.id }}"})], ORDERS[:1])
    assert out["output"] == [{"zone": "Asia/Tokyo", "run": out["run_id"], "of": "p", "after": out["run_id"]}], out["error"]


def test_a_failure_the_tool_raises_inside_reads_as_it_was_said(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)

    def closed(_a: Any, _t: Any) -> Any:
        raise ToolError("the shop is closed")
    e.tools.add(Tool("buy", "Buy.", schema({}), closed, "read"))
    out = run(e, [START, group("g", START, {"id": "buy", "kind": "tool", "tool": "buy", "args": {}, "after": "start"})], ORDERS)
    assert out["error"].endswith("the shop is closed") and "Error:" not in out["error"]


def test_a_step_that_stands_in_for_another_gets_the_rows_that_came_to_it(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("a", "fail", message="no"), code("b", "rows.set", [], fields={"by": "b"}, keep="id") | {"fallback_for": "a"},
                  code("c", "rows.same", "a")], ORDERS[:2])
    assert out["output"] == [{"id": 1, "by": "b"}, {"id": 2, "by": "b"}], out["error"]
