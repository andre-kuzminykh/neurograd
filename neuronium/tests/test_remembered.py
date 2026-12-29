"""What a process answers whoever began it, and what it remembers from run to run: the rows it had, what its programs wrote
down (NG-1703)."""
from __future__ import annotations

from typing import Any

import pytest

from scripts import NO_EXPLORE
from stopped import Died, buried
from test_by_hand import by_hand, sender
from test_groups import group, run
from test_rows import START, code

LETTERS = [{"id": "a", "sent": "2026-12-01", "n": 5}, {"id": "b", "sent": "2026-12-03", "n": 7}]


def ids(out: Any) -> list[Any]:
    return [r.get("id") for r in out["output"]]


def again(e: Any, rows: Any, name: str = "p") -> Any:
    return e.processes.run(name, "", {"rows": rows})["result"]


# == what a process answers ====================================================================================================
@pytest.mark.parametrize("args, rows, want", [
    ({"as": "json", "body": '{"got": {{= $json.id }}, "text": "two\nlines"}'}, [{"id": 7}], {"got": 7, "text": "two\nlines"}),
    ({"as": "json", "body": {"n": "{{= $input.all().length }}"}}, LETTERS, {"n": 2}),
    ({"as": "text", "body": "Thank you, {{= $json.id }}"}, LETTERS, "Thank you, a"),
    ({"body": {"ok": True}}, LETTERS, {"ok": True}),
    ({}, LETTERS, LETTERS[0]),
    ({"as": "all"}, LETTERS, LETTERS),
    ({"as": "none", "status": "204"}, LETTERS, None),
    ({"as": "redirect", "body": " https://example.com/thanks "}, LETTERS, "https://example.com/thanks"),
])
def test_a_process_answers_what_its_step_says_and_its_rows_go_on(make_engine, args: dict[str, Any], rows: Any, want: Any) -> None:
    """The answer is what the run gives, though a step after it gives something else."""
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("say", "answer", **args), code("after", "rows.limit", "say", most=1)], rows)
    assert out["ok"], out["error"]
    assert out["output"] == want
    states = e.runs.graph(out["run_id"])["states"]
    assert states["after"]["status"] == "done"


@pytest.mark.parametrize("args, why", [
    ({"as": "json", "body": "{not json"}, "not JSON"), ({"as": "redirect", "body": "nowhere"}, "no address"),
    ({"as": "file", "body": "x"}, "a file that the row carries"), ({"status": "fine", "body": 1}, "no status"),
    ({"as": "smoke"}, "one of first, all"),
])
def test_an_answer_that_cannot_be_given_fails_the_step(make_engine, args: dict[str, Any], why: str) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("say", "answer", **args)], LETTERS)
    assert not out["ok"] and why in out["error"]


def test_the_first_answer_given_inside_a_group_is_the_answer_of_the_process(make_engine) -> None:
    """A list gone over one by one, each part answers: the first is given. The rows of the group are what they were."""
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, group("each", START, code("say", "answer", body={"id": "{{= $json.id }}"}), foreach="$input", at_once=1),
                  code("count", "rows.gather", "each", fields=["id"])], LETTERS)
    assert out["ok"] and out["output"] == {"id": "a"}
    assert e.runs.graph(out["run_id"])["states"]["count"]["output"] == '[{"id": ["a", "b"]}]'


def test_an_answer_in_rows_that_go_round_is_kept_to_the_end(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, group("round", START, code("one", "rows.set", fields={"n": "{{= $json.n - 1 }}"}),
                               code("say", "answer", "one", body={"n": "{{= $json.n }}"}),
                               code("done", "rows.split", "say", exits=[{"name": "yes", "where": "= $json.n <= 0"}], **{"else": "no"}),
                               again="no", max_iter=9),
                  code("end", "rows.same", "round.yes")], [{"n": 3}])
    assert out["ok"], out["error"]
    assert out["output"] == {"n": 2}


def test_an_answer_that_was_given_is_known_after_a_stop(make_engine) -> None:
    sent: list[tuple[str, str]] = []
    e, _ = make_engine({}, NO_EXPLORE)
    sender(e, sent, die=1)
    by_hand(e, "p", [START, code("say", "answer", body={"taken": "{{= $json.id }}"}),
                     {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "say",
                      "args": {"to": "{{= $json.id }}", "text": "x"}}])
    with pytest.raises(Died):
        again(e, LETTERS[:1])
    [top] = e.runs.list(5)
    buried(e, top["id"])
    e.ask_person = lambda q, *a, **k: type("Asked", (), {"state": "answered", "answer": "Yes, it was done"})()
    r = e.resume(top["id"])
    assert r.status == "ok" and r.output == {"taken": "a"} and len(sent) == 1


# == the rows it had ==============================================================================================================
def test_a_process_takes_a_row_once_though_it_is_run_again(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    first = run(e, [START, code("new", "rows.new", by="{{= $json.id }}")], LETTERS)
    assert ids(first) == ["a", "b"]
    assert ids(again(e, [*LETTERS, {"id": "c"}, {"id": "c", "second": True}])) == ["c", "c"]  # (repeats are rows.unique's)
    assert again(e, LETTERS)["output"] == [] and again(e, LETTERS)["ok"]
    kept = e.store.query("SELECT value FROM process_seen")
    assert len(kept) == 3 and all(len(r["value"]) == 32 for r in kept)  # nothing of a letter can be read in it


def test_what_was_had_is_known_by_the_whole_row_and_only_so_many_are_remembered(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    run(e, [START, code("new", "rows.new", most=2)], [{"id": 1}, {"id": 2}, {"id": 3}])
    assert ids(again(e, [{"id": 1}, {"id": 2}, {"id": 3}, {"id": 3, "changed": True}])) == [1, 3]


@pytest.mark.parametrize("after, by, first, second, third", [
    ("number", "{{= $json.n }}", [("a", 5), ("b", 7)], [("c", 6), ("d", "8")], [("e", 8), ("f", 8.5)]),
    ("date", "{{= $json.n }}", [("a", "2026-12-01"), ("b", "2026-12-03")], [("c", "2026-12-02"), ("d", "2026-12-03T10:00:00Z")],
     [("e", "2026-12-03"), ("f", "2027-01-01")]),
])
def test_only_what_comes_after_all_that_came_before(make_engine, after: str, by: str, first: Any, second: Any, third: Any) -> None:
    e, _ = make_engine({}, NO_EXPLORE)

    def rows(of: Any) -> Any:
        return [{"id": i, "n": n} for i, n in of]
    assert ids(run(e, [START, code("new", "rows.new", by=by, after=after)], rows(first))) == ["a", "b"]
    assert ids(again(e, rows(second))) == ["d"]
    assert ids(again(e, rows(third))) == ["f"]
    out = again(e, [{"id": "g", "n": "soon"}])
    assert not out["ok"] and f"row 1: 'soon' is no {after}" in out["error"]


def test_steps_of_one_name_share_what_they_remember_and_one_of_them_forgets_it(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    steps = [START, code("kind", "rows.split", exits=[{"name": "clear", "where": "= $json.clear"}], **{"else": "rest"}),
             code("one", "rows.new", "kind.rest", by="{{= $json.id }}", name="letters"),
             code("two", "rows.new", "one", by="{{= $json.id }}", name="letters"),
             code("own", "rows.new", "one", by="{{= $json.id }}"),
             code("forget", "rows.new", "kind.clear", name="letters", forget=True),
             code("end", "rows.same", ["two", "own"])]
    assert ids(run(e, steps, LETTERS)) == ["a", "b"]  # only by "own": "two" remembers what "one" let through
    assert again(e, LETTERS)["output"] == []
    again(e, [{"clear": True}])
    assert again(e, LETTERS)["output"] == []  # let through by "one", and "own" still remembers them
    assert len(e.store.query("SELECT DISTINCT name FROM process_seen")) == 2


def test_rows_of_a_run_that_failed_are_not_taken_again_by_the_next_one(make_engine) -> None:
    """Nobody knows what was done with them: whoever goes on with that run goes on with them."""
    sent: list[tuple[str, str]] = []
    e, _ = make_engine({}, NO_EXPLORE)
    sender(e, sent, fail="b")
    steps = [START, code("new", "rows.new", by="{{= $json.id }}"),
             {"id": "send", "kind": "tool", "tool": "send", "foreach": "$input", "gives": "rows", "after": "new", "at_once": 1,
              "args": {"to": "{{= $json.id }}", "text": "x"}}]
    out = run(e, steps, LETTERS)
    assert not out["ok"] and sent == [("a", "x")]
    assert again(e, LETTERS)["output"] == [] and sent == [("a", "x")]
    sender(e, sent)
    assert e.resume(out["run_id"]).status == "ok" and sent == [("a", "x"), ("b", "x")]


def test_a_step_made_again_after_a_stop_gets_the_rows_it_had_got(make_engine, monkeypatch) -> None:
    """The process died after the rows were written down as had and before the step ended: they are not lost."""
    e, _ = make_engine({}, NO_EXPLORE)
    by_hand(e, "p", [START, code("new", "rows.new", by="{{= $json.id }}")])
    memory = e.processes.remembered
    told, was = [], memory.new

    def dies(*a: Any, **k: Any) -> Any:
        told.append(was(*a, **k))
        raise Died()
    monkeypatch.setattr(memory, "new", dies)
    with pytest.raises(Died):
        again(e, LETTERS)
    assert told == [[0, 1]]
    monkeypatch.setattr(memory, "new", was)
    [top] = e.runs.list(5)
    buried(e, top["id"])
    r = e.resume(top["id"])
    assert r.status == "ok" and [x["id"] for x in r.output] == ["a", "b"]
    assert again(e, LETTERS)["output"] == []


def test_a_version_in_shadow_finds_what_the_active_one_found_and_writes_nothing(make_engine) -> None:
    """Else it would get no rows at all, for the run beside it has just had them, and could never be compared."""
    e, _ = make_engine({}, NO_EXPLORE)
    run(e, [START, code("new", "rows.new", by="{{= $json.id }}")], LETTERS[:1])
    e.processes.lay_out("p", {"steps": [START, code("new", "rows.new", by="{{= $json.id }}"),
                                        code("more", "rows.set", "new", fields={"v": 2})]})
    out = e.processes.run("p", "", {"rows": LETTERS})
    assert ids(out["result"]) == ["b"] and out["shadow"]["output"] == [{**LETTERS[1], "v": 2}]
    assert len(e.store.query("SELECT * FROM process_seen")) == 2
    out = e.processes.run("p", "", {"rows": LETTERS})
    assert out["result"]["output"] == [] and out["shadow"]["output"] == []


def test_a_run_that_is_of_no_process_remembers_nothing_and_says_so(engine) -> None:
    from neuronium.skills.ir import SkillGraph

    graph = SkillGraph.from_plan({"steps": [START, code("new", "rows.new", by="{{= $json.id }}")]})
    for _ in range(2):
        r = engine.run("letters", graph=graph, inputs={"rows": LETTERS}, record=False)
        assert [x["id"] for x in r.output] == ["a", "b"]
    [end] = [x for x in engine.events.of_run(r.run_id, ("op.end",)) if x["node"] == "new"]
    assert "of no process" in end["data"]["note"] and not engine.store.query("SELECT * FROM process_seen")


# == what its programs write down ==================================================================================================
COUNTER = """const all = $getWorkflowStaticData('global'), mine = $getWorkflowStaticData('node');
all.runs = (all.runs || 0) + 1; mine.last = $json.n;
return [{json: {runs: all.runs, last: mine.last, other: all.other || null}}];"""


def test_a_program_finds_what_it_wrote_down_in_the_run_before(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    steps = [START, code("count", "script", program=COUNTER),
             group("in", START, code("count", "script", program="const d = $getWorkflowStaticData('node'); d.x = (d.x || 0) + 1;"
                                                                "$getWorkflowStaticData('global').other = d.last ?? 'none';"
                                                                "return [{json: {...$json, x: d.x}}];"), after="count")]
    assert run(e, steps, [{"n": 1}])["output"] == [{"runs": 1, "last": 1, "other": None, "x": 1}]
    assert again(e, [{"n": 2}])["output"] == [{"runs": 2, "last": 2, "other": "none", "x": 2}]
    names = {r["name"] for r in e.store.query("SELECT name FROM process_notes")}
    assert names == {"", "count", "in/count"}


def test_a_program_in_shadow_writes_nothing_down(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    run(e, [START, code("count", "script", program=COUNTER)], [{"n": 1}])
    e.processes.lay_out("p", {"steps": [START, code("count", "script", program=COUNTER), code("same", "rows.same", "count")]})
    out = e.processes.run("p", "", {"rows": [{"n": 2}]})
    assert out["result"]["output"][0]["runs"] == 2
    assert again(e, [{"n": 3}])["output"][0]["runs"] == 3


def test_what_a_program_writes_down_has_a_limit(make_engine) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    out = run(e, [START, code("much", "script", program="$getWorkflowStaticData('global').x = 'a'.repeat(1100000); return [];")], [{}])
    assert not out["ok"] and "too long" in out["error"]
