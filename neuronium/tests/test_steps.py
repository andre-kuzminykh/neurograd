"""The tool loop's own list of steps (NG-704, ``agent/steps.py``): what is ahead is seen before it is done, the list
outlives a summary of the conversation and the death of the process, and a simple task costs no call more."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from neuronium import Engine, ScriptedModel
from neuronium.agent.steps import MAX_STEPS, StepList, read
from neuronium.channels.common import STATUS, Progress
from neuronium.opgraph import OpGraph
from neuronium.tools.base import Tool, schema
from neuronium.web import outline

from scripts import NO_EXPLORE  # noqa: E402
from test_opgraph import before, drawn, of  # noqa: E402
from test_resume import CONFIG, SRC  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


def steps(*items: str, why: str = "") -> dict[str, Any]:
    """A call of the tool: "now read" → {"what": "read", "state": "now"}."""
    given = [dict(zip(("state", "what"), i.split(" ", 1))) for i in items]
    return {"name": "steps", "arguments": {"steps": given, **({"why": why} if why else {})}}


def look(n: int) -> dict[str, Any]:
    return {"name": "look", "arguments": {"n": n}}


def turn(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"tool_calls": list(calls)}


def shelf(e: Engine, size: int = 0) -> None:
    e.tools.add(Tool("look", "Look at the shelf.", schema({"n": "integer"}), lambda a, t: f"jar {a['n']}" + "x" * size))


THREE = [turn(steps("now read", "next count", "next write"), look(1)),
         turn(steps("done read", "now count", "next write"), look(2)),
         turn(steps("done read", "done count", "now write"), look(3)), "All written."]


def states(e: Engine, run: str) -> list[list[str]]:
    return [[s["state"] for s in ev["data"]["steps"]] for ev in e.events.of_run(run, ("loop.steps",))]


# == the list itself =================================================================================================

def test_a_step_is_known_by_its_words_and_what_was_done_stays() -> None:
    s = StepList()
    first = s.write([{"what": "Read", "state": "now"}, {"what": "Count", "state": "next"}])
    assert first["added"] == [] and (first["done"], first["of"]) == (0, 2)
    news = s.write([{"what": "count. ", "state": "now"}, {"what": "Ask", "state": "next"}])
    assert [(i["id"], i["state"]) for i in s.items] == [(1, "dropped"), (2, "now"), (3, "next")]
    assert news["added"] == [3] and news["dropped"] == [1] and news["of"] == 2
    s.write([{"what": "Count", "state": "done"}, {"what": "Ask", "state": "now"}])
    news = s.write([{"what": "Ask", "state": "now"}, {"what": "Send", "state": "next"}])  # the done one left out
    assert [(i["id"], i["state"]) for i in s.items] == [(1, "dropped"), (2, "done"), (3, "now"), (4, "next")]
    assert news["dropped"] == [] and s.left() == ["Send"]
    assert s.write([{"what": "Ask", "state": "now"}, {"what": "Send", "state": "next"}]) is None  # nothing new


def test_one_step_at_a_time_is_now() -> None:
    s = StepList()
    s.write([{"what": w, "state": "now"} for w in "abc"])
    assert [i["state"] for i in s.items] == ["now", "next", "next"]
    s.write([{"what": "a", "state": "done"}, {"what": "b", "state": "next"}, {"what": "c", "state": "next"}])
    assert [i["state"] for i in s.items] == ["done", "now", "next"]


def test_two_steps_with_the_same_words_are_two() -> None:
    s = StepList()
    s.write([{"what": "check", "state": "done"}, {"what": "mend", "state": "now"}, {"what": "check", "state": "next"}])
    assert [i["id"] for i in s.items] == [1, 2, 3]
    s.write([{"what": "check", "state": "done"}, {"what": "mend", "state": "done"}, {"what": "check", "state": "now"}])
    assert [(i["id"], i["state"]) for i in s.items] == [(1, "done"), (2, "done"), (3, "now")]


def test_the_forms_small_models_use_are_read() -> None:
    assert read('[{"step": "a", "status": "in_progress"}, "b", {"text": "c", "state": "Completed"}]') == \
        [("a", "now"), ("b", "next"), ("c", "done")]


@pytest.mark.parametrize("given", [None, [], "a, b", [{"state": "now"}], [{"what": "a", "state": "maybe"}], [3],
                                   ["a"] * (MAX_STEPS + 1)])
def test_what_is_no_list_of_steps_is_refused_with_the_reason(given: Any) -> None:
    with pytest.raises(ValueError):
        StepList().write(given)


# == in the loop =====================================================================================================

def test_the_steps_ahead_are_seen_before_they_begin(make_engine) -> None:
    e, model = make_engine({"loop": THREE, "verify": PASS}, NO_EXPLORE)
    shelf(e)
    live, seen = OpGraph(), []

    def on(ev: dict[str, Any]) -> None:
        live.take(ev)
        if ev["type"] == "tool.call":
            seen.append([(n["name"], n["status"]) for n in live.listed("r1")])
    e.events.subscribe(on)
    r = e.run("Read, count and write", mode="loop")
    assert r.ok and len([c for c in model.calls if c.purpose == "loop"]) == 4
    assert seen == [[("read", "running"), ("count", "waiting"), ("write", "waiting")],
                    [("read", "done"), ("count", "running"), ("write", "waiting")],
                    [("read", "done"), ("count", "done"), ("write", "running")]]
    g = drawn(e, r.run_id)
    assert [n["status"] for n in g.listed("r1")] == ["done"] * 3 and g.changes == []
    for call, name in (("r1.t1", "read"), ("r1.t2", "count"), ("r1.t3", "write")):  # each call in its step
        assert g.nodes[call]["step"] == of(g, name)["id"] and before(g, call) == {of(g, name)["id"].split(".")[1]}
    # the list is no work: the graph the run is kept with, and learned from, has the calls alone
    assert [o.get("tool") for o in e.runs.graph(r.run_id)["graph"]["ops"]] == ["look", "look", "look", None]
    text = outline(g)
    assert any("1/3 read" in line for line in text) and any(line.startswith("  ") and "look" in line for line in text)


def test_a_changed_list_is_a_rebuild_with_its_reason(make_engine) -> None:
    e, _ = make_engine({"loop": [
        turn(steps("now read", "next count", "next write"), look(1)),
        turn(steps("done read", "now ask", "next write", why="the shelf is empty"), look(2)),
        turn(steps("done read", "done ask", "now write", "next send"), look(3)), "Done."], "verify": PASS}, NO_EXPLORE)
    shelf(e)
    g = drawn(e, e.run("Read, count and write", mode="loop").run_id)
    first, second = g.changes
    assert (first["kind"], first["why"]) == ("steps", "the shelf is empty")
    assert [g.nodes[n]["name"] for n in first["add"]] == ["ask"] and [g.nodes[n]["name"] for n in first["drop"]] == ["count"]
    assert second["why"] == "unsaid"  # no reason given: it says so, and makes none up
    gone = next(n for n in g.nodes.values() if n.get("name") == "count")
    assert gone["gone"] and gone["status"] == "skipped"
    send = of(g, "send")  # the run ended and the list never said it began: not shown as done
    assert (send["status"], send["why"]) == ("skipped", "unmarked")
    assert [n["num"] for n in g.listed("r1")] == [1, 2, 3, 4] and send["of"] == 4


def test_a_dropped_step_taken_up_again_leaves_no_ring(make_engine) -> None:
    e, _ = make_engine({"loop": [
        turn(steps("now a", "next b", "next c"), look(1)), turn(steps("now a", "next b"), look(2)),
        turn(steps("done a", "next b", "now c"), look(3)), turn(steps("done a", "now b", "done c"), look(4)), "Done."],
        "verify": PASS}, NO_EXPLORE)
    shelf(e)
    g = drawn(e, e.run("Three things", mode="loop").run_id)  # (``drawn`` checks that no step comes after itself)
    assert [(n["name"], n["status"]) for n in g.listed("r1")] == [("a", "done"), ("b", "done"), ("c", "done")]


def test_what_a_turn_did_before_it_marked_the_step_done_belongs_to_that_step(make_engine) -> None:
    e, model = make_engine({"loop": [
        turn(look(1), steps("now read", "next write")),  # the first list comes before the calls beside it
        turn(look(2), steps("done read", "now write"), look(3)), "Done."], "verify": PASS}, NO_EXPLORE)
    shelf(e)
    g = drawn(e, e.run("Read and write", mode="loop").run_id)
    assert [g.nodes[g.nodes[f"r1.t{n}"]["step"]]["name"] for n in (1, 2, 3)] == ["read", "read", "write"]
    last = [c for c in model.calls if c.purpose == "loop"][-1].messages[-3:]
    assert [m.name for m in last] == ["look", "steps", "look"]  # the answers stand in the calls' order
    assert last[0].content == "jar 2" and "[now] write" in last[1].content


def test_a_simple_task_costs_no_call_more(make_engine) -> None:
    made = []
    for on in (True, False):
        e, model = make_engine({"loop": [turn(look(1)), "One jar."], "verify": PASS},
                               {**NO_EXPLORE, "harness": {"steps": on}})
        shelf(e)
        r = e.run("What is on the shelf?", mode="loop")
        made.append([c.purpose for c in model.calls])
        assert ("steps" in [t.name for t in model.calls[0].tools]) is on and not states(e, r.run_id)
        assert not drawn(e, r.run_id).listed("r1")
    assert made[0] == made[1]


def test_the_list_outlives_a_summary_of_the_conversation(make_engine) -> None:
    e, model = make_engine({"loop": [
        turn(steps("now read all", "next write the letter", "next send it"), look(1)),
        *[turn(look(n)) for n in range(2, 9)], "Done."], "compact": "Seven jars seen.", "verify": PASS},
        {**NO_EXPLORE, "harness": {"context_tokens": 900}})
    shelf(e, 900)
    r = e.run("Read, write and send", mode="loop")
    assert e.events.of_run(r.run_id, ("loop.compacted",))
    said = next(m.content for c in model.calls if c.purpose == "loop" for m in c.messages if "Seven jars seen." in m.content)
    assert "1. [now] read all\n2. [next] write the letter\n3. [next] send it" in said


def test_a_wrong_list_is_an_error_the_model_reads_and_the_run_goes_on(make_engine) -> None:
    bad = {"name": "steps", "arguments": {"steps": [{"what": "read", "state": "perhaps"}]}}
    e, model = make_engine({"loop": [turn(bad, look(1)), "Done."], "verify": PASS}, NO_EXPLORE)
    shelf(e)
    r = e.run("Read", mode="loop")
    assert r.ok and not states(e, r.run_id)
    assert any(m.role == "tool" and m.content.startswith("ERROR: step 1") for m in model.calls[1].messages)


def test_the_list_between_the_same_calls_hides_no_going_round(make_engine) -> None:
    say = [turn(steps("now read", f"next {w}"), look(1)) for w in ("a", "b", "c")]
    e, _ = make_engine({"loop": [*say, "Done."], "verify": PASS}, NO_EXPLORE)
    shelf(e)
    assert e.events.of_run(e.run("Read", mode="loop").run_id, ("loop.stuck",))


def test_the_check_is_told_of_steps_never_begun(make_engine) -> None:
    e, model = make_engine({"loop": [turn(steps("now read", "next count", "next write"), look(1)), "Done."],
                            "verify": PASS}, NO_EXPLORE)
    shelf(e)
    e.run("Read, count and write", mode="loop")
    asked = next("\n".join(m.content for m in c.messages) for c in model.calls if c.purpose == "verify")
    assert "did not mark as begun or done\n- count\n- write\n" in asked


def test_the_list_is_offered_where_it_can_be_kept(make_engine) -> None:
    def offered(**harness: Any) -> list[str]:
        e, model = make_engine({"loop": "Done.", "verify": PASS}, {**NO_EXPLORE, "harness": harness})
        shelf(e)
        if harness.pop("own", False):
            e.tools.add(Tool("steps", "Count the stairs.", schema({}), lambda a, t: "12"))
        e.run("Read", mode="loop", harness=harness)
        return [t.name for t in model.calls[0].tools or ()]
    assert offered().count("steps") == 1 and "steps" not in offered(steps=False)
    assert offered(own=True).count("steps") == 1  # the workspace's own tool of this name keeps it
    assert "steps" not in offered(_tools=["look"]) and "steps" in offered(_tools=["look", "steps"])


def test_after_a_failed_check_the_work_stands_after_the_check(make_engine) -> None:
    e, _ = make_engine({"loop": [turn(steps("now read", "next write"), look(1)), "Half.", turn(look(2)), "Whole."],
                        "verify": [{"pass": False, "score": 0.2, "issues": ["no letter"]}, PASS]}, NO_EXPLORE)
    shelf(e)
    g = drawn(e, e.run("Read and write", mode="loop").run_id)
    assert g.nodes["r1.t1"]["step"] and not g.nodes["r1.t2"].get("step")
    assert [c["kind"] for c in g.changes] == ["check"]


# == in a messenger ==================================================================================================

@pytest.mark.parametrize("lang, head", [("ru", "Шаг 3 из 7"), ("en", "Step 3 of 7")])
def test_the_status_says_which_step_of_how_many(make_engine, lang: str, head: str) -> None:
    rest = [f"next part {n}" for n in range(4, 8)]
    e, _ = make_engine({"loop": [turn(steps("done part 1", "done part 2", "now part 3", *rest), look(1)), "Done."],
                        "verify": PASS}, NO_EXPLORE)
    shelf(e)
    p = Progress(lambda key, values: STATUS[lang][key].format(**values), lang=lang)
    shown: list[str] = []

    def on(ev: dict[str, Any]) -> None:
        p.take(ev)
        if ev["type"] == "tool.call":
            shown.append(p.render(str, str, str))
    e.events.subscribe(on)
    e.run("Seven parts", mode="loop")
    [text] = shown
    assert head in text and "✅ 1. part 1" in text and "▶️ 3. part 3\n   ↳ " in text and "▫️ 7. part 7" in text
    assert "look" in text


# == after the process died ==========================================================================================

CHILD = r'''
import os, sys
sys.path[:0] = sys.argv[2:]
from neuronium import Engine, ScriptedModel
from neuronium.tools.base import Tool, schema
from test_steps import CONFIG, look, steps, turn
e = Engine(sys.argv[1], config=CONFIG, env={}, model=ScriptedModel({"loop": [
    turn(steps("now read", "next count", "next write"), look(1)), turn(steps("done read", "now count", "next write"), look(2))]}))
e.tools.add(Tool("look", "Look at the shelf.", schema({"n": "integer"}),
                 lambda a, t: os._exit(3) if a["n"] == 2 else "jar"))
e.run("Read, count and write", mode="loop")
'''


def test_a_continued_run_has_the_list_it_had(tmp_path) -> None:
    here = str(Path(__file__).parent)
    p = subprocess.run([sys.executable, "-c", CHILD, str(tmp_path), SRC, here], capture_output=True, text=True, timeout=120)
    assert p.returncode == 3, p.stderr
    e = Engine(tmp_path, config=CONFIG, env={}, model=ScriptedModel({"loop": [
        turn(steps("done read", "done count", "now write"), look(3)), "All written."], "verify": PASS}))
    try:
        shelf(e)
        e.recover()
        run = e.runs.resolve("last")["id"]
        assert e.resume(run).ok
        assert states(e, run) == [["now", "next", "next"], ["done", "now", "next"], ["done", "done", "now"]]
        g = drawn(e, run, own=False)  # (a call that reads and was cut off is made again outside its step)
        assert [(n["name"], n["status"]) for n in g.listed("r1")] == [("read", "done"), ("count", "done"), ("write", "done")]
        assert not [c for c in g.changes if c["kind"] == "steps"]  # the same steps, not new ones
    finally:
        e.close()
