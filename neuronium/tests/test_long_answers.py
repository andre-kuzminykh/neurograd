"""Long answers and long results: the check reads the whole answer (NG-1210), a call cut at the output limit is asked
for again smaller (NG-1211), what a tool returned stays whole while there is room for it (NG-1212), neighbouring reads
run together beside a call that acts (NG-1213), and a sub-agent reports to the agent above it (NG-1214)."""
from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from neuronium.agent.loop import ELIDE_FROM_TOKENS, KEEP_RECENT_TOOL_RESULTS, MAX_CUTS
from neuronium.models.base import ModelResponse, ToolCall
from neuronium.serve.http import Api
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402
from test_caller import READ, WRITE, Product, turn  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}
LINE = "One more line of the plan, with a price and a date in it.\n"


def document(chars: int) -> str:
    return "# The plan\n" + LINE * (chars // len(LINE)) + "The last line: signed by Ann."


def yes(e: Any) -> Any:
    e.approver = lambda request: True
    return e


def of(model: Any, purpose: str) -> list[Any]:
    return [c for c in model.calls if c.purpose == purpose]


# == the check reads the whole answer =======================================================================

def test_the_check_reads_a_long_answer_to_its_last_line(make_engine) -> None:
    """Regression: the verifier was shown the first 12,000 characters of an answer with an ellipsis after them, so a
    longer document that did all the task asked was judged unfinished and sent back to work."""
    text = document(30_000)
    e, model = make_engine({"loop": [text], "verify": PASS}, NO_EXPLORE)
    r = e.run("Write the plan and sign it", mode="loop", harness={"_tools": ["calc"], "check_rounds": 1})
    assert r.ok and r.text() == text
    shown = of(model, "verify")[0].messages[-1].content
    assert text in shown and "left out" not in shown


def test_an_answer_longer_than_the_check_can_read_keeps_its_end_and_the_check_is_told(make_engine) -> None:
    text = document(90_000)
    e, model = make_engine({"loop": [text], "verify": PASS}, NO_EXPLORE)
    e.run("Write the plan and sign it", mode="loop", harness={"_tools": ["calc"]})
    shown = of(model, "verify")[0].messages[-1].content
    assert len(shown) < 50_000 and "The last line: signed by Ann." in shown
    assert f"{len(text) - 48_000} characters from its middle are left out" in shown
    assert "do not count what may be there as missing" in shown


def test_a_checklist_judge_reads_the_whole_answer_too(make_engine) -> None:
    e, model = make_engine({"loop": [document(30_000), document(90_000)],
                            "checklist.judge": {"verdict": "yes", "reason": "it is signed"}}, NO_EXPLORE)
    signed = [{"text": "is signed", "must": True}]
    for long in (False, True):
        r = e.run("Write the plan and sign it", mode="loop", harness={"_tools": ["calc"]}, checklist=signed)
        assert r.checklist["status"] == "passed"
        shown = [c for c in of(model, "checklist.judge") if "The last line" in c.messages[-1].content][-1]
        assert ("left out" in shown.messages[-1].content) is long
        assert ("only what was left out could decide it" in shown.messages[-1].content) is long


@pytest.mark.parametrize("model, harness, chars", [
    ({"context_window": 200_000}, {}, 166_666),                          # a third of what it can read
    ({"context_window": 8_000}, {}, 12_000),                             # never less than it always had
    ({}, {}, 48_000),                                                    # not said: as the context of a task
    ({"context_window": 200_000}, {"context_tokens": 10_000}, 20_000)])  # the workspace said how much
def test_how_much_a_judge_is_shown(engine, model: dict[str, Any], harness: dict[str, Any], chars: int) -> None:
    text, checked = document(200_000), []

    def answer(call: dict[str, Any]) -> dict[str, Any]:
        if call["purpose"] != "verify":
            return {"text": text}
        checked.append(call["messages"][-1]["content"])
        return {"text": '{"pass": true, "score": 1.0, "issues": []}'}
    product = Product(Api(engine), {}, answer)
    product.follow(product.start(task="Write the plan", model={"by": "caller", **model}, harness=harness))
    assert f"{len(text) - chars} characters from its middle are left out" in checked[0]


# == a call cut at the output limit =========================================================================

def test_a_call_cut_at_the_output_limit_is_not_made_and_is_asked_for_smaller(make_engine) -> None:
    """Regression: a file whose text was cut at the output limit was written as it came, half of it, or its broken
    arguments failed and the model sent the same long call again."""
    saved: list[dict[str, Any]] = []
    whole = [turn(("save", {"text": "part one"})), turn(("save", {"text": "part two"})), "Saved in two parts."]
    half = ModelResponse("", [ToolCall("c1", "save", {"text": "part one and hal"})], finish="length")
    e, model = make_engine({"loop": [half, *whole], "verify": PASS}, NO_EXPLORE)
    yes(e).tools.add(Tool("save", "Save a text.", schema({"text": "string"}, ["text"]),
                          lambda a, _c: saved.append(a) or "saved", "write"))
    r = e.run("Save the text", mode="loop", harness={"_tools": ["save"]})
    assert r.ok and [a["text"] for a in saved] == ["part one", "part two"]
    said = of(model, "loop")[1].messages[-1]
    assert said.role == "user" and "in the middle of a call of save" in said.content and "make it shorter" in said.content
    [cut] = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.cut",))]
    assert (cut["tool"], cut["n"]) == ("save", 1)


def test_a_callers_model_says_its_answer_was_cut_in_a_call(engine) -> None:
    """Regression: the caller could only say the error may pass, and the same request was sent five times more."""
    asked: list[dict[str, Any]] = []

    def model(call: dict[str, Any]) -> dict[str, Any]:
        asked.append(call)
        return {"error": "stopped at the output limit in a call", "cut": True} if len(asked) == 1 else {"text": "Short."}
    product = Product(Api(engine), {}, model)
    run = product.follow(product.start(task="Go", tools=[WRITE], model={"by": "caller", "max_tokens": 900},
                                       harness={"verify": False}))
    assert run["output"] == "Short." and len(asked) == 2
    assert "(900 tokens)" in asked[1]["messages"][-1]["content"]


def test_calls_cut_again_and_again_end_in_an_answer(make_engine) -> None:
    half = ModelResponse("", [ToolCall("c1", "save", {})], finish="max_tokens")
    script = lambda req: "The text is not saved." if "Give the best final answer now" in req.messages[-1].content else half
    e, model = make_engine({"loop": script}, NO_EXPLORE)
    yes(e).tools.add(Tool("save", "Save a text.", schema({"text": "string"}, ["text"]), lambda a, _c: 1 / 0, "write"))
    r = e.run("Save the text", mode="loop", harness={"_tools": ["save"], "verify": False})
    assert r.text() == "The text is not saved."
    assert len(of(model, "loop")) == MAX_CUTS + 1
    [stop] = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.turn_limit",))]
    assert stop["reason"] == "cut"


# == a model's JSON answer that says nothing, and the language of an answer ==================================

def test_an_empty_object_is_asked_for_once_more_without_json_mode(make_engine) -> None:
    """Regression (a small open model on llama.cpp's server, a live run): held to JSON by the server, the model closed
    the object at once: ``{}`` for the plan and again for the corrected plan, so a task that could have been planned
    never was."""
    plan = {"steps": [{"id": "s1", "kind": "llm", "name": "write", "prompt": "Write the answer"}], "output": "s1"}
    e, model = make_engine({"plan": [{}, plan], "thought": "ANSWER: 42", "verify": PASS}, NO_EXPLORE)
    r = e.run("Say the number", mode="plan", harness={"fast_path": False})
    assert r.ok and r.text() == "42"
    assert [c.json for c in of(model, "plan")] == [True, False]  # the second time the model is not held to JSON
    assert [ev["data"]["purpose"] for ev in e.events.of_run(r.run_id, ("output.empty",))] == ["plan"]


def test_an_object_that_stays_empty_is_passed_on_after_one_more_call(make_engine) -> None:
    """The caller decides what an empty object means (here: no usable plan, so the task is one step)."""
    for again in ({}, "I would rather not."):
        e, model = make_engine({"plan": [{}, again], "thought": "ANSWER: 42", "verify": PASS}, NO_EXPLORE)
        ctx = e.open_run("Say the number")
        assert ctx.ask_json("plan", None, "Plan it") == {}
        e.close_run(ctx, "ok")
        assert len(of(model, "plan")) == 2


def test_a_task_in_another_script_asks_for_its_own_language_at_its_end(make_engine) -> None:
    """Regression (a small open model, a live run): a task in Russian was answered in English: what the prompt says of
    the language stood at its head, far before the English of everything after it."""
    said = {}
    for task in ("Посчитай сумму по файлу смета.txt", "Add up the figures of estimate.txt"):
        e, model = make_engine({"loop": ["42"], "verify": PASS}, NO_EXPLORE)
        e.run(task, mode="loop", harness={"_tools": ["calc"]})
        said[task] = of(model, "loop")[0].messages[1].content
    russian, english = said.values()
    assert russian.rstrip().endswith("write your answer in the language it is written in.)")
    assert english.rstrip().endswith("Add up the figures of estimate.txt")  # the prompts are in English already


# == what a tool returned stays whole while there is room ===================================================

def test_what_was_read_first_is_still_whole_after_many_calls(make_engine) -> None:
    """Regression: old results were cut to 600 characters four at a time however much room was left, so an agent that
    had read a document could not see it a few calls later."""
    policy = "The refund is paid in 14 days. " * 100  # about 3,000 characters
    reads = [turn(("look", {"what": f"page {i}"})) for i in range(KEEP_RECENT_TOOL_RESULTS + 6)]
    e, model = make_engine({"loop": [*reads, "In 14 days."], "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("look", "Read a page.", schema({"what": "string"}, ["what"]),
                     lambda a, _c: f"{a['what']}: {policy}", "read"))
    e.run("When is the refund paid?", mode="loop", harness={"_tools": ["look"], "context_tokens": 100_000})
    last = [m.content for m in of(model, "loop")[-1].messages if m.role == "tool"]
    assert len(last) == KEEP_RECENT_TOOL_RESULTS + 6 and not any("[elided]" in m for m in last)
    assert last[0] == f"page 0: {policy}"
    assert ELIDE_FROM_TOKENS <= 60_000  # and a long conversation is still kept from growing without end


# == neighbouring reads together ============================================================================

def test_reads_run_together_beside_a_call_that_acts(make_engine) -> None:
    """Regression: one call that acts among several that read made every one of them wait its turn."""
    meet, order = threading.Barrier(2, timeout=10), []  # two reads at once, or the barrier breaks

    def look(args: dict[str, Any], _c: Any) -> str:
        meet.wait()
        time.sleep(0.05)
        order.append("look")
        return f"{args['what']} read"

    e, model = make_engine({"loop": [turn(("look", {"what": "a"}), ("look", {"what": "b"}), ("mark", {"what": "c"}),
                                          ("look", {"what": "d"}), ("look", {"what": "e"})), "Done."],
                            "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("look", "Read.", schema({"what": "string"}, ["what"]), look, "read"))
    yes(e).tools.add(Tool("mark", "Mark.", schema({"what": "string"}, ["what"]),
                     lambda a, _c: order.append("mark") or "marked", "write"))
    r = e.run("Read and mark", mode="loop", harness={"_tools": ["look", "mark"], "verify": False})
    assert r.ok and order == ["look", "look", "mark", "look", "look"]
    results = [m.content for m in of(model, "loop")[1].messages if m.role == "tool"]
    assert results == ["a read", "b read", "marked", "d read", "e read"]  # in the order they were asked for


# == a sub-agent reports to the agent above it ==============================================================

def test_a_sub_agent_is_told_who_reads_its_answer(make_engine) -> None:
    """Regression: a sub-agent answered as if the person read it, with an account of its steps and no word on where a
    fact came from or what it had not found."""
    e, model = make_engine({"loop": [turn(("delegate", {"task": "Find the price", "read_only": True})),
                                     "2 900 (prices.md). No discount found.", "The price is 2 900."]}, NO_EXPLORE)
    r = e.run("What does it cost?", mode="loop", tools=[READ], call=lambda n, a: "2 900", toolset="caller",
              harness={"verify": False})
    top, below, _ = [c.messages[0].content for c in of(model, "loop")]
    assert r.text() == "The price is 2 900."
    assert "You are a sub-agent" in below and "what you looked for and did not find" in below
    assert "You are a sub-agent" not in top
