"""An answer that fails its check goes back to work with the tools (NG-1207, ``harness.check_rounds``), and sub-agents
that may only read work at the same time (NG-1208, ``delegate`` with ``read_only``)."""
from __future__ import annotations

import threading
import time
from typing import Any

from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


def fail(*issues: str, score: float = 0.3) -> dict[str, Any]:
    return {"pass": False, "score": score, "issues": list(issues)}


def turn(*calls: tuple[str, dict[str, Any]], text: str = "") -> dict[str, Any]:
    return {"text": text, "tool_calls": [{"id": f"c{i}{n}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)]}


def price(e: Any, seen: list[str]) -> None:
    def read(args: dict[str, Any], _ctx: Any) -> str:
        seen.append(str(args["item"]))
        return f"{args['item']}: 2 900"
    e.tools.add(Tool("price", "The price of an item.", schema({"item": "string"}, ["item"]), read, "read"))


def kinds(e: Any, run_id: str) -> list[str]:
    return [ev["type"] for ev in e.events.of_run(run_id)]


# == the check sends the answer back ========================================================================

def test_an_answer_that_fails_its_check_goes_back_to_work_with_its_tools(make_engine) -> None:
    """Regression: an answer that failed its check was only rewritten as text, with no tool to call, so a figure
    nobody had looked up stayed missing, however well it was worded."""
    seen: list[str] = []
    e, model = make_engine({"loop": ["The box has a price.", turn(("price", {"item": "box"})), "The box is 2 900."],
                            "verify": [fail("the price is not stated"), PASS], "refine": "never asked"}, NO_EXPLORE)
    price(e, seen)
    r = e.run("What does the box cost?", mode="loop", harness={"_tools": ["price"], "check_rounds": 2})
    assert r.ok and r.passed and r.text() == "The box is 2 900." and r.issues == []
    assert seen == ["box"]
    assert model.purposes() == ["loop", "verify", "loop", "loop", "verify"]  # each answer is checked once, none reworded
    back = model.calls[2]
    assert [t.name for t in back.tools] == ["price"]  # it goes on with the same tools …
    assert back.messages[-2].content == "The box has a price."  # … in the same conversation
    assert "the price is not stated" in back.messages[-1].content and "with the tools" in back.messages[-1].content
    [sent] = [ev["data"] for ev in e.events.of_run(r.run_id) if ev["type"] == "loop.sent_back"]
    assert (sent["n"], sent["of"], sent["issues"]) == (1, 2, ["the price is not stated"])


def test_the_rounds_end_and_the_last_verdict_is_the_runs_own(make_engine) -> None:
    e, model = make_engine({"loop": ["One.", "Two.", "Three."],
                            "verify": [fail("no source"), fail("still no source"), fail("no source at all", score=0.4)],
                            "refine": "never asked"}, NO_EXPLORE)
    r = e.run("Say where it is from", mode="loop", harness={"_tools": ["calc"], "check_rounds": 2})
    assert r.ok and not r.passed and r.text() == "Three."
    assert (r.score, r.issues) == (0.4, ["no source at all"])
    assert model.purposes() == ["loop", "verify"] * 3
    assert kinds(e, r.run_id).count("loop.sent_back") == 2


def test_a_checklist_sends_the_answer_back_too(make_engine) -> None:
    e, model = make_engine({"loop": ["Hello.", "Hello, Ann."], "refine": "never asked"}, NO_EXPLORE)
    r = e.run("Greet the customer", mode="loop", harness={"_tools": ["calc"], "check_rounds": 1},
              checklist=[{"text": "names Ann", "must": True, "check": {"type": "contains", "value": "Ann"}}])
    assert r.ok and r.text() == "Hello, Ann." and r.checklist["status"] == "passed"
    assert model.purposes() == ["loop", "loop"]
    assert "names Ann" in model.calls[1].messages[-1].content


def test_no_round_is_left_when_the_run_has_to_stop(make_engine) -> None:
    """At its turn cap the loop does not go back to work: the answer stands with what the check said of it."""
    e, model = make_engine({"loop": ["A guess."], "verify": fail("not checked")}, NO_EXPLORE)
    r = e.run("Find it", mode="loop", harness={"_tools": ["calc"], "check_rounds": 3, "max_turns": 1})
    assert r.ok and r.text() == "A guess." and r.issues == ["not checked"]
    assert model.purposes() == ["loop", "verify"]


def test_without_rounds_nothing_changes(make_engine) -> None:
    e, model = make_engine({"loop": ["Found you."], "verify": [fail("the tier is not stated"), PASS],
                            "refine": "You are gold tier."}, NO_EXPLORE)
    r = e.run("What tier am I?", mode="loop", harness={"_tools": ["calc"]})
    assert r.ok and r.text() == "You are gold tier."
    assert model.purposes() == ["loop", "verify", "refine", "verify"]


def test_a_verifier_that_does_not_answer_leaves_the_answer_as_it_is(make_engine) -> None:
    e, model = make_engine({"loop": ["Done."], "verify": "no idea"}, NO_EXPLORE)
    r = e.run("Do it", mode="loop", harness={"_tools": ["calc"], "check_rounds": 2})
    assert r.ok and r.text() == "Done." and r.score is None
    assert "refine" not in model.purposes() and "loop.sent_back" not in kinds(e, r.run_id)


# == a person's no is final ================================================================================

def letter(e: Any, asked: list[Any]) -> None:
    e.tools.add(Tool("send", "Send a letter.", schema({"to": "string"}, ["to"]),
                     lambda a, _c: asked.append("sent") or "sent", "write"))


def test_a_persons_no_is_told_to_the_check_and_sends_nothing_back(make_engine) -> None:
    """Regression: an answer that said the person had refused the letter failed its check («the letter is not sent»),
    went back to work, and the person was asked about the same letter again."""
    asked: list[Any] = []
    e, model = make_engine({"loop": [turn(("send", {"to": "Ann"})), "I did not send it: you said no."],
                            "verify": fail("the letter is not sent"), "refine": "never asked"}, NO_EXPLORE)
    letter(e, asked)
    e.approver = lambda request: asked.append(request["tool"]) or False
    r = e.run("Send Ann the letter", mode="loop", harness={"_tools": ["send"], "check_rounds": 2})
    assert r.ok and r.text() == "I did not send it: you said no." and asked == ["send"]
    assert model.purposes() == ["loop", "loop", "verify"] and "loop.sent_back" not in kinds(e, r.run_id)
    said = model.calls[2].messages[-1].content
    assert "Calls a person did not allow" in said and "- send: a person did not allow it" in said
    assert r.issues == ["the letter is not sent"]  # the verdict is kept as it was given


def test_a_call_a_rule_denies_is_no_persons_no(make_engine) -> None:
    """A ``deny`` rule nobody was asked about leaves the check as it was: the answer goes back to work."""
    e, model = make_engine({"loop": [turn(("send", {"to": "Ann"})), "It cannot be sent.", "It cannot be sent from here."],
                            "verify": [fail("no other way was tried"), PASS]}, NO_EXPLORE)
    letter(e, [])
    e.tools.policy.deny.append("send")
    r = e.run("Send Ann the letter", mode="loop", harness={"_tools": ["send"], "check_rounds": 2})
    assert r.ok and r.passed and r.text() == "It cannot be sent from here."
    assert "Calls a person did not allow" not in model.calls[2].messages[-1].content


# == sub-agents that only read ==============================================================================

def test_sub_agents_that_only_read_work_at_the_same_time_and_can_change_nothing(make_engine) -> None:
    """Regression: every sub-agent worked alone, one after another, so three places to look in took three times as
    long, though none of them could change anything."""
    meet = threading.Barrier(2, timeout=10)  # both look at once, or the barrier breaks
    wrote: list[Any] = []

    def look(args: dict[str, Any], _ctx: Any) -> str:
        meet.wait()
        return f"{args['where']}: nothing new"

    def loop(request: Any) -> Any:
        messages = request.messages
        text = " ".join(m.content for m in messages)
        if "Look in the north" in text and messages[-1].role == "user" and "south" not in text:
            return turn(("look", {"where": "north"}))
        if "Look in the south" in text and messages[-1].role == "user" and "north" not in text:
            return turn(("look", {"where": "south"}))
        if messages[-1].role == "tool":
            handed = any(c.name == "delegate" for m in messages for c in m.tool_calls or [])
            return "Nothing new anywhere." if handed else "Nothing new there."
        return turn(("delegate", {"task": "Look in the north", "read_only": True}),
                    ("delegate", {"task": "Look in the south", "read_only": True}))

    e, model = make_engine({"loop": loop, "verify": PASS}, NO_EXPLORE)
    e.tools.add(Tool("look", "Look somewhere.", schema({"where": "string"}, ["where"]), look, "read"))
    e.tools.add(Tool("mark", "Mark a place.", schema({"where": "string"}, ["where"]),
                     lambda a, _c: wrote.append(a) or "marked", "write"))
    started = time.monotonic()
    r = e.run("Is there anything new?", mode="loop",
              harness={"_tools": ["look", "mark", "delegate"], "verify": False})
    assert r.ok and r.text() == "Nothing new anywhere." and time.monotonic() - started < 8
    begun = [ev["data"] for ev in e.events.of_run(r.run_id) if ev["type"] == "child.start"]
    assert [b["read_only"] for b in begun] == [True, True]
    for b in begun:
        [first, *_] = [c for c in model.calls if c.purpose == "loop"
                       and b["task"] in c.messages[-1].content and c.messages[-1].role == "user"]
        assert [t.name for t in first.tools] == ["look"]  # what changes something is not there, nor is delegation


def test_a_sub_agent_that_may_change_something_still_works_alone(make_engine) -> None:
    e, model = make_engine({"loop": [turn(("delegate", {"task": "Mark the north"}), ("delegate", {"task": "Mark the south"})),
                                     "Marked.", "Marked.", "Both are marked."]}, NO_EXPLORE)
    e.tools.add(Tool("mark", "Mark a place.", schema({"where": "string"}, ["where"]), lambda a, _c: "marked", "write"))
    r = e.run("Mark both", mode="loop", harness={"_tools": ["mark", "delegate"], "verify": False})
    assert r.ok and r.text() == "Both are marked."
    begun = [ev["data"] for ev in e.events.of_run(r.run_id) if ev["type"] == "child.start"]
    assert len(begun) == 2 and not any("read_only" in b for b in begun)
    [first, *_] = [c for c in model.calls if c.purpose == "loop" and "Mark the north" in c.messages[-1].content
                   and c.messages[-1].role == "user"]
    assert [t.name for t in first.tools] == ["mark"]
