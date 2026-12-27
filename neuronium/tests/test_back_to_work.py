"""An answer that fails its check goes back to work with the tools (``harness.check_rounds``): the tool loop goes on
(NG-1207), a plan gets the steps it still needs (NG-1401). And sub-agents that may only read work at the same time
(NG-1208, ``delegate`` with ``read_only``)."""
from __future__ import annotations

import threading
import time
from typing import Any

import pytest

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


def test_the_check_is_told_which_listed_files_nobody_opened(make_engine) -> None:
    """Regression: a small model listed three notes, read two and made up what the third says (who answers for what); the
    check saw only the steps that were taken and passed the answer with 1.00. Which files a run opened is known without
    a model, so the check is told, and the work goes on with the file that was missed."""
    def judge(request: Any) -> dict[str, Any]:
        told = request.messages[-1].content
        return fail("notes/b.txt was not read") if "did not open: notes/b.txt\n" in told else PASS

    e, model = make_engine({"loop": [turn(("fs_list", {"path": "notes"})), turn(("fs_read", {"path": "notes/a.txt"})),
                                     "Ann does the texts, Bo the rest.", turn(("fs_read", {"path": "notes/b.txt"})),
                                     "Ann does the texts, Cy the rest."], "verify": judge}, NO_EXPLORE)
    (e.tools.root / "notes").mkdir()
    (e.tools.root / "notes" / "a.txt").write_text("Texts: Ann")
    (e.tools.root / "notes" / "b.txt").write_text("The rest: Cy")
    r = e.run("Read all the notes and say who does what", mode="loop", harness={"check_rounds": 1})
    assert r.passed and r.text() == "Ann does the texts, Cy the rest."
    assert model.purposes()[:7] == ["loop"] * 3 + ["verify"] + ["loop"] * 2 + ["verify"]
    assert "did not open" not in model.calls[6].messages[-1].content  # every file is read now, and nothing is said


@pytest.mark.parametrize(("risk", "source", "said"), [("read", "builtin", True), ("exec", "builtin", False), ("read", "mcp", False)])
def test_nothing_is_said_of_files_when_something_may_have_read_them_unseen(make_engine, risk, source, said) -> None:
    e, model = make_engine({"loop": [turn(("fs_list", {})), turn(("other", {})), "Done."], "verify": PASS}, NO_EXPLORE,
                           approve=lambda *a, **k: True)
    e.tools.add(Tool("other", "Does something.", schema({}), lambda args, ctx: "ok", risk, source))
    (e.tools.root / "a.txt").write_text("1")
    e.run("Do it", mode="loop", harness={"check_rounds": 1})
    asked = next(c.messages[-1].content for c in model.calls if c.purpose == "verify")
    assert ("did not open: a.txt" in asked) is said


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


def test_without_rounds_it_is_only_rewritten(make_engine) -> None:
    e, model = make_engine({"loop": ["Found you."], "verify": [fail("the tier is not stated"), PASS],
                            "refine": "You are gold tier."}, NO_EXPLORE)
    r = e.run("What tier am I?", mode="loop", harness={"_tools": ["calc"], "check_rounds": 0})
    assert r.ok and r.text() == "You are gold tier."
    assert model.purposes() == ["loop", "verify", "refine", "verify"]


def test_a_verifier_that_does_not_answer_leaves_the_answer_as_it_is(make_engine) -> None:
    e, model = make_engine({"loop": ["Done."], "verify": "no idea"}, NO_EXPLORE)
    r = e.run("Do it", mode="loop", harness={"_tools": ["calc"], "check_rounds": 2})
    assert r.ok and r.text() == "Done." and r.score is None
    assert "refine" not in model.purposes() and "loop.sent_back" not in kinds(e, r.run_id)


def test_an_answer_goes_back_once_unless_told_otherwise(make_engine) -> None:
    e, model = make_engine({"loop": ["Found you.", "You are gold tier."], "verify": [fail("the tier is not stated"), PASS],
                            "refine": "never asked"}, NO_EXPLORE)
    r = e.run("What tier am I?", mode="loop", harness={"_tools": ["calc"]})
    assert r.passed and r.text() == "You are gold tier." and model.purposes() == ["loop", "verify", "loop", "verify"]


# == a plan goes back too (NG-1401) ==========================================================================

READ_ONE = {"steps": [{"id": "s1", "kind": "tool", "name": "read a.txt", "tool": "fs_read", "args": {"path": "a.txt"}}],
            "output": "s1"}
THE_REST = {"steps": [
    {"id": "s2", "kind": "tool", "name": "read b.txt", "tool": "fs_read", "args": {"path": "b.txt"}},
    {"id": "s3", "kind": "llm", "name": "compare", "prompt": "Compare {{s1}} with {{s2}}"},
    {"id": "s4", "kind": "tool", "name": "write the result", "tool": "fs_write",
     "args": {"path": "c.txt", "content": "{{s3}}"}}], "output": "s3"}


def two_files(e: Any) -> None:
    root = e.tools.root
    (root / "a.txt").write_text("ads: 180", encoding="utf-8")
    (root / "b.txt").write_text("ads: 200", encoding="utf-8")
    e.approver = lambda request: True


def compare(request: Any) -> str:
    asked = request.messages[-1].content
    return "ANSWER: 180 and 200" if "ads: 180" in asked and "ads: 200" in asked else "ANSWER: a file is missing"


def test_a_plan_whose_answer_fails_its_check_gets_the_steps_it_still_needs(make_engine) -> None:
    """Regression (a live run of Qwen3-4B): a plan read one of the two files it was asked to compare and wrote no
    result; the check said so, and the answer was only rewritten as text, with the missing figure made up and the file
    still not written."""
    e, model = make_engine({"plan": READ_ONE, "plan.amend": THE_REST, "thought.cot": compare, "refine": "never asked",
                            "verify": [fail("b.txt was not read", "c.txt was not written"), PASS]}, NO_EXPLORE)
    two_files(e)
    r = e.run("Compare the ads in a.txt and b.txt, save the result to c.txt", mode="plan")
    assert r.passed and r.text() == "180 and 200" and (e.tools.root / "c.txt").read_text() == "180 and 200"
    assert model.purposes() == ["plan", "verify", "plan.amend", "thought.cot", "verify"]  # each answer checked once
    asked = model.calls[2].messages[-1].content
    assert "ads: 180" in asked and "- b.txt was not read" in asked and "Its answer, {{s1}}," in asked
    assert "with ids from s2 on" in asked
    events = {ev["type"]: ev["data"] for ev in e.events.of_run(r.run_id)}
    assert events["plan.sent_back"]["issues"] == ["b.txt was not read", "c.txt was not written"]
    grown = events["plan.extended"]
    assert (grown["why"], grown["part"], grown["ops"], grown["output"]) == ("check", 2, ["s2", "s3", "s4"], "s3")
    assert [o["id"] for o in grown["shape"]["ops"]] == ["s1", "s2", "s3", "s4"]
    realized = e.runs.graph(r.run_id)  # one graph, all of it done
    assert {k: v["status"] for k, v in realized["states"].items()} == dict.fromkeys(("s1", "s2", "s3", "s4"), "done")
    assert not any("planned in" in n for n in r.notes)  # it was not a plan made in parts …
    assert any("sent the work back" in n for n in r.notes)  # … and the result says what happened


def test_a_plan_with_no_step_to_add_is_reworded(make_engine) -> None:
    e, model = make_engine({"plan": READ_ONE, "plan.amend": {"steps": [], "more": False}, "refine": "Ads cost 180.",
                            "verify": [fail("not a sentence"), PASS]}, NO_EXPLORE)
    two_files(e)
    r = e.run("What do the ads in a.txt cost?", mode="plan")
    assert r.passed and r.text() == "Ads cost 180."
    assert model.purposes() == ["plan", "verify", "plan.amend", "refine", "verify"]  # the first answer is judged once
    assert "not a sentence" in model.calls[3].messages[-1].content


def test_a_plan_goes_back_as_often_as_it_may_and_no_more(make_engine) -> None:
    more = {"steps": [{"kind": "llm", "name": "again", "prompt": "Again: {{s1}}"}]}
    e, model = make_engine({"plan": READ_ONE, "plan.amend": more, "refine": "The end.", "verify": fail("still wrong"),
                            "thought.cot": ["ANSWER: again", "ANSWER: and again"]}, NO_EXPLORE)
    two_files(e)
    r = e.run("What do the ads in a.txt cost?", mode="plan", harness={"check_rounds": 2})
    assert not r.passed and r.issues == ["still wrong"]
    assert model.purposes().count("plan.amend") == 2 and model.purposes()[-3:] == ["verify", "refine", "verify"]
    assert [ev["data"]["n"] for ev in e.events.of_run(r.run_id, ("plan.sent_back",))] == [1, 2]
    e2, model2 = make_engine({"plan": READ_ONE, "refine": "180", "verify": fail("wrong")}, NO_EXPLORE)
    two_files(e2)
    e2.run("What do the ads in a.txt cost?", mode="plan", harness={"check_rounds": 0})
    assert model2.purposes() == ["plan", "verify", "refine", "verify"]


def test_the_same_words_are_judged_anew_once_the_work_is_done(make_engine) -> None:
    say = {"id": "s1", "kind": "llm", "name": "say", "prompt": "Say it is done"}
    write = {"steps": [{"id": "s2", "kind": "tool", "tool": "fs_write", "args": {"path": "c.txt", "content": "x"}},
                       {**say, "id": "s3", "after": ["s2"]}], "output": "s3"}
    e, model = make_engine({"plan": {"steps": [say], "output": "s1"}, "plan.amend": write, "refine": "never asked",
                            "thought.cot": "ANSWER: Done.", "verify": [fail("c.txt is not written"), PASS]}, NO_EXPLORE)
    two_files(e)
    r = e.run("Write x to c.txt", mode="plan")
    assert r.passed and r.text() == "Done." and (e.tools.root / "c.txt").read_text() == "x"
    assert model.purposes() == ["plan", "thought.cot", "verify", "plan.amend", "thought.cot", "verify"]


def test_a_plan_does_not_go_back_over_a_persons_no(make_engine) -> None:
    write = {"steps": [{"id": "s1", "kind": "tool", "tool": "fs_write", "args": {"path": "c.txt", "content": "x"}},
                       {"id": "s2", "kind": "llm", "prompt": "Say what was done", "on_error": ["s1"]}], "output": "s2"}
    e, model = make_engine({"plan": write, "thought.cot": "ANSWER: You said no, so nothing was written.",
                            "verify": fail("c.txt is not written"), "refine": "never asked"}, NO_EXPLORE)
    e.approver = lambda request: False
    r = e.run("Write x to c.txt", mode="plan")
    assert r.text() == "You said no, so nothing was written." and "plan.amend" not in model.purposes()


def test_an_answer_written_with_the_last_tokens_is_not_lost_to_its_check(make_engine) -> None:
    """Regression: with ``check_rounds`` on, the check of an answer written with the last of the run's tokens ended the
    run, and the answer with it."""
    e, model = make_engine({"loop": "A long answer. " * 20, "verify": PASS}, NO_EXPLORE)
    r = e.run("Tell me", mode="loop", harness={"_tools": ["calc"], "max_total_tokens": 30, "check_rounds": 2})
    assert r.ok and r.text().startswith("A long answer.") and model.purposes() == ["loop"]


def test_a_skill_keeps_the_steps_that_act_whether_or_not_the_answer_reads_them(make_engine) -> None:
    """Regression: a skill made from "count the words and save the count" counted and answered, and never saved: only
    what the answer reads was kept."""
    plan = {"steps": [{"id": "s1", "kind": "code", "name": "words", "code": "text.split",
                       "args": {"text": "{{task}}", "sep": " "}},
                      {"id": "s2", "kind": "tool", "name": "save", "tool": "fs_write",
                       "args": {"path": "n.txt", "content": "{{s1}}"}},
                      {"id": "s3", "kind": "tool", "name": "look", "tool": "fs_list", "args": {}},
                      {"id": "s4", "kind": "llm", "name": "say", "prompt": "There are {{s1}} words"}], "output": "s4"}
    e, _ = make_engine({"plan": plan, "thought.cot": "ANSWER: many", "verify": PASS,
                        "distill": {"name": "count-and-save", "description": "Count and save"}}, NO_EXPLORE)
    e.approver = lambda request: True
    r = e.run("one two three", mode="plan")
    assert r.created_skill and set(e.skills.get(r.created_skill).skill_graph().ids()) == {"s1", "s2", "s4"}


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
