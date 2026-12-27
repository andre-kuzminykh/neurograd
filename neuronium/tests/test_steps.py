"""The list of steps a run of the tool loop works by (NG-704, ``agent/steps.py``): it is read as it was meant, what was
done stays done, it costs no request and is no step of the graph, and it outlives a compaction and a crash."""
from __future__ import annotations

from typing import Any

import pytest

from neuronium.agent.loop import SUMMARY, faults
from neuronium.agent.steps import STEPS, Steps, offered, read
from neuronium.models.base import ModelError, ModelResponse, ToolCall
from neuronium.tools.base import Tool, schema
from neuronium.transcript import Transcript, unanswered

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


def turn(*calls: tuple[str, dict[str, Any]], text: str = "") -> dict[str, Any]:
    return {"text": text, "tool_calls": [{"id": f"c{i}{n}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)]}


def steps(*items: str, why: str = "") -> tuple[str, dict[str, Any]]:
    """A call of ``steps``: "done Read the letters", "now …", "next …"."""
    made = [{"state": state, "what": what} for state, _, what in (i.partition(" ") for i in items)]
    return "steps", {"steps": made, **({"why": why} if why else {})}


def look(e: Any, seen: "list[str] | None" = None) -> None:
    def fn(args: dict[str, Any], _t: Any) -> str:
        if seen is not None:
            seen.append(str(args.get("at")))
        return f"3 jars on {args.get('at')}"
    e.tools.add(Tool("look", "Look at a shelf.", schema({"at": "string"}), fn, "read"))


def told(e: Any, run_id: str) -> list[dict[str, Any]]:
    return [ev["data"] for ev in e.events.of_run(run_id, ("loop.steps",))]


def states(data: dict[str, Any]) -> list[str]:
    return [s["state"] for s in data["steps"]]


# == a list as a model writes it ============================================================================

@pytest.mark.parametrize("args", [
    {"steps": [{"what": "Read", "state": "done"}, {"what": "Count", "state": "now"}, {"what": "Write", "state": "next"}]},
    {"steps": '[{"what": "Read", "state": "done"}, {"what": "Count", "state": "now"}, {"what": "Write", "state": "next"}]'},
    {"todos": [{"content": "Read", "status": "completed"}, {"content": "Count", "status": "in_progress"},
               {"content": "Write", "status": "pending"}]},
    {"items": [{"text": "Read", "done": True}, {"text": "Count", "state": "In progress"}, {"text": "Write"}]},
    {"steps": ["1. [x] Read", "2. [>] Count", "3. [ ] Write"]},
    {"steps": "- Read (done)\n- Count (in progress)\n- Write\n"},
    {"steps": {"Read": "готово", "Count": "сейчас", "Write": "далее"}},
    {"_raw": 'Here it is: {"steps": [{"title": "Read", "status": "done"}, {"title": "Count", "status": "doing"}, '
             '{"title": "Write", "status": "todo"}]}'},
])
def test_a_list_is_read_as_it_was_meant(args: dict[str, Any]) -> None:
    """A small model writes the right list in the wrong form; to send it back for that is a request for nothing."""
    assert read(args) == [("Read", "done"), ("Count", "now"), ("Write", "next")]


@pytest.mark.parametrize("line, what", [
    ("2-way sync of the calendars", "2-way sync of the calendars"), ("10:30 call the client", "10:30 call the client"),
    ("Step outside the box", "Step outside the box"), ("[A] section of the report", "[A] section of the report"),
    ("Шаг 3: сверить суммы", "сверить суммы"), ("3.5 percent rise explained", "3.5 percent rise explained"),
    ("Send it (to Anna)", "Send it (to Anna)")])
def test_only_the_marks_of_a_list_are_taken_off_a_step(line: str, what: str) -> None:
    assert read({"steps": [line]}) == [(what, "next")]


@pytest.mark.parametrize("args", [{}, {"steps": []}, {"steps": ""}, {"steps": [{"state": "now"}]}, {"_raw": ""},
                                  {"steps": 3}])
def test_no_list_is_refused_with_what_to_send(args: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="whole list"):
        read(args)


def test_two_steps_worked_on_at_once_are_refused() -> None:
    """NG-704: one step at most is worked on; which of two it is, only the model knows, so the list stays as it was."""
    s = Steps()
    s.take(steps("now Read", "next Write")[1])
    with pytest.raises(ValueError, match="«Read»; «Write»"):
        s.take(steps("now Read", "now Write")[1])
    assert s.text() == "1. [now] Read\n2. [next] Write"


# == how a list changes =====================================================================================

def test_the_first_list_says_where_it_is_and_the_same_one_again_says_nothing() -> None:
    s = Steps()
    first = s.take(steps("next Read the letters", "next Count them", "next Write the answer")[1])
    assert first is not None and states(first) == ["now", "next", "next"]  # what waits first is what it goes on with
    assert (first["n"], first["of"]) == (1, 3) and not {"add", "drop", "why"} & set(first)  # a first list changed nothing
    assert s.take(steps("now Read the letters", "next Count them", "next Write the answer")[1]) is None


def test_a_changed_list_says_what_came_what_went_and_why() -> None:
    s = Steps()
    s.take(steps("now Read the letters", "next Count them", "next Write the answer")[1])
    data = s.take(steps("done Read the letters", "now Ask the sender for the missing page", "next Write the answer",
                        why="A page is missing")[1])
    assert data is not None and data["why"] == "A page is missing" and (data["n"], data["of"]) == (2, 3)
    words = {i["id"]: i["what"] for i in data["steps"]}
    assert [words[i] for i in data["add"]] == ["Ask the sender for the missing page"]
    assert [words[i] for i in data["drop"]] == ["Count them"]
    # with no ``why``, the words beside the call are the reason
    data = s.take(steps("done Read the letters", "now Write the answer")[1], "It is not needed: the page was found.")
    assert data is not None and data["why"] == "It is not needed: the page was found." and data["of"] == 2


def test_what_was_done_stays_done_when_a_later_call_leaves_it_out() -> None:
    s = Steps()
    s.take(steps("now Read", "next Count", "next Write")[1])
    s.take(steps("done Read", "now Count", "next Write")[1])
    data = s.take(steps("now Write")[1])
    assert data is not None and s.text() == "1. [done] Read\n2. [now] Write"  # Count was not done: it is dropped
    assert (data["n"], data["of"]) == (2, 2) and len(data["drop"]) == 1


def test_a_step_said_in_other_words_is_the_same_step_and_another_task_is_not() -> None:
    s = Steps()
    s.take(steps("now Read the letters", "next Check the totals", "next Write the letter to the supplier")[1])
    ids = [i.id for i in s.live]
    data = s.take(steps("now Read all of the letters", "next Check the totals with the contract",
                        "next Write the letter to the bank")[1])
    assert [i.id for i in s.live][:2] == ids[:2] and s.live[2].id != ids[2]
    assert data is not None and data["drop"] == [ids[2]] and data["add"] == [s.live[2].id]


def test_a_done_step_is_opened_again_by_its_own_words_only() -> None:
    s = Steps()
    s.take(steps("done Check the totals", "now Write the answer")[1])
    first = s.live[0].id
    s.take(steps("now Check the totals again", "next Write the answer")[1])
    assert [(i.what, i.state) for i in s.live][0] == ("Check the totals", "done")  # what was done was done
    s.take(steps("now Check the totals", "next Write the answer")[1])
    assert s.now is not None and s.now.id == first


# == the loop keeps it ======================================================================================

LOOP = [turn(steps("now Look in the hall", "next Look in the cellar", "next Say how many"), ("look", {"at": "the hall"})),
        turn(("look", {"at": "the cellar"}), steps("done Look in the hall", "now Look in the cellar", "next Say how many")),
        "Six jars."]


def test_a_list_costs_no_request_and_is_no_step_of_the_graph(make_engine) -> None:
    """NG-704: sent with the calls of its step, the list adds no request to the model, no operation to the run's graph
    and no charge to its budget; its answer stands where its call stood."""
    e, model = make_engine({"loop": LOOP, "verify": PASS}, NO_EXPLORE)
    look(e)
    r = e.run("Count the jars", mode="loop")
    assert r.ok and model.purposes()[:4] == ["loop", "loop", "loop", "verify"]  # (then what is learned from it)
    graph = e.runs.graph(r.run_id)["graph"]
    assert [(o["id"], o["tool"] if o["kind"] == "tool" else o["kind"]) for o in graph["ops"]] == [
        ("t1", "look"), ("t2", "look"), ("t3", "llm")]
    said = [m for m in model.calls[2].messages if m.role == "tool"]
    assert [m.name for m in said] == ["steps", "look", "look", "steps"] and unanswered(list(model.calls[2].messages)) == []
    assert "step 1 of 3 now, «Look in the hall»" in said[0].content and "of its own" not in said[0].content
    turns = [ev["data"] for ev in e.events.of_run(r.run_id, ("loop.turn",))]
    assert [[o["id"] for o in t["ops"]] for t in turns] == [["t1"], ["t2"]]
    # the last step is ended by the answer, and nothing of it is left
    assert [states(d) for d in told(e, r.run_id)] == [["now", "next", "next"], ["done", "now", "next"],
                                                      ["done", "done", "next"], ["done", "done", "next"]]
    assert told(e, r.run_id)[-1]["over"] is True  # one step the model never marked: it is said so, not called done


def test_a_task_that_makes_no_list_costs_what_it_did(make_engine) -> None:
    """NG-704: the simple stays simple: the same requests, tools and all, with the list on and off."""
    asked = []
    for on in (True, False):
        e, model = make_engine({"loop": [turn(("look", {"at": "the hall"})), "Three."], "verify": PASS}, NO_EXPLORE)
        look(e)
        r = e.run("Count the jars in the hall", mode="loop", harness={"steps": on})
        assert r.ok and told(e, r.run_id) == []
        asked.append([(c.purpose, [t.name for t in c.tools or []]) for c in model.calls])
    assert asked[0] == asked[1] and [p for p, _ in asked[0]] == ["loop", "loop", "verify"]


def test_a_list_sent_alone_is_answered_with_what_to_do(make_engine) -> None:
    e, model = make_engine({"loop": [turn(steps("now Look in the hall", "next Say how many")),
                                     turn(("look", {"at": "the hall"})),
                                     turn(steps("done Look in the hall", "done Say how many")), "Three."],
                            "verify": PASS}, NO_EXPLORE)
    look(e)
    r = e.run("Count the jars", mode="loop")
    answers = [m.content for m in model.calls[3].messages if m.role == "tool"]
    assert "Go on with it" in answers[0] and "Give the final answer now, whole" in answers[2]
    assert [ev["data"]["ops"][0]["id"] for ev in e.events.of_run(r.run_id, ("loop.turn",))] == ["t1"]  # no empty turn


def test_a_loop_that_only_changes_its_list_is_told_to_work(make_engine) -> None:
    lists = [turn(steps(f"now Look at shelf {n}", "next Say how many")) for n in range(1, 4)]
    e, model = make_engine({"loop": [*lists, "Nothing was counted."], "verify": PASS}, NO_EXPLORE)
    look(e)
    r = e.run("Count the jars", mode="loop")
    assert r.ok and "did nothing from it" in model.calls[3].messages[-1].content
    assert any(ev["type"] == "loop.stuck" for ev in e.events.of_run(r.run_id))


def test_a_list_the_engine_cannot_take_is_answered_and_the_calls_beside_it_are_made(make_engine) -> None:
    seen: list[str] = []
    e, model = make_engine({"loop": [turn(steps("now Look in the hall", "now Say how many"), ("look", {"at": "the hall"})),
                                     "Three."], "verify": PASS}, NO_EXPLORE)
    look(e, seen)
    r = e.run("Count the jars", mode="loop")
    refused = next(m.content for m in model.calls[1].messages if m.role == "tool" and m.name == "steps")
    assert r.ok and seen == ["the hall"] and refused.startswith("ERROR: one step can be") and told(e, r.run_id) == []


# == who is offered it ======================================================================================

@pytest.mark.parametrize("task", [
    "What is the capital of Portugal?", "Сколько будет 17 умножить на 23?",
    "Translate into French: good morning, dear colleagues.",
    "Чем отличается аренда от лизинга? Ответь в двух предложениях.",
    "Rename the idea 'smart shopping list' to something catchier: give three names."])
def test_a_short_task_is_offered_no_list_until_its_run_is_long(task: str) -> None:
    """Regression: a small model sent a list, alone in its turn, on a quarter of the short tasks it was given: one more
    call each, for nothing."""
    assert [offered(task, n) for n in range(1, 5)] == [False, False, True, True]


@pytest.mark.parametrize("task", [
    "Read the letters. Sum up the orders in them. Write the total to total.txt.",
    "Сделай так:\n1. прочитай письма\n2) выпиши заказы\n- посчитай итог",
    "Find every TODO in the Python files of this project, group them by file, write them to todo.md, then fix the ones "
    "that are one line long and list what you fixed."])
def test_a_task_whose_words_show_several_parts_is_offered_it_at_once(task: str) -> None:
    assert offered(task, 1)


def test_the_list_comes_with_the_third_request_of_a_run_that_looked_short(make_engine) -> None:
    e, model = make_engine({"loop": [*[turn(("look", {"at": f"shelf {n}"})) for n in range(3)], "Nine."],
                            "verify": PASS}, NO_EXPLORE)
    look(e)
    e.run("Count the jars", mode="loop")
    assert [STEPS.name in [t.name for t in c.tools or []] for c in model.calls if c.purpose == "loop"] == [
        False, False, True, True]


def test_a_callers_exact_grant_names_it_and_a_tool_of_that_name_is_that_tool(make_engine) -> None:
    def tools(e: Any, model: Any, **harness: Any) -> list[str]:
        model.calls.clear()
        e.run("Count the jars", mode="loop", harness=harness)
        return [t.name for t in model.calls[0].tools or [] if not t.name.startswith("memory")]

    e, model = make_engine({"loop": "Three.", "verify": PASS}, NO_EXPLORE)
    look(e)
    assert tools(e, model, _tools=["look"]) == ["look"]
    assert tools(e, model, _tools=["look", "steps"]) == ["look", "steps"]  # named, it is there from the start
    assert "steps" not in tools(e, model, _tools=[])  # nothing to do the steps by
    seen: list[Any] = []
    e.tools.add(Tool("steps", "Count the steps of a stair.", schema({"stair": "string"}),
                     lambda a, t: seen.append(a) or "12", "read"))
    model.calls.clear()
    model.handlers["loop"] = [turn(("steps", {"stair": "front"})), "Twelve."]
    r = e.run("How many steps has the front stair?", mode="loop")
    assert r.ok and seen == [{"stair": "front"}] and told(e, r.run_id) == []


def test_the_form_of_a_list_is_no_reason_for_a_dearer_model() -> None:
    """With ``harness.cascade`` a turn with a fault of form goes to a stronger model; a list is read whatever its form."""
    odd = ModelResponse(tool_calls=[ToolCall("1", "steps", {"steps": "1. Read\n2. Write"})])
    assert faults(odd, [STEPS]) == []


# == what it outlives =======================================================================================

def test_a_list_outlives_the_messages_it_was_sent_in(make_engine) -> None:
    """NG-704: a compaction takes the calls that held the list out of the conversation; the list is given back with the
    summary, or a part of the task that was only in it would be lost."""
    e, model = make_engine({"loop": [turn(steps("now Look in the hall", "next Look in the cellar", "next Say how many"),
                                          ("look", {"at": "the hall"})),
                                     *[turn(("look", {"at": f"shelf {n} " + "with a long name " * 60})) for n in range(5)],
                                     "Many jars."],
                            "compact": "Jars were counted in the hall.", "verify": PASS}, NO_EXPLORE)
    look(e)
    r = e.run("Count the jars", mode="loop", harness={"context_tokens": 1500})
    assert r.ok and any(ev["type"] == "loop.compacted" for ev in e.events.of_run(r.run_id))
    last = [c for c in model.calls if c.purpose == "loop"][-1].messages
    summary = next(m.content for m in last if m.content.startswith(SUMMARY))
    assert "Jars were counted in the hall." in summary
    assert "1. [now] Look in the hall\n2. [next] Look in the cellar\n3. [next] Say how many" in summary


def test_a_run_that_goes_on_has_its_list(make_engine) -> None:
    """NG-704, NG-504: the list is with the run, not with its process: after a stop it is as it last stood, the call that
    was not answered is read again, and the steps of the graph keep their numbers."""
    def refused(_req: Any) -> Any:
        raise ModelError("the key was refused", status=401)
    e, model = make_engine({"loop": [LOOP[0], LOOP[1], refused], "verify": PASS}, NO_EXPLORE)
    look(e)
    run = e.run("Count the jars", mode="loop")
    assert run.status == "failed"
    before = told(e, run.run_id)[-1]
    model.handlers["loop"] = [turn(("look", {"at": "the attic"}),
                                   steps("done Look in the cellar", "now Say how many")), "Nine jars."]
    r = e.resume(run.run_id)
    assert r.ok and r.text() == "Nine jars."
    news = told(e, r.run_id)
    back = next(d for d in news if d.get("resumed"))
    assert back["steps"] == before["steps"] and (back["n"], back["of"]) == (2, 3)
    assert states(news[-1]) == ["done", "done", "done"] and not any("add" in d for d in news)
    ops = e.runs.graph(r.run_id)["graph"]["ops"]
    assert [o["id"] for o in ops] == ["t1", "t2", "t3", "t4"] and [o["tool"] for o in ops[:3]] == ["look"] * 3
    _, messages = Transcript.load(e.store, r.run_id)
    assert unanswered(messages) == []


def test_what_may_change_the_work_asks_for_the_changed_list(make_engine) -> None:
    """A person's words and a check that failed name the list only to a model that keeps one."""
    box: dict[str, Any] = {}

    def second(_req: Any) -> dict[str, Any]:
        box["e"].steer(box["e"].runs.list()[0]["id"], "Count the attic too")
        return LOOP[1]
    fail = {"pass": False, "score": 0.2, "issues": ["the attic is missing"]}
    e, model = make_engine({"loop": [LOOP[0], second, "Six jars.",
                                     turn(("look", {"at": "the attic"}),
                                          steps("done Look in the hall", "done Look in the cellar", "now Look in the attic",
                                                "next Say how many", why="The attic was asked for")), "Nine jars."],
                            "verify": [fail, PASS]}, NO_EXPLORE)
    box["e"] = e
    look(e)
    r = e.run("Count the jars", mode="loop")
    loops = [c for c in model.calls if c.purpose == "loop"]
    words = next(m.content for m in loops[2].messages if "Count the attic too" in m.content)
    assert "send the whole changed list with `steps`" in words
    assert "send the whole changed list with `steps`" in loops[3].messages[-1].content
    assert r.ok and [d["why"] for d in told(e, r.run_id) if d.get("why")] == ["The attic was asked for"]
