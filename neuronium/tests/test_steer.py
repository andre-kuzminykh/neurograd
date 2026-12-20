"""What a person adds to a task while it runs (``Engine.steer``; docs/TELEGRAM-UX.md, section 6): the tool loop
reads it before its next request, a plan is repaired at the boundary between its steps, and the answer is checked
against the task as it stands."""
from __future__ import annotations

from scripts import NO_EXPLORE, first_line

VERIFIED = {"pass": True, "score": 0.9, "issues": []}
AUTO = {**NO_EXPLORE, "permissions": {"mode": "auto"}, "learn": {"explore": False, "auto_skills": False}}


def events(e, run_id: str, kind: str) -> list[dict]:
    return [{k: v for k, v in ev["data"].items() if k != "depth"} for ev in e.events.of_run(run_id)
            if ev["type"] == kind]


def calls(model, purpose: str) -> list:
    return [c for c in model.calls if c.purpose == purpose]


def test_the_tool_loop_reads_what_the_person_added_before_its_next_request(make_engine) -> None:
    search = {"tool_calls": [{"name": "calc", "arguments": {"expression": "6*7"}}]}
    e, model = make_engine({"loop": [search, "Prices: 42 roubles, 0.5 dollars"], "verify": VERIFIED}, AUTO)
    calc = e.tools.get("calc").fn

    def slow_calc(args, t):  # the person writes while the call runs: the call finishes first
        assert e.steer(t.ctx.run_id, "and in dollars too") == 0
        return calc(args, t)

    e.tools.get("calc").fn = slow_calc
    r = e.run("prices of a phone", mode="loop")
    assert r.ok
    second = calls(model, "loop")[1].messages
    said = second[-1].content
    assert second[-2].role == "tool" and said.startswith("The person added this while you were working:\n"
                                                         "«and in dollars too»\nTake it into account from here")
    assert said.endswith("The task as it stands now:\nprices of a phone\n\nAdded by the person while the task "
                         "ran:\n- and in dollars too")
    ops = e.runs.graph(r.run_id)["graph"]["ops"]
    assert [(o["kind"], o.get("name") or o.get("tool")) for o in ops][1:] == [("human", "the person added"),
                                                                              ("llm", "final answer")]
    assert events(e, r.run_id, "person.heard") == [{"n": [0], "text": "and in dollars too"}]
    checked = calls(model, "verify")[0].messages[-1].content
    assert "Added by the person while the task ran:\n- and in dollars too" in checked
    assert e.runs.get(r.run_id)["task"].endswith("- and in dollars too")
    assert e.steer(r.run_id, "too late") is None and not e.live  # a run that ended reads nothing more


def test_an_addition_that_comes_as_the_loop_answers_sends_it_on(make_engine) -> None:
    e, model = None, None

    def answering(_req):
        e.steer(next(iter(e.live)), "say it in one line")
        return "A long answer\nin two lines"

    e, model = make_engine({"loop": [answering, "A short answer"], "verify": VERIFIED}, AUTO)
    r = e.run("describe the phone", mode="loop")
    assert r.text() == "A short answer"
    last = calls(model, "loop")[1].messages
    assert last[-2].role == "assistant" and last[-2].content == "A long answer\nin two lines"
    assert "«say it in one line»" in last[-1].content


def test_an_addition_taken_back_unread_is_never_seen_and_one_read_is_set_aside(make_engine) -> None:
    search = {"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}}]}
    e, model = make_engine({"loop": [search, search, "done"], "verify": VERIFIED}, AUTO)
    calc, seen = e.tools.get("calc").fn, []

    def calc_twice(args, t):
        rid = t.ctx.run_id
        if not seen:
            seen.append(e.steer(rid, "also the weather"))
            assert e.unsay(rid, 0) == "withdrawn"  # nothing read it: as if never said
            seen.append(e.steer(rid, "in dollars"))
        elif len(seen) == 2:
            assert e.unsay(rid, 1) == "taken back"  # the loop read it: it is told to set it aside
            seen.append(True)
        return calc(args, t)

    e.tools.get("calc").fn = calc_twice
    r = e.run("prices of a phone", mode="loop")
    requests = [c.messages[-1].content for c in calls(model, "loop")]
    assert "also the weather" not in "\n".join(m.content for c in calls(model, "loop") for m in c.messages)
    assert requests[1].startswith("The person added this while you were working:\n«in dollars»")
    assert requests[2] == ("The person took back what they added before: «in dollars». It is a separate task for "
                           "later: set it aside and go on without it.")
    assert e.runs.get(r.run_id)["task"] == "prices of a phone"  # nothing stands: the task is as it was


def test_a_plan_is_repaired_keeping_the_steps_done_and_planning_the_rest_with_the_addition(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "name": "price", "tool": "calc", "args": {"expression": "6*7"}},
                      {"id": "s2", "kind": "llm", "name": "say in roubles", "prompt": "Say in roubles: {{s1}}",
                       "after": ["s1"]}], "output": "s2"}
    rest = {"steps": [{"id": "s3", "kind": "llm", "name": "say in dollars", "prompt": "Say in dollars: {{s1}}"}],
            "output": "s3"}
    e, model = make_engine({"plan": plan, "plan.revise": rest, "thought.cot": first_line, "verify": VERIFIED},
                           AUTO)
    calc = e.tools.get("calc").fn

    def calc_and_hear(args, t):
        e.steer(t.ctx.run_id, "in dollars, not roubles")
        return calc(args, t)

    e.tools.get("calc").fn = calc_and_hear
    r = e.run("the price of a phone", mode="plan")
    assert r.ok and r.text() == "Say in dollars: 42"
    ask = calls(model, "plan.revise")[0].messages[-1].content
    assert "While this plan ran, the person added:\n«in dollars, not roubles»" in ask
    assert "- s1 (tool) price: 42" in ask and "- s2" not in ask and "with ids from s2 on" in ask
    assert [c.messages[-1].content.split("\n")[0] for c in calls(model, "thought.cot")] == ["Say in dollars: 42"]
    realized = e.runs.graph(r.run_id)
    assert [o["id"] for o in realized["graph"]["ops"]] == ["s1", "s3"]
    assert realized["edits"][-1] == {"kind": "person", "said": ["in dollars, not roubles"], "after": ["s1"],
                                     "dropped": ["s2"], "added": ["s3"]}
    e2, _ = make_engine({"plan": plan, "plan.revise": {"steps": [{"id": "s2", "kind": "llm", "prompt":
                                                                  "Say in dollars: {{s1}}"}], "output": "s2"},
                         "thought.cot": first_line, "verify": VERIFIED}, AUTO)
    calc2 = e2.tools.get("calc").fn
    e2.tools.get("calc").fn = lambda args, t: (e2.steer(t.ctx.run_id, "in dollars"), calc2(args, t))[1]
    r2 = e2.run("the price of a phone", mode="plan")
    assert r2.text() == "Say in dollars: 42"  # the new step named as a dropped one gets an id of its own
    assert e2.runs.graph(r2.run_id)["edits"][-1]["added"] == ["r1_s2"]
    assert events(e, r.run_id, "plan.revised")[0]["dropped"] == [{"id": "s2", "name": "say in roubles"}]
    assert "- in dollars, not roubles" in calls(model, "verify")[0].messages[-1].content


def test_a_plan_with_nothing_left_to_start_is_not_planned_again(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "name": "price", "tool": "calc", "args": {"expression": "6*7"}}],
            "output": "s1"}
    e, model = make_engine({"plan": plan, "verify": VERIFIED}, AUTO)
    calc = e.tools.get("calc").fn
    e.tools.get("calc").fn = lambda args, t: (e.steer(t.ctx.run_id, "in dollars"), calc(args, t))[1]
    r = e.run("the price of a phone", mode="plan")
    assert r.ok and not calls(model, "plan.revise")
    assert e.runs.graph(r.run_id)["edits"][-1]["dropped"] == []
    assert "- in dollars" in calls(model, "verify")[0].messages[-1].content  # the check still reads it


def test_only_a_running_task_takes_an_addition_and_a_stopped_loop_can_go_on(make_engine) -> None:
    e, _ = make_engine({"loop": "done", "verify": VERIFIED}, AUTO)
    assert e.steer("run_nothing", "hello") is None and e.unsay("run_nothing", 0) == ""
    r = e.run("say done", mode="loop")
    assert r.ok and not e.resumable(r.run_id)  # finished: nothing to go on with
    e.runs.set(r.run_id, status="failed")
    assert e.resumable(r.run_id)
