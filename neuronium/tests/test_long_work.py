"""Long work: plans made in parts, answers cut off at the output limit, results too big for the next step, a tool
loop that runs until its budget, a long context given with the task."""
from __future__ import annotations

import time

from neuronium import prompts
from neuronium.models.base import ModelResponse
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE, first_line  # noqa: E402

DONE = {"verify": {"pass": True, "score": 0.9, "issues": []},
        "distill": {"name": "long-work", "description": "work done in parts", "doc": "Plan, run, go on."}}


def _calls(model, purpose: str):
    return [c for c in model.calls if c.purpose == purpose]


def test_a_long_task_is_planned_in_parts_and_each_part_reads_what_came_before(make_engine) -> None:
    part1 = {"steps": [{"id": "s1", "kind": "llm", "name": "outline", "prompt": "Outline: {{task}}"},
                       {"id": "s2", "kind": "llm", "name": "chapter one", "prompt": "Write chapter one of {{s1}}"}],
             "output": "s2", "more": True, "remaining": "chapter two, then the summary"}
    part2 = {"steps": [{"id": "s3", "kind": "llm", "name": "chapter two", "prompt": "Write chapter two after {{s2}}"},
                       {"id": "s4", "kind": "llm", "name": "summary", "prompt": "Summarise {{s1}} and {{s3}}"}],
             "output": "s4", "more": False}
    e, model = make_engine({"plan": part1, "plan.extend": part2, "thought.cot": first_line, **DONE}, NO_EXPLORE)
    r = e.run("a short book about graphs")
    assert r.ok and r.text().startswith("Summarise Outline: a short book about graphs")
    assert r.notes == ["the task was planned in 2 parts as it ran"]
    [ext] = _calls(model, "plan.extend")
    system, user = ext.messages[0].content, ext.messages[-1].content
    assert system == _calls(model, "plan")[0].messages[0].content  # the planner's own prompt: a cache serves it
    assert "this is part 2" in user and "ids from s3 on" in user
    assert "- s2 (llm) chapter one: Write chapter one of Outline: a short book about graphs" in user
    assert "chapter two, then the summary" in user  # what the planner said was left
    real = e.runs.graph(r.run_id)
    assert [o["id"] for o in real["graph"]["ops"]] == ["s1", "s2", "s3", "s4"] and "more" not in real["graph"]
    assert {("s1", "s4"), ("s2", "s3")} <= {(x["src"], x["dst"]) for x in real["graph"]["edges"]}


def test_the_next_part_sees_a_short_result_whole_and_a_long_one_shortened(make_engine) -> None:
    """Regression (Business Bench pilot): every step's preview was cut at 600 characters, so the planner saw a
    1,151-character email cut off mid-sentence and could not plan from it. Results share a third of the context:
    the short ones whole, the long ones what is left."""
    email = "Hi, please post the payroll entry. " + "Net pay is owed under the plan. " * 34 + "Thanks, Grace"
    register = "employee,gross,net\n" + "Ann,1000.00,800.00\n" * 2000
    part1 = {"steps": [{"id": "s1", "kind": "tool", "name": "read the email", "tool": "email", "args": {}},
                       {"id": "s2", "kind": "tool", "name": "read the register", "tool": "register", "args": {}}],
             "output": "s2", "more": True, "remaining": "post the entry"}
    part2 = {"steps": [{"id": "s3", "kind": "tool", "tool": "email", "args": {}}], "output": "s3", "more": False}
    e, model = make_engine({"plan": part1, "plan.extend": part2, **DONE}, NO_EXPLORE)
    e.tools.add(Tool("email", "Read the email.", schema({}), lambda args, _ctx: email, "read"))
    e.tools.add(Tool("register", "Read the register.", schema({}), lambda args, _ctx: register, "read"))
    r = e.run("post the payroll entry", mode="plan")
    assert r.ok
    user = _calls(model, "plan.extend")[0].messages[-1].content
    assert len(email) > 1100 and f"- s1 (tool) read the email: {email}\n" in user  # whole
    line = next(x for x in user.splitlines() if x.startswith("- s2 (tool) read the register: "))
    shown = len(line) - len("- s2 (tool) read the register: ")
    assert line.endswith("…") and 7900 <= len(email) + shown <= 8000  # what the email left of 8,000 characters
    assert "a long result is shortened" in user


def test_a_plan_with_too_many_steps_is_asked_again_in_parts(make_engine) -> None:
    """Regression: a plan longer than ``max_ops`` was sent back once as invalid and then dropped — the task ran as
    one step. The planner is asked to plan it in parts, and the run goes on part by part."""
    long = {"steps": [{"id": f"s{i}", "kind": "llm", "prompt": f"step {i}"} for i in range(1, 15)]}
    short = {"steps": [{"id": "s1", "kind": "llm", "prompt": "step 1"}], "more": True, "remaining": "steps 2-14"}
    rest = {"steps": [{"id": "s2", "kind": "llm", "prompt": "after {{s1}}"}], "more": False}
    e, model = make_engine({"plan": [long, short], "plan.extend": rest, "thought.cot": first_line, **DONE},
                           NO_EXPLORE)
    r = e.run("a task of fourteen steps")
    assert r.ok and r.text() == "after step 1"
    retry = _calls(model, "plan")[1].messages[-1].content
    assert "14 steps in one answer; the limit is 12: plan at most 12 steps now" in retry


def test_a_plan_cut_off_at_the_output_limit_is_asked_again_larger_then_in_parts(make_engine) -> None:
    """Regression: a plan cut off at the output limit was half a JSON document — it failed to parse, then
    failed again, and the task silently ran as one step."""
    cut = ModelResponse(text='{"steps": [{"id": "s1", "kind": "llm", "prompt": "a very long', finish="length")
    short = {"steps": [{"id": "s1", "kind": "llm", "prompt": "first half"}], "more": True, "remaining": "the rest"}
    rest = {"steps": [{"id": "s2", "kind": "llm", "prompt": "{{s1}}, second half"}], "more": False}
    e, model = make_engine({"plan": [cut, cut, short], "plan.extend": rest, "thought.cot": first_line, **DONE},
                           NO_EXPLORE)
    r = e.run("a task whose plan is long")
    assert r.ok and r.text() == "first half, second half"
    plans = _calls(model, "plan")
    assert len(plans) == 3 and plans[1].max_tokens == 4096  # asked once more with twice the limit
    assert "the plan was cut off at the output limit: plan at most 6 steps now" in plans[2].messages[-1].content
    kinds = [ev["type"] for ev in e.events.of_run(r.run_id)]
    assert "output.retried" in kinds and "output.truncated" in kinds and "plan.invalid" not in kinds
    assert "1 answer for plan stopped at the output limit even after asking for more; raise max_tokens for the " \
           "planner role" in r.notes


def test_a_text_answer_cut_off_at_the_output_limit_is_continued(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"}]}
    first = ModelResponse(text="ANSWER: the first half,", finish="length")
    second = ModelResponse(text=" and the second half.", finish="stop")
    e, model = make_engine({"plan": plan, "thought.cot": [first, second], **DONE}, NO_EXPLORE)
    r = e.run("write it all")
    assert r.ok and r.text() == "the first half, and the second half."
    follow = _calls(model, "thought.cot")[1].messages
    assert (follow[-2].role, follow[-2].content) == ("assistant", "ANSWER: the first half,")
    assert follow[-1].content == prompts.CONTINUE
    assert [ev["type"] for ev in e.events.of_run(r.run_id, ("output.continued",))] == ["output.continued"]
    assert r.notes == []  # it came back whole


def test_an_answer_still_cut_off_is_reported_not_passed_on_as_whole(make_engine) -> None:
    """Regression: an answer that stopped at the output limit was passed to the next step and to the person
    as if it were whole; nothing in the result said so."""
    plan = {"steps": [{"id": "s1", "kind": "llm", "prompt": "{{task}}"}]}
    cut = ModelResponse(text="ANSWER: and on", finish="length")
    e, model = make_engine({"plan": plan, "thought.cot": cut, **DONE}, NO_EXPLORE)
    r = e.run("write forever")
    assert len(_calls(model, "thought.cot")) == 3  # the answer and two continuations, then it stops asking
    assert "1 answer for thought.cot stopped at the output limit even after asking for more; raise max_tokens " \
           "for the worker role" in r.notes


def test_a_plan_that_fell_back_says_so(make_engine) -> None:
    """Regression: when the planner's plan was invalid twice the task ran as one step and the result did not
    say so — only the live trace showed a warning.
    Regression: that one step had no tools, and "find everything about" a company was answered with a company made
    up. A run that may use tools goes to the tool loop instead; one with none runs the one step."""
    bad = {"steps": [{"id": "s1", "kind": "tool", "tool": "no_such_tool"}]}
    e, model = make_engine({"plan": bad, "thought.cot": first_line, "loop": "done in the loop", **DONE}, NO_EXPLORE)
    r = e.run("do the thing")
    assert r.ok and len(_calls(model, "plan")) == 2 and r.mode == "loop" and r.text() == "done in the loop"
    assert r.notes == ["the planner's plan was not usable twice (s1: unknown tool 'no_such_tool'); the task ran "
                       "in the tool loop instead"]
    e, model = make_engine({"plan": bad, "thought.cot": first_line, **DONE}, NO_EXPLORE)
    r = e.run("do the thing", harness={"_tools": []})  # no tools for this run: one step answers
    assert r.ok and r.mode == "plan" and "loop" not in model.purposes()
    assert r.notes == ["the planner's plan was not usable twice (s1: unknown tool 'no_such_tool'); the task ran "
                       "as one step instead"]


def test_a_next_part_that_cannot_be_planned_fails_the_run_and_says_why(make_engine) -> None:
    part1 = {"steps": [{"id": "s1", "kind": "llm", "prompt": "first"}], "more": True, "remaining": "the rest"}
    bad = {"steps": [{"id": "s2", "kind": "tool", "tool": "no_such_tool"}], "more": False}
    e, model = make_engine({"plan": part1, "plan.extend": bad, "thought.cot": first_line, **DONE}, NO_EXPLORE)
    r = e.run("a long job")
    assert not r.ok and r.error == "the plan was not finished after 1 part; still to do: the rest"
    assert len(_calls(model, "plan.extend")) == 2  # one corrective retry, as for the first plan
    assert r.notes == ["part 2 of the plan could not be planned (s2: unknown tool 'no_such_tool'); the run "
                       "stopped there"]


def test_the_trace_shows_each_part_and_why_a_plan_stopped(make_engine) -> None:
    import io

    from neuronium.cli import Printer, Style

    def trace(responses: dict) -> list[str]:
        e, _ = make_engine({**responses, "thought.cot": first_line, **DONE}, NO_EXPLORE)
        seen: list[dict] = []
        e.events.listeners.append(seen.append)
        e.run("a long job")
        buf = io.StringIO()
        p = Printer(buf, style=Style(buf, color=False))
        for ev in seen:
            p(ev)
        return [line.strip() for line in buf.getvalue().splitlines()]

    part1 = {"steps": [{"id": "s1", "kind": "llm", "prompt": "first"}], "more": True, "remaining": "the rest"}
    part2 = {"steps": [{"id": "s2", "kind": "llm", "prompt": "then {{s1}}"}], "more": False}
    lines = trace({"plan": part1, "plan.extend": part2})
    assert any(line.endswith("plan part 2: +1 op(s) · last part") for line in lines), lines
    bad = {"steps": [{"id": "s2", "kind": "tool", "tool": "no_such_tool"}], "more": False}
    lines = trace({"plan": part1, "plan.extend": bad})
    assert any("part 2 of the plan invalid: " in line for line in lines), lines
    assert any(line.endswith("part 2 of the plan not planned: no next part was planned") for line in lines), lines
    assert any(line.endswith("plan not finished after 1 part: still to do: the rest") for line in lines), lines


def test_a_huge_step_result_is_shortened_before_the_next_step_reads_it_but_never_in_tool_args(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "llm", "prompt": "produce"},
                      {"id": "s2", "kind": "llm", "prompt": "Summarise: {{s1}}"},
                      {"id": "s3", "kind": "code", "code": "text.split", "args": {"text": "{{s1}}", "sep": "END"}},
                      {"id": "s4", "kind": "llm", "prompt": "{{s2}} / {{s3.0}}"}], "output": "s4"}
    huge = "ANSWER: " + "x" * 300 + "END"
    e, model = make_engine({"plan": plan, "thought.cot": [huge, first_line], **DONE},
                           {**NO_EXPLORE, "harness": {"input_chars": 100}})
    r = e.run("make something big")
    assert r.ok
    read = _calls(model, "thought.cot")[1].messages[-1].content
    assert "[203 characters cut]" in read and "xxEND" in read  # the head and the tail are kept
    states = e.runs.graph(r.run_id)["states"]
    assert states["s3"]["status"] == "done"
    assert len(e.runs.graph(r.run_id)["states"]["s3"]["output"]) > 300  # a tool's argument is data: never cut
    assert r.notes == ["inputs were shortened to 100 characters (head and tail kept): s2 read {{s1}} "
                       "(303 characters)"]


def test_the_tool_loop_continues_a_final_answer_cut_off_at_the_limit(make_engine) -> None:
    first = ModelResponse(text="The answer starts", finish="length")
    second = ModelResponse(text=" and ends.", finish="stop")
    e, model = make_engine({"loop": [first, second], **DONE}, NO_EXPLORE)
    r = e.run("look it up", mode="loop")
    assert r.ok and r.text() == "The answer starts and ends."
    assert _calls(model, "loop")[1].messages[-1].content == prompts.CONTINUE


# == the tool loop: no turn cap of its own, the budget stops it with room to answer ==========================

ANSWER_NOW = "Give the best final answer now"


def _reads(answer: str, call=lambda n: {"name": "fs_read", "arguments": {"path": f"f{n}.txt"}}):
    """A tool loop that makes ``call(n)`` on its n-th turn until it is asked to answer, and then answers."""
    turns = iter(range(1, 10_000))
    return lambda req: answer if ANSWER_NOW in req.messages[-1].content else {"tool_calls": [call(next(turns))]}


def _stop(e, run_id: str) -> dict:
    """Why and after how many turns the run's tool loop stopped."""
    [ev] = e.events.of_run(run_id, ("loop.turn_limit",))
    return {k: ev["data"][k] for k in ("turns", "reason")}


def test_the_tool_loop_goes_past_twelve_turns_until_the_work_is_done(make_engine) -> None:
    """Regression: the tool loop stopped at twelve turns whatever budget was left — a task that needed fifteen
    reads was answered at the turn limit with three files unread."""
    reads = [{"tool_calls": [{"name": "fs_read", "arguments": {"path": f"f{i}.txt"}}]} for i in range(1, 16)]
    e, model = make_engine({"loop": [*reads, "All fifteen parts read."], **DONE}, NO_EXPLORE)
    for i in range(1, 16):
        (e.workspace.project_root / f"f{i}.txt").write_text(f"part {i}")
    r = e.run("Read the fifteen parts", mode="loop")
    assert r.ok and r.text() == "All fifteen parts read." and not r.notes
    assert len(_calls(model, "loop")) == 16 and not e.events.of_run(r.run_id, ("loop.turn_limit",))
    assert [o["kind"] for o in e.runs.graph(r.run_id)["graph"]["ops"]].count("tool") == 15


def test_a_tool_loop_that_spends_the_tool_budget_answers_from_what_it_has(make_engine) -> None:
    """Regression: a loop that reached the run's operation budget raised in the middle of a call, and the run
    failed with no answer after all that work. The loop stops before the turn it has no room for and answers,
    saying what is unfinished; the note says why it stopped."""
    e, model = make_engine({"loop": _reads("Parts 1-4 read; the rest is unfinished."), **DONE}, NO_EXPLORE)
    r = e.run("Read every part", mode="loop", harness={"max_total_ops": 4})
    assert r.ok and r.text() == "Parts 1-4 read; the rest is unfinished."
    assert _stop(e, r.run_id) == {"turns": 4, "reason": "ops"}
    assert r.notes == ["the tool loop stopped after 4 turns: the tool-call budget was spent; its answer says what "
                       "is unfinished"]
    last = _calls(model, "loop")[-1]
    assert last.messages[-1].content.startswith("The run's budget of tool calls is spent.") and not last.tools


def test_a_tool_call_the_budget_has_no_room_for_is_refused_in_words(make_engine) -> None:
    """Calls made in one turn past the operation budget are refused one by one, as results the model reads; the
    run is not failed by them."""
    both = {"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}},
                           {"name": "fs_read", "arguments": {"path": "b.txt"}}]}
    e, model = make_engine({"loop": [both, "Read a; b was not read."], **DONE}, NO_EXPLORE)
    (e.workspace.project_root / "a.txt").write_text("alpha")
    (e.workspace.project_root / "b.txt").write_text("beta")
    r = e.run("Read a and b", mode="loop", harness={"max_total_ops": 1})
    assert r.ok and r.text() == "Read a; b was not read." and _stop(e, r.run_id)["reason"] == "ops"
    results = [m.content for m in _calls(model, "loop")[-1].messages if m.role == "tool"]
    assert sorted(results) == ["ERROR: the run's budget of tool calls is spent; this call was not made", "alpha"]


def test_the_last_place_of_a_budget_goes_to_the_call_that_was_named_first(make_engine, monkeypatch) -> None:
    """Regression: calls that read run side by side, and which of them got the last place was up to the threads: the
    model could be told that the first file was not read, and be given the second."""
    both = {"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}}, {"name": "fs_list", "arguments": {"path": "."}}]}
    e, model = make_engine({"loop": [both, "Read a."], **DONE}, NO_EXPLORE)
    (e.workspace.project_root / "a.txt").write_text("alpha")
    asked = e.agent.blocked
    monkeypatch.setattr(e.agent, "blocked", lambda name, ctx: (time.sleep(0.1) if name == "fs_read" else None) or asked(name, ctx))
    assert e.run("Read a", mode="loop", harness={"max_total_ops": 1}).ok
    first, second = [m.content for m in _calls(model, "loop")[-1].messages if m.role == "tool"]
    assert first == "alpha" and "budget of tool calls is spent" in second


def test_a_tool_loop_that_only_repeats_one_call_is_stopped_and_answers(make_engine) -> None:
    """With no turn cap a loop repeating one call would spend the whole budget: once a call repeats a third time
    it is nudged, and on its third such turn it is asked for its answer."""
    same = _reads("The notes say hello.", lambda n: {"name": "fs_read", "arguments": {"path": "notes.txt"}})
    e, model = make_engine({"loop": same, **DONE}, NO_EXPLORE)
    (e.workspace.project_root / "notes.txt").write_text("hello")
    r = e.run("What do my notes say?", mode="loop")
    assert r.ok and r.text() == "The notes say hello."
    assert len(e.events.of_run(r.run_id, ("loop.stuck",))) == 3
    assert _stop(e, r.run_id) == {"turns": 5, "reason": "stuck"}
    assert r.notes == ["the tool loop stopped after 5 turns: it kept repeating the same call; its answer says what "
                       "is unfinished"]


def test_reading_a_file_again_after_changing_it_is_not_a_repeat(make_engine) -> None:
    """Regression: the loop counted a call's every use in the run, so "read, write, read the same file again" was
    taken for a loop on its third read and the agent was told to stop repeating itself; three identical calls in
    one batch were too. Only the same call made turn after turn, with no other call between, is a repeat."""
    def call(n: int) -> dict:
        if n > 6:
            return {"name": "fs_read", "arguments": {"path": "a.txt", "offset": n}}
        return ({"name": "fs_read", "arguments": {"path": "a.txt"}} if n % 2 else
                {"name": "fs_write", "arguments": {"path": "a.txt", "content": f"v{n}"}})
    script = _reads("Done.", call)
    batch = {"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}}] * 3}
    e, model = make_engine({"loop": [batch] + [script] * 50, **DONE}, NO_EXPLORE)
    (e.workspace.project_root / "a.txt").write_text("v0")
    r = e.run("Edit a.txt in steps", mode="loop", harness={"max_turns": 8})
    assert r.ok and e.events.of_run(r.run_id, ("loop.stuck",)) == []
    assert not any("repeating a call" in m.content for c in _calls(model, "loop") for m in c.messages
                   if m.role == "user")


def test_max_turns_still_caps_the_tool_loop_when_set(make_engine) -> None:
    e, model = make_engine({"loop": _reads("Two parts read; the rest is unfinished."), **DONE}, NO_EXPLORE)
    r = e.run("Read every part", mode="loop", harness={"max_turns": 2})
    assert r.ok and r.text() == "Two parts read; the rest is unfinished."
    assert _stop(e, r.run_id) == {"turns": 2, "reason": "turns"}
    assert _calls(model, "loop")[-1].messages[-1].content.startswith("The turn limit is reached.")


def test_the_tool_loop_keeps_model_calls_for_its_answer_and_the_check(make_engine) -> None:
    """The loop stops while ``RESERVE_CALLS`` model calls are left, so the answer and the check after it are made
    — not refused by the budget the loop spent."""
    e, model = make_engine({"loop": _reads("What was read so far."), **DONE}, NO_EXPLORE)
    r = e.run("Read every part", mode="loop", harness={"max_llm_calls": 8})
    assert r.ok and r.text() == "What was read so far." and _stop(e, r.run_id)["reason"] == "llm_calls"
    assert "verify" in model.purposes()


# == the context given with a task: its start and its most recent end are kept ===============================

def test_the_context_given_with_a_task_keeps_its_most_recent_end(make_engine) -> None:
    """Regression: ``run(context=…)`` kept the first 12,000 characters of the context, so a conversation given with
    the task lost its latest turns — the very ones the agent had to answer."""
    talk = ("POLICY: refunds go to the original card.\n" + "".join(f"turn {i}: earlier talk\n" for i in range(1500))
            + "LATEST: the customer asks to cancel order W123.")
    e, model = make_engine({"loop": "Order W123 is cancelled.", **DONE}, NO_EXPLORE)
    r = e.run("Answer the customer's latest message", mode="loop", context=talk)
    assert r.ok and len(talk) > 30_000 and not r.notes
    first = _calls(model, "loop")[0].messages[1].content
    assert "POLICY: refunds" in first and "LATEST: the customer asks to cancel order W123.\n" in first
    assert first.endswith("Task:\nAnswer the customer's latest message")  # the context leads, the task closes
    assert "characters cut" not in first


def test_a_context_over_its_budget_loses_its_middle_and_says_so(make_engine) -> None:
    talk = "POLICY-START " + "x" * 10_000 + " LATEST-END"
    e, model = make_engine({"loop": "Done.", **DONE}, NO_EXPLORE)
    r = e.run("Answer the latest message", mode="loop", context=talk, harness={"context_tokens": 2000})
    first = _calls(model, "loop")[0].messages[1].content
    assert "POLICY-START" in first and "LATEST-END" in first and "characters cut" in first
    assert r.notes == [f"the context given with the task had {len(talk)} characters; its middle was cut to fit "
                       "4000 (the start and the most recent end kept)"]


# == which tools the loop is shown ==========================================================================

def test_a_small_tool_set_is_shown_whole_even_to_a_short_message(make_engine) -> None:
    """Regression: the loop was shown the twelve tools whose words best matched the message; "yes, go ahead"
    matches none, so a domain of fifteen tools lost three to the ranking — the one the next step needed among
    them. A registry of up to ``tool_show_all`` tools is shown whole; a larger one keeps the ranked ``tool_top_k``."""
    e, model = make_engine({"loop": "Done.", **DONE}, NO_EXPLORE)
    domain = ("book_flight", "cancel_reservation", "update_baggage", "refund_order", "change_seat")
    for name in domain[: 24 - len(e.tools.offered())]:  # the registry holds tool_show_all (24) tools, a domain's among them
        e.tools.add(Tool(name, f"{name.replace('_', ' ')} for a customer", schema({"id": "string"}),
                         lambda args, ctx: "ok"))
    assert "book_flight" in e.tools.names()

    def shown() -> set[str]:
        return {t.name for t in _calls(model, "loop")[-1].tools if t.name not in ("delegate", "steps") and "__" not in t.name}

    e.run("yes, go ahead", mode="loop")
    assert shown() == {t.name for t in e.tools.offered()} and len(shown()) == 24
    e.run("yes, go ahead", mode="loop", harness={"tool_show_all": 0})
    assert len(shown()) == 12

