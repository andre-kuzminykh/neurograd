"""Long work: plans made in parts, answers cut off at the output limit, results too big for the next step."""
from __future__ import annotations

from neuronium import prompts
from neuronium.models.base import ModelResponse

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


def test_a_plan_that_fell_back_to_one_step_says_so(make_engine) -> None:
    """Regression: when the planner's plan was invalid twice the task ran as one step and the result did not
    say so — only the live trace showed a warning."""
    bad = {"steps": [{"id": "s1", "kind": "tool", "tool": "no_such_tool"}]}
    e, model = make_engine({"plan": bad, "thought.cot": first_line, **DONE}, NO_EXPLORE)
    r = e.run("do the thing")
    assert r.ok and len(_calls(model, "plan")) == 2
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
