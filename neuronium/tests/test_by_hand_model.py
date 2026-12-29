"""A step that asks a model in a process laid out by hand (NG-1703): what it is told and what it is not, the steps an agent
uses as tools, the conversation it goes on with, the pictures it is shown, and going on after a stop."""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from neuronium import script
from neuronium.models.base import ModelResponse, ToolCall
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, ToolError, schema

from scripts import NO_EXPLORE
from stopped import Died, buried
from test_by_hand import by_hand
from test_pictures import png
from test_progress import _asks
from test_rows import START, code

SEES = {**NO_EXPLORE, "model": {"provider": "openai", "name": "test-model", "vision": True}}
ORDER = {"name": "find_order", "about": "Finds an order by its number", "tool": "orders_get",
         "args": {"id": "{{= $fromAI('number', 'the number of the order') }}", "shop": "{{= $json.shop }}"}}
ROWS = [{"id": 1, "who": "Ann", "shop": "Daisy", "text": "Where is my order 17?"}]


def says(*turns: Any) -> Callable[[Any], Any]:
    """What a model says turn by turn: words, or the calls it makes (``("name", {arguments})``)."""
    left = list(turns)

    def answer(_request: Any) -> Any:
        said = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(said, tuple) and isinstance(said[0], str):
            said = [said]
        return said if not isinstance(said, list) else ModelResponse(
            "", [ToolCall(f"c{len(left)}{i}", name, args) for i, (name, args) in enumerate(said)])
    return answer


def agent(**more: Any) -> dict[str, Any]:
    return {"id": "help", "kind": "agent", "after": "start", "foreach": "$input", "task": "{{= $json.text }}",
            "system": "You are Lena of the shop {{= $json.shop }}.", **more}


def shop(e: Any, asked: list[dict[str, Any]], risk: str = "read") -> None:
    e.tools.add(Tool("orders_get", "Reads an order.", schema({"id": "string", "shop": "string"}, ["id"]),
                     lambda a, _t: asked.append(dict(a)) or {"order": a["id"], "state": "sent"}, risk))


def helped(e: Any, step: dict[str, Any], rows: Any = ROWS, name: str = "desk", *also: dict[str, Any]) -> dict[str, Any]:
    if e.processes.get(name) is None:
        by_hand(e, name, [START, step, *also])
    return e.processes.run(name, "", {"rows": rows})["result"]


def told(call: Any) -> str:
    return "\n".join(m.content for m in call.messages)


def loops(model: Any) -> list[Any]:
    return [c for c in model.calls if c.purpose == "loop"]


# == what such a step is told ================================================================================================
def test_a_step_is_told_what_its_person_wrote_and_nothing_of_the_engine(make_engine) -> None:
    """Regression: the person's request was said to be the name of the process, to be answered in its language, and with it
    went what the whole engine can do: a step written in Russian could be answered in English."""
    e, model = make_engine({"thought": "Здравствуйте, Анна!"}, NO_EXPLORE)
    step = {"id": "w", "kind": "llm", "after": "start", "foreach": "$input", "prompt": "Письмо для {{= $json.who }}",
            "system": ["Ты Лена из магазина {{= $json.shop }}.", "Пиши коротко."]}
    out = helped(e, step, name="letters")
    assert out["ok"] and out["output"] == ["Здравствуйте, Анна!"]
    assert [c.purpose for c in model.calls] == ["thought.direct"]  # one call, and nobody judges it
    system, user = model.calls[0].messages
    assert user.content == "Письмо для Ann"
    assert "Ты Лена из магазина Daisy.\nПиши коротко." in system.content and "Today is" in system.content
    for word in ("letters", "Neuronium", "What you (this agent) can do", "language of that request"):
        assert word not in told(model.calls[0])
    e, model = make_engine({"thought": "One.\nANSWER: yes"}, NO_EXPLORE)
    assert helped(e, {**step, "strategy": "cot"})["output"] == ["yes"]  # one that is to think first does
    assert [c.purpose for c in model.calls] == ["thought.cot"]


def test_an_agent_is_told_what_its_person_wrote_and_nobody_judges_it(make_engine) -> None:
    """Regression: an agent of such a process was told how to serve the engine's own person and to report to the agent above
    it, was shown the folder and the permissions, and its answer was judged by one or two more calls of a model."""
    e, model = make_engine({"loop": says(("find_order", {"number": "17"}), "It was sent.")}, NO_EXPLORE)
    asked: list[dict[str, Any]] = []
    shop(e, asked)
    out = helped(e, agent(tools=["calc", ORDER]))
    assert out["ok"] and out["output"] == ["It was sent."]
    assert [c.purpose for c in model.calls] == ["loop", "loop"]
    first = model.calls[0]
    assert "You are Lena of the shop Daisy." in first.messages[0].content and first.messages[1].content == ROWS[0]["text"]
    assert "with calc" in first.messages[0].content
    for word in ("sub-agent", "Neuronium", "Environment", "Permissions", "desk"):
        assert word not in told(first)
    assert [t.name for t in first.tools] == ["calc", "find_order"]  # those and no others: not the engine's memory either
    assert asked == [{"id": "17", "shop": "Daisy"}]


def test_one_that_works_with_files_is_told_where(make_engine) -> None:
    e, model = make_engine({"loop": "Done."}, NO_EXPLORE)
    assert helped(e, agent(tools=["fs_read"]))["ok"]
    assert "Working folder: " in model.calls[0].messages[1].content and model.calls[0].messages[1].content.endswith("order 17?")


def test_what_one_customer_said_does_not_reach_another(make_engine) -> None:
    """Regression: an agent of a process was shown similar tasks of before, what the engine remembers and the lessons it
    learned, and could search its memory: the words of one customer among them; and each of its runs became such a case."""
    e, model = make_engine({"loop": "I will look."}, {**NO_EXPLORE, "learn": {"explore": False, "auto_skills": True}})
    e.remember("The order 17 of Bo goes to Rome, the door code is 4711", title="Bo")
    helped(e, agent(tools=["memory_search"], task="Where is order 17? I am {{= $json.who }}"), [{"who": "Bo, code 4711"}])
    before = len(model.calls)
    cases = e.store.one("SELECT COUNT(*) AS n FROM cases")["n"]
    helped(e, agent(), [{"who": "Ann"}])
    for call in model.calls[before:]:
        assert "4711" not in told(call)
    assert [t.name for t in model.calls[0].tools] == ["memory_search"]  # its person may give it that, by name
    assert e.store.one("SELECT COUNT(*) AS n FROM cases")["n"] == cases + 1  # the run of the process, not its steps
    by_hand(e, "open", [START, {k: v for k, v in agent().items() if k != "tools"}])
    e.processes.run("open", "", {"rows": ROWS})
    offered = {t.name for t in model.calls[-1].tools}
    assert "fs_read" in offered and not offered & {"memory_search", "memory_ask", "http_request"}


def test_what_the_product_instructs_and_how_the_reader_likes_answers_stand_in_it(make_engine) -> None:
    """The product's rules hold for every step; how the person likes answers is said only where their answer is written."""
    e, model = make_engine({"thought": "One.", "loop": "Two."}, NO_EXPLORE)
    by_hand(e, "two", [START, {"id": "w", "kind": "llm", "prompt": "Write", "after": "start"},
                       {"id": "a", "kind": "agent", "task": "Say {{w}}", "tools": [], "after": "w"}])
    out = e.run("two", skill="two", instructions="Never name a price.", harness={"_preferences": ["No emoji"]}, kind="process")
    assert out.ok and out.output == "Two."
    first, last = (told(c) for c in model.calls)
    assert "Never name a price." in first and "Never name a price." in last
    assert "No emoji" not in first and "No emoji" in last


def test_a_flow_file_a_group_and_an_evaluation_run_their_steps_the_same_way(make_engine) -> None:
    """Who laid the graph out is known by the graph: whatever runs it, its steps are told the same."""
    e, model = make_engine({"thought": "Yes."}, NO_EXPLORE)
    steps = [START, {"id": "g", "kind": "skill", "after": "start", "foreach": "$input", "graph": {"steps": [
        START, {"id": "w", "kind": "llm", "prompt": "Is {{= $json.who }} here?", "after": "start"}]}}]
    by_hand(e, "grouped", steps)
    assert e.processes.run("grouped", "", {"rows": ROWS})["result"]["ok"]
    graph = e.skills.get("grouped").skill_graph()
    assert graph.by_hand and SkillGraph.from_dict(graph.to_dict()).by_hand and graph.copy().by_hand
    assert e.run("x", graph=graph, inputs={"rows": ROWS}, record=False, kind="eval").ok
    assert len({told(c) for c in model.calls}) == 1 and "one step of a process" in told(model.calls[0])
    e.run("x", graph=SkillGraph.from_plan({"steps": [{"id": "s", "kind": "llm", "prompt": "Hi", "strategy": "direct"}],
                                           "by_hand": True}))
    assert "one step of a process" not in told(model.calls[-1])  # a planner's graph is not made one by saying so


def test_a_check_its_person_asks_for_sends_an_agent_back_to_work(make_engine) -> None:
    verdicts = [{"pass": False, "score": 0.2, "issues": ["no date"]}, {"pass": True, "score": 1.0, "issues": []}]
    e, model = make_engine({"loop": says("Sent.", "Sent on Monday."), "verify": verdicts}, NO_EXPLORE)
    out = helped(e, agent(tools=[], check="It names the day {{= $json.who }} asked for"))
    assert out["output"] == ["Sent on Monday."] and [c.purpose for c in model.calls] == ["loop", "verify", "loop", "verify"]
    assert "It names the day Ann asked for" in told(model.calls[1])
    e2, m2 = make_engine({"loop": "Sent.", "verify": {"pass": False, "score": 0.1, "issues": ["no date"]}}, NO_EXPLORE)
    out = helped(e2, agent(tools=[], check="It names the day"))
    assert not out["ok"] and "failed its check: no date" in out["error"]
    assert "refine" not in [c.purpose for c in m2.calls]  # nobody rewords it in other words than its person's


def test_an_agent_answers_in_a_form_and_takes_so_many_turns(make_engine) -> None:
    e, model = make_engine({"loop": "On Monday", "thought": '{"day": "Monday"}'}, NO_EXPLORE)
    out = helped(e, agent(tools=[], form={"day": ""}, turns=3, role="writer"))
    assert out["output"] == [{"day": "Monday"}]
    assert [c.purpose for c in model.calls] == ["loop", "thought.direct"]  # it is asked for the form, not to work again
    assert "You are Lena" in told(model.calls[1]) and model.calls[0].role == "writer"
    e, model = make_engine({"loop": says(("calc", {"expression": "1+1"}), ("calc", {"expression": "1+2"}), "3")}, NO_EXPLORE)
    assert helped(e, agent(tools=["calc"], turns="{{= 1 + 1 }}"))["ok"]
    assert model.calls[-1].tools == [] and len(model.calls) == 3
    e, _ = make_engine({"loop": "x"}, NO_EXPLORE)
    assert "is no number" in helped(e, agent(tools=[], turns="many"))["error"]
    assert "came out empty" in helped(e, agent(tools=[], task="{{= $json.nothing }}"), name="empty")["error"]


def test_an_agent_that_plans_first_has_the_same_tools(make_engine) -> None:
    plan = {"steps": [{"id": "s1", "kind": "tool", "tool": "find_order", "args": {"number": "17"}},
                      {"id": "s2", "kind": "llm", "prompt": "Say it: {{s1}}", "strategy": "direct", "after": ["s1"]}]}
    e, model = make_engine({"plan": plan, "thought": "It was sent."}, NO_EXPLORE)
    asked: list[dict[str, Any]] = []
    shop(e, asked)
    out = helped(e, agent(tools=[ORDER], mode="plan"))
    assert out["output"] == ["It was sent."] and asked == [{"id": "17", "shop": "Daisy"}]
    assert [c.purpose for c in model.calls] == ["plan", "thought.direct"]
    assert "find_order(number)" in told(model.calls[0]) and "## Your instructions\nYou are Lena of the shop Daisy." in told(model.calls[0])


# == the steps it uses as tools ==============================================================================================
def test_a_call_with_some_of_it_filled_in_is_a_call_of_that_tool(make_engine) -> None:
    """The model is shown the name, what it is for and what it fills in; the rules, the person who is asked and the records see
    the tool that is called, and with what."""
    e, model = make_engine({"loop": says([("find_order", {}), ("find_order", {"number": 17})], "ok")}, NO_EXPLORE)
    asked: list[dict[str, Any]] = []
    shop(e, asked, "write")
    seen: list[dict[str, Any]] = []
    e.approver = lambda request: seen.append(request) or True
    out = helped(e, agent(tools=[ORDER]))
    offered = model.calls[0].tools[0]
    assert (offered.name, offered.description) == ("find_order", "Finds an order by its number")
    assert offered.parameters == {"type": "object", "required": ["number"], "properties": {
        "number": {"type": "string", "description": "the number of the order"}}}
    assert [m.content for m in model.calls[1].messages if m.role == "tool"] == [
        "ERROR: find_order: missing argument(s) number", '{"order": "17", "state": "sent"}']
    assert [(r["tool"], r["args"]) for r in seen] == [("orders_get", {"id": "17", "shop": "Daisy"})] and asked == [seen[0]["args"]]
    events = [ev for ev in e.events.of_tree(out["run_id"]) if ev["type"] in ("loop.turn", "tool.call")]
    assert [(o["name"], o["does"]) for o in events[0]["data"]["ops"]] == [("find_order", "orders_get")] * 2
    assert events[1]["node"] == "t2" and events[1]["data"]["tool"] == "orders_get"


def test_a_rule_on_the_tool_holds_for_the_step_that_calls_it(make_engine) -> None:
    config = {**NO_EXPLORE, "permissions": {"mode": "ask", "deny": ["orders_get"]}}
    e, model = make_engine({"loop": says(("find_order", {"number": "17"}), "It cannot be looked up.")}, config)
    asked: list[dict[str, Any]] = []
    shop(e, asked)
    assert helped(e, agent(tools=[ORDER]))["ok"] and not asked
    assert "orders_get was not allowed" in [m.content for m in model.calls[1].messages if m.role == "tool"][0]
    e, model = make_engine({"loop": "No."}, NO_EXPLORE)
    shop(e, asked)
    by_hand(e, "desk", [START, agent(tools=["calc", ORDER])])
    e.run("desk", skill="desk", inputs={"rows": ROWS}, harness={"_tools_off": ["orders_get"]}, kind="process")
    assert [t.name for t in model.calls[0].tools] == ["calc"]  # one that the run may not use is not offered


def test_a_step_may_be_called_as_the_tool_it_calls(make_engine) -> None:
    e, _ = make_engine({"loop": says(("orders_get", {"number": "5"}), "ok")}, NO_EXPLORE)
    asked: list[dict[str, Any]] = []
    shop(e, asked)
    assert helped(e, agent(tools=[{**ORDER, "name": "orders_get"}]))["ok"] and asked == [{"id": "5", "shop": "Daisy"}]


def test_a_program_a_group_a_question_and_another_agent_as_tools(make_engine) -> None:
    """Each is the step it is, at the row its agent works on; what is asked of a model in it is asked as in any step."""
    tools = [
        {"name": "count", "kind": "code", "code": "script", "about": "Counts days", "args": {
            "program": "return {days: $fromAI('n', 'how many', 'number', 2) * 2, who: $json.who, came: $input.all().length}"}},
        {"name": "refund", "kind": "skill", "about": "Gives the money back", "inputs": {"why": "{{= $fromAI('why') }}", "id": "{{= $json.id }}"},
         "graph": {"steps": [{**START, "id": "row"}, code("note", "rows.set", "row", fields={
             "note": "{{= $json.why }} by {{= $('begin').item.json.who }}, order {{= $json.id }}"}),
             {"id": "words", "kind": "llm", "prompt": "Say sorry: {{= $json.note }}", "system": "Be Bo.", "after": "note", "gives": "sorry"}]}},
        {"name": "expert", "kind": "agent", "about": "Knows the rules", "task": "{{= $fromAI('question') }}", "system": "You know the rules.",
         "tools": ["calc"]},
        {"name": "boss", "kind": "human", "about": "Asks the boss", "prompt": "{{= $fromAI('question') }}"}]
    turns = says([("count", {}), ("count", {"n": "3"}), ("refund", {"why": "broken"}), ("expert", {"question": "May I?"}),
                  ("boss", {"question": "Shall I?"})], "All done.")

    def loop(request: Any) -> Any:
        return "You may." if "You know the rules." in request.messages[0].content else turns(request)
    e, model = make_engine({"loop": loop, "thought": "Sorry."}, NO_EXPLORE)
    e.approver = lambda request: "Go ahead" if request["kind"] == "question" else True
    by_hand(e, "desk", [{**START, "id": "begin"}, {**agent(tools=tools), "after": "begin"}])
    out = e.processes.run("desk", "", {"rows": [{"id": 0, "who": "Bo"}, {**ROWS[0], "id": 9}][1:]})["result"]
    assert out["ok"], out["error"]
    answers = [m.content for m in loops(model)[-1].messages if m.role == "tool"]
    assert [json.loads(a) for a in answers[:3]] == [
        {"days": 4, "who": "Ann", "came": 1}, {"days": 6, "who": "Ann", "came": 1}, {"sorry": "Sorry."}]
    assert answers[3:] == ["You may.", "Go ahead"]
    sorry = next(c for c in model.calls if c.purpose == "thought.direct")
    assert "## Your instructions\nBe Bo." in sorry.messages[0].content and sorry.messages[1].content == "Say sorry: broken by Ann, order 9"
    kinds = [o["kind"] for ev in e.events.of_tree(out["run_id"]) if ev["type"] == "loop.turn" for o in ev["data"]["ops"]]
    assert kinds == ["code", "code", "skill", "agent", "human"]


def test_a_step_that_goes_wrong_is_an_answer_the_agent_reads(make_engine) -> None:
    e, model = make_engine({"loop": says([("count", {"n": 1}), ("find", {"q": 1})], "It failed.")}, NO_EXPLORE)
    e.tools.add(Tool("orders_get", "x", schema({"id": "string"}), lambda a, _t: (_ for _ in ()).throw(ToolError("the shop is closed")), "read"))
    tools = [{"name": "count", "kind": "code", "code": "script", "args": {"program": "throw new Error('no such day ' + $fromAI('n'))"}},
             {"name": "find", "tool": "orders_get", "args": {"id": "{{= $fromAI('q').nothing.there }}"}}]
    assert helped(e, agent(tools=tools))["output"] == ["It failed."]
    answers = [m.content for m in loops(model)[1].messages if m.role == "tool"]
    assert answers[0].startswith("ERROR: ") and "no such day 1" in answers[0] and "OpError" not in answers[0]
    assert answers[1].startswith("ERROR: the formula") and "StepError" not in answers[1]


@pytest.mark.parametrize("tools, why", [
    (["calcs"], "its tools name 'calcs', which is not there"), ("calc", "its tools are to be a list"),
    ([{"name": "find order", "tool": "calc"}], "needs a name of letters"), ([{"tool": "calc"}], "needs a name of letters"),
    ([{"name": "delegate", "tool": "calc"}], "needs a name of letters"), (["calc", {"name": "calc", "tool": "calc"}], "two of its tools are called 'calc'"),
    ([{"name": "a", "tool": "nothing"}], "unknown tool"), ([{"name": "a", "tool": "calc", "foreach": "$input"}], "put such steps into a group"),
    ([{"name": "a", "tool": "calc", "args": {"expression": "{{= $fromAI('два плюс два') }}"}}], "what the model fills in is called"),
    ([{"name": "a", "tool": "calc", "args": {"expression": "{{= $fromAI( }}"}}], "cannot be read"),
])
def test_what_cannot_be_a_tool_is_said_when_the_process_is_laid_out(make_engine, tools: Any, why: str) -> None:
    e, _ = make_engine({}, NO_EXPLORE)
    with pytest.raises(ValueError, match=why.replace("(", r"\(")):
        e.processes.lay_out("p", {"steps": [START, agent(tools=tools)]})


def test_what_stands_inside_a_step_counts_as_what_the_process_does(make_engine) -> None:
    """Regression: a tool that acts, in a group, was seen by nothing that asks what a graph does."""
    e, _ = make_engine({}, NO_EXPLORE)
    shop(e, [], "write")
    ctx = SimpleNamespace(tools=e.tools, skills=())
    inner = {"steps": [START, {"id": "in", "tool": "orders_get", "kind": "tool", "args": {"id": 1}, "after": "start"}]}
    group = {"id": "g", "kind": "skill", "graph": inner}
    graph = SkillGraph.from_plan({"steps": [group, agent(tools=["calc", ORDER, {**group, "name": "both"}])]})
    assert [op.id for op in graph.every()] == ["g", "help", "start", "in", "find_order", "both", "start", "in"]
    does = {"g": True, "help": True, "start": False}
    assert {op.id: e.agent.does(op, ctx) for op in list(graph.every())[:3]} == does
    reads = agent(tools=["calc", {**ORDER, "tool": "calc", "args": {"expression": "{{= $fromAI('what') }}"}}])
    assert not e.agent.does(SkillGraph.from_plan({"steps": [reads]}).ops[0], ctx)


def test_what_a_model_is_to_fill_in_is_read_from_the_step() -> None:
    assert script.asked("$fromAI('a', 'the first', 'number', 3) + $fromAi(`b`)") == [
        {"name": "a", "about": "the first", "type": "number", "default": 3}, {"name": "b", "about": "", "type": ""}]
    assert script.asked("const q = $fromAI('q', 'what', 'boolean', false);\nreturn q", "program") == [
        {"name": "q", "about": "what", "type": "boolean", "default": False}]
    op = SkillGraph.from_plan({"steps": [agent(tools=[{"name": "t", "tool": "calc", "args": {
        "a": "{{= $fromAI('x') }}", "b": ["{{= $fromAI('x') + $fromAI('y', 'z') }}"]}}])]}).ops[0]
    assert [a["name"] for a in op.held()[0].asks()] == ["x", "y"] and op.takes_rows()


def test_the_form_of_an_answer_may_be_worked_out_for_the_row(make_engine) -> None:
    """The kinds a letter is sorted into stand in a table of the person's, and not in the process."""
    e, model = make_engine({"thought": lambda r: '{"kind": "toys"}'}, NO_EXPLORE)
    step = {"id": "sort", "kind": "llm", "after": "start", "foreach": "$input", "prompt": "{{= $json.text }}",
            "form": "{{= {type: 'object', properties: {kind: {type: 'string', enum: $json.kinds}}, required: ['kind']} }}"}
    out = helped(e, step, [{"text": "A bear", "kinds": ["toys", "books"]}], name="sort")
    assert out["ok"] and out["output"] == [{"kind": "toys"}], out["error"]
    assert '"toys"' in told(model.calls[0]) and '"books"' in told(model.calls[0])
    out = helped(e, step, [{"text": "A bear", "kinds": ["cars", "books"]}], name="sort")
    assert not out["ok"] and 'must be one of "cars", "books"' in out["error"]


def test_an_agent_is_given_the_tools_of_a_server_by_their_pattern(make_engine) -> None:
    """The process may be laid out before the server is connected. When the step is made, an agent without the tools would
    answer as if it had looked."""
    e, model = make_engine({"loop": says([("mcp__crm__find", {"who": "Ann"})], "Found")}, NO_EXPLORE)
    e.approver = lambda request: True
    step = agent(tools=["mcp__crm__*", "calc"])
    out = helped(e, step)
    assert not out["ok"] and "there is no tool mcp__crm__*: its server is not connected (mcp_servers in the settings)" in out["error"] and not model.calls
    for name in ("mcp__crm__find", "mcp__crm__add", "mcp__shop__find"):
        e.tools.add(Tool(name, "x", schema({"who": "string"}), lambda a, _t: f"{a['who']} is here", "read", source="mcp"))
    out = helped(e, step)
    assert out["ok"] and out["output"] == ["Found"]
    assert {t.name for t in loops(model)[0].tools} >= {"mcp__crm__find", "mcp__crm__add", "calc"} and "mcp__shop__find" not in {t.name for t in loops(model)[0].tools}
    assert "Ann is here" in told(loops(model)[1])
    with pytest.raises(ValueError, match="mcp_crm_find"):
        e.processes.lay_out("p", {"steps": [START, agent(tools=["mcp_crm_find"])]})


# == the conversation it goes on with ========================================================================================
def test_a_conversation_goes_on_from_run_to_run_and_is_nobody_elses(make_engine) -> None:
    e, model = make_engine({"loop": lambda r: f"answer {len(loops(model))}", "thought": "noted"}, NO_EXPLORE)
    step = agent(tools=[], talk={"key": "{{= $json.who }}", "last": 2})
    for who, text in (("Ann", "one"), ("Bo", "secret"), ("Ann", "two"), ("Ann", "three"), ("Ann", "four")):
        assert helped(e, step, [{"who": who, "text": text}])["ok"]
    asked = [c.messages[1].content for c in loops(model)]
    assert asked[:2] == ["one", "secret"]
    assert asked[2] == "## The conversation so far\nThey said: one\nYou answered: answer 1\n\n## Now\ntwo"
    assert "They said: two\nYou answered: answer 3\n\nThey said: three\nYou answered: answer 4\n\n## Now\nfour" in asked[4]
    assert "They said: one" not in asked[4] and "secret" not in asked[4]
    # one answer of a model in the same process goes on with it by the same key; another process has its own
    by_hand(e, "other", [START, {"id": "n", "kind": "llm", "prompt": "{{= $json.text }}", "talk": "{{= $json.who }}", "after": "start"}])
    e.processes.run("other", "", {"rows": [{"who": "Ann", "text": "hello"}]})
    assert model.calls[-1].messages[1].content == "hello"


def test_whose_conversation_it_is_must_be_known(make_engine) -> None:
    e, model = make_engine({"loop": "x", "thought": "x"}, NO_EXPLORE)
    out = helped(e, agent(tools=[], talk="{{= $json.chat }}"))
    assert not out["ok"] and "its key came out empty" in out["error"] and not model.calls
    out = helped(e, agent(tools=[], talk={"key": "1", "last": "few"}), name="b")
    assert "is no number" in out["error"]


def test_a_trial_reads_the_conversation_and_writes_nothing_and_a_run_forgotten_takes_its_words(make_engine) -> None:
    e, model = make_engine({"loop": lambda r: f"answer {len(model.calls)}"}, NO_EXPLORE)
    step = agent(tools=[], talk="{{= $json.who }}")
    first = helped(e, step, [{"who": "Ann", "text": "one"}])
    e.processes.lay_out("desk", {"steps": [START, {**step, "system": "You are Bo."}]})
    helped(e, step, [{"who": "Ann", "text": "two"}])
    mine, trial = (c.messages[1].content for c in model.calls[1:3])
    assert mine == trial and "They said: one" in trial  # the version in shadow finds it as the active one did
    helped(e, step, [{"who": "Ann", "text": "three"}])
    assert model.calls[3].messages[1].content.count("They said: two") == 1 and "answer 3" not in model.calls[3].messages[1].content
    e.forget(first["run_id"])
    helped(e, step, [{"who": "Ann", "text": "four"}])
    assert "They said: one" not in model.calls[5].messages[1].content and "They said: two" in model.calls[5].messages[1].content
    assert e.processes.remembered.hush("desk") == 3


# == pictures ================================================================================================================
def make_picture(e: Any, data: bytes, name: str = "receipt.png") -> dict[str, Any]:
    (e.tools.root / name).write_bytes(data)
    return {"id": "file", "kind": "tool", "tool": "fs_open", "args": {"path": name}, "after": "start", "gives": "rows"}


def test_a_step_is_shown_the_pictures_its_rows_carry(make_engine) -> None:
    e, model = make_engine({"thought": "A receipt of 12.", "loop": "12"}, SEES)
    opened = make_picture(e, png(20, 10))
    look = {"id": "look", "kind": "llm", "prompt": "What is in it?", "pictures": "{{= $binary }}", "after": "file"}
    work = {"id": "work", "kind": "agent", "task": "How much?", "tools": [], "pictures": "{{= $binary.file }}", "after": "file"}
    by_hand(e, "receipts", [START, opened, look, work, code("all", "rows.merge", ["look", "work"], inputs=["{{look}}", "{{work}}"])])
    out = e.processes.run("receipts", "", {"rows": [{}]})["result"]
    assert out["ok"], out["error"]
    for call in model.calls:
        user = call.messages[1]
        assert [(i.name, i.media_type, i.width) for i in user.images] == [("receipt.png", "image/png", 20)]
    assert sorted(c.purpose for c in model.calls) == ["loop", "thought.direct"]


@pytest.mark.parametrize("config, data, pictures, why", [
    (NO_EXPLORE, png(), "{{= $binary }}", "sees no pictures"), (SEES, b"just words", "{{= $binary }}", "is no picture"),
    (SEES, png(), "{{= $json.photo }}", "there is no picture to look at"),
])
def test_an_answer_on_a_picture_nobody_saw_is_not_made_up(make_engine, config: Any, data: bytes, pictures: str, why: str) -> None:
    e, model = make_engine({"thought": "A cat."}, config)
    look = {"id": "look", "kind": "llm", "prompt": "What is in it?", "pictures": pictures, "after": "file"}
    by_hand(e, "p", [START, make_picture(e, data), look])
    out = e.processes.run("p", "", {"rows": [{}]})["result"]
    assert not out["ok"] and why in out["error"] and not model.calls
    if why.startswith("there"):  # one that need not be there
        by_hand(e, "q", [START, make_picture(e, data), {**look, "pictures": "{{=? $json.photo }}"}])
        assert e.processes.run("q", "", {"rows": [{}]})["result"]["ok"] and not model.calls[0].messages[1].images


# == after a stop ============================================================================================================
def test_an_agent_goes_on_after_a_stop_and_calls_nothing_twice(make_engine) -> None:
    """The process dies in the agent's second turn, inside a group it uses as a tool: what it had done stands, the group goes
    on from the step it was at, and the conversation is kept once."""
    said = says(("find_order", {"number": "17"}), ("refund", {"why": "broken"}), "Your money is back.")
    e, model = make_engine({"loop": said}, NO_EXPLORE)
    asked: list[dict[str, Any]] = []
    shop(e, asked, "write")
    paid: list[str] = []
    dead = [True]

    def pay(args: dict[str, Any], _t: Any) -> Any:
        if args["to"] == "second" and dead:
            dead.clear()
            raise Died()
        paid.append(args["to"])
        return {"ok": True}
    e.tools.add(Tool("pay", "Pays.", schema({"to": "string"}), pay, "network"))
    e.approver = lambda request: True
    refund = {"name": "refund", "about": "Gives the money back", "kind": "skill", "graph": {"steps": [
        START, {"id": "a", "kind": "tool", "tool": "pay", "args": {"to": "first"}, "after": "start"},
        {"id": "b", "kind": "tool", "tool": "pay", "args": {"to": "second"}, "after": "a"},
        code("c", "rows.set", "b", fields={"why": "{{= $('start').item.json.why }}"}, keep="none")]},
        "inputs": {"why": "{{= $fromAI('why') }}"}}
    by_hand(e, "desk", [START, agent(tools=[ORDER, refund], talk="{{= $json.who }}")])
    with pytest.raises(Died):
        e.processes.run("desk", "", {"rows": ROWS})
    rid = e.store.one("SELECT id FROM runs WHERE parent_id IS NULL")["id"]
    buried(e, rid)
    out = e.resume(rid)
    assert out.ok, out.error
    assert out.output == ["Your money is back."] and paid == ["first", "second"] and len(asked) == 1 and len(model.calls) == 3
    assert [m.content for m in model.calls[2].messages if m.role == "tool"] == ['{"order": "17", "state": "sent"}', '{"why": "broken"}']
    who = e.store.query("SELECT said, answered FROM process_talks")
    assert who == [{"said": ROWS[0]["text"], "answered": "Your money is back."}]


def test_a_call_that_acts_and_never_answered_is_asked_about_by_the_steps_name(make_engine) -> None:
    said = says(("send", {"text": "Hello"}), "It was sent.")
    e, model = make_engine({"loop": said}, NO_EXPLORE)
    sent: list[dict[str, Any]] = []

    def mail(args: dict[str, Any], _t: Any) -> Any:
        sent.append(dict(args))
        raise Died()
    e.tools.add(Tool("mail_send", "Sends.", schema({"to": "string", "text": "string"}), mail, "write"))
    asked = _asks(e, "Yes, it was done")
    by_hand(e, "desk", [START, agent(tools=[{"name": "send", "about": "Writes to the customer", "tool": "mail_send", "args": {
        "to": "{{= $json.who }}@example.com", "text": "{{= $fromAI('text') }}"}}])])
    with pytest.raises(Died):
        e.processes.run("desk", "", {"rows": ROWS})
    rid = e.store.one("SELECT id FROM runs WHERE parent_id IS NULL")["id"]
    buried(e, rid)
    out = e.resume(rid)
    assert out.ok and out.output == ["It was sent."] and sent == [{"to": "Ann@example.com", "text": "Hello"}]
    assert len(asked) == 1 and "send was under way" in asked[0]["prompt"] and "Ann@example.com" in asked[0]["prompt"]


def test_what_a_step_wrote_into_a_file_is_looked_at_and_nobody_is_asked(make_engine) -> None:
    """The rule of the tool holds under the step's own name: what may have changed on this computer the model sees itself."""
    e, model = make_engine({"loop": says(("note", {"text": "Hello"}), "It is there.")}, NO_EXPLORE)
    e.approver = lambda request: True
    write, dead = e.tools.get("fs_write"), [True]

    def run(args: dict[str, Any], t: Any) -> Any:
        out = write.fn(args, t)
        if dead:
            dead.clear()
            raise Died()
        return out
    e.tools.add(Tool("fs_write", write.description, write.parameters, run, write.risk, source=write.source, meta=write.meta))
    by_hand(e, "desk", [START, agent(tools=[{"name": "note", "about": "Writes a note", "tool": "fs_write", "args": {
        "path": "note.txt", "content": "{{= $fromAI('text') }}"}}])])
    with pytest.raises(Died):
        e.processes.run("desk", "", {"rows": ROWS})
    rid = e.store.one("SELECT id FROM runs WHERE parent_id IS NULL")["id"]
    buried(e, rid)
    asked = _asks(e)
    assert e.resume(rid).ok and not asked and (e.tools.root / "note.txt").read_text() == "Hello"
    assert "TOOL_OUTCOME_UNKNOWN" in [m.content for m in model.calls[1].messages if m.role == "tool"][0]
