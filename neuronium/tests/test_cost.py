"""What a task costs: a model and parameters per role, a prompt whose stable part comes first (a provider
caches it), context that carries only what the task names, and the fast path that answers a simple task in one
call and hands the rest to the planner."""
from __future__ import annotations

import json
import re
from pathlib import Path

from neuronium import prompts
from neuronium.agent.loop import (ELIDE_BATCH, ELIDE_FROM_TOKENS, ELIDE_KEEP, ELIDE_LEAST, KEEP_RECENT_TOOL_RESULTS,
                                  TokenMeter, ToolLoop)
from neuronium.agent.recursive import escalates
from neuronium.models.anthropic import AnthropicModel
from neuronium.models.anthropic import parse_response as anthropic_response
from neuronium.models.base import Message, ModelRequest, ModelResponse, ToolCall, ToolSpec, Usage
from neuronium.models.openai_compat import parse_response as openai_response
from neuronium.models.router import Router, build_model
from neuronium.skills.ir import SkillGraph
from neuronium.workspace import DEFAULT_CONFIG

from scripts import LIST_SCRIPT, NO_EXPLORE, first_line

VERIFIED = {"pass": True, "score": 0.9, "issues": []}
FAST = {"harness": {"fast_path": True}, **NO_EXPLORE}
SCHEMA = {"type": "object", "properties": {}}
DEMO = Path(__file__).resolve().parents[1] / "examples" / "records-demo.jsonl"


def events(e, run_id: str, kind: str) -> list[dict]:
    return [{k: v for k, v in ev["data"].items() if k != "depth"} for ev in e.events.of_run(run_id)
            if ev["type"] == kind]


def with_records(e) -> None:
    e.set_schema("demo")
    e.records.load([json.loads(line) for line in DEMO.read_text(encoding="utf-8").splitlines() if line.strip()])


# -- a model and parameters per role -------------------------------------------------------------------------------
def test_a_roles_parameters_reach_its_requests(make_engine) -> None:
    roles = {"planner": {"temperature": 0.3, "max_tokens": 700, "top_p": 0.9, "seed": 7, "stop": ["END"]},
             "critic": {"reasoning_effort": "low", "extra": {"metadata": {"tier": "cheap"}}}}
    e, model = make_engine(LIST_SCRIPT, {"roles": roles, **NO_EXPLORE})
    e.run("apples, pears, plums")
    plan = next(c for c in model.calls if c.purpose == "plan")
    assert (plan.role, plan.temperature, plan.max_tokens, plan.top_p, plan.seed, plan.stop) == \
        ("planner", 0.3, 700, 0.9, 7, ["END"])
    verify = next(c for c in model.calls if c.purpose == "verify")
    assert verify.role == "critic" and verify.reasoning_effort == "low"
    assert verify.extra == {"metadata": {"tier": "cheap"}}
    assert verify.temperature is None and verify.max_tokens == 2048  # unset: the model section's, or none
    worker = next(c for c in model.calls if c.purpose == "thought.cot")
    assert worker.role == "worker" and worker.temperature is None and worker.seed is None


def test_a_temperature_the_code_gives_wins_over_the_roles(make_engine) -> None:
    e, model = make_engine({"*": "ok"}, {"roles": {"worker": {"temperature": 0.1, "seed": 3}}})
    ctx = e.open_run("sample twice", record=False)
    ctx.call("thought.generate", system="s", user="u", temperature=0.7)  # self-consistency samples at 0.7
    ctx.call("thought.generate", system="s", user="u")
    e.close_run(ctx, "ok")
    first, second = model.calls[-2:]
    assert (first.temperature, first.seed) == (0.7, 3) and (second.temperature, second.seed) == (0.1, 3)


def test_an_openai_payload_follows_its_models_config() -> None:
    request = ModelRequest([Message("user", "hi")], temperature=0.5, top_p=0.8, seed=1, stop=["X"],
                           reasoning_effort="high", extra={"metadata": {"a": 1}})
    reasoning = build_model({"provider": "openai", "name": "r", "temperature": None, "max_tokens": 900,
                             "token_param": "max_completion_tokens"}, lambda k: "")
    body = reasoning.payload(request)
    assert "temperature" not in body and "top_p" not in body  # null: the model takes no sampling parameters
    assert body["max_completion_tokens"] == 900 and "max_tokens" not in body
    assert (body["seed"], body["stop"], body["reasoning_effort"], body["metadata"]) == (1, ["X"], "high", {"a": 1})
    plain = build_model({"provider": "openai", "name": "m"}, lambda k: "").payload(ModelRequest([Message("user", "x")]))
    assert plain["temperature"] == 0.0 and plain["max_tokens"] == 2048  # absent: the deterministic default


def test_anthropic_sends_no_temperature_unless_its_config_sets_one() -> None:
    """Regression: the Anthropic adapter always sent ``temperature`` (0.0 by default), which current Claude
    models reject with a 400; ``top_p`` likewise."""
    request = ModelRequest([Message("system", "rules"), Message("user", "hi")], temperature=0.7, top_p=0.9)
    body = AnthropicModel("strong-model", "k").payload(request)
    assert "temperature" not in body and "top_p" not in body
    older = build_model({"provider": "anthropic", "name": "claude-old", "temperature": 0.2}, lambda k: "key")
    assert older.payload(ModelRequest([Message("user", "hi")]))["temperature"] == 0.2
    assert older.payload(request)["temperature"] == 0.7 and older.payload(request)["top_p"] == 0.9


def test_a_role_on_another_provider_inherits_nothing_from_the_model_section() -> None:
    """Regression: a role's section was laid over the model section whatever its provider, so a Claude planner
    beside a local OpenAI-compatible worker posted to the worker's base_url with the worker's key variable (and,
    with parameters per role, would have sent the worker's temperature too)."""
    config = {"model": {"provider": "vllm", "name": "small", "base_url": "http://gpu:8000/v1",
                        "api_key_env": "LOCAL_KEY", "temperature": 0.3, "token_param": "max_completion_tokens"},
              "roles": {"planner": {"provider": "anthropic", "name": "strong-model"}, "critic": {"name": "small-critic"}}}
    keys = {"LOCAL_KEY": "local", "ANTHROPIC_API_KEY": "anthropic"}
    router = Router(config, lambda k: keys.get(k, ""))
    planner = router.for_role("planner")
    assert isinstance(planner, AnthropicModel) and planner.base_url == "https://api.anthropic.com/v1"
    assert planner.api_key == "anthropic" and planner.temperature is None and router.params("planner") == {}
    critic = router.for_role("critic")  # the same provider: the rest is inherited
    assert critic.name == "small-critic" and critic.base_url == "http://gpu:8000/v1"
    assert critic.token_param == "max_completion_tokens" and router.params("critic") == {"temperature": 0.3}


def test_a_purpose_can_have_a_model_of_its_own() -> None:
    """A ``roles`` entry named after a purpose serves that purpose alone, over its role's: the check before an
    action on a reasoning model, the rest of the critic's work on the default."""
    config = {"model": {"provider": "openai", "name": "small", "api_key_env": "K"},
              "roles": {"guard": {"name": "judge", "temperature": None, "token_param": "max_completion_tokens",
                                  "reasoning_effort": "low"}}}
    router = Router(config, lambda k: "key")
    assert (router.role_for("guard"), router.role_for("verify"), router.role_for("plan")) == \
        ("guard", "critic", "planner")
    judge = router.for_purpose("guard")
    assert judge.name == "judge" and judge.temperature is None and judge.token_param == "max_completion_tokens"
    assert router.params("guard") == {"temperature": None, "reasoning_effort": "low"}
    assert router.for_purpose("verify").name == "small" and router.params("critic") == {}


def test_describe_shows_each_roles_model_and_parameters_but_no_key() -> None:
    config = {"model": {"provider": "openai", "name": "cheap", "api_key_env": "MY_KEY"},
              "roles": {"planner": {"provider": "anthropic", "name": "strong", "reasoning_effort": "high",
                                    "cache": {"ttl": "1h"}},
                        "worker": {"temperature": 0.2, "max_tokens": 400}}}
    described = Router(config, lambda k: "secret-value").describe()
    assert described["role_models"] == {
        "planner": {"provider": "anthropic", "name": "strong", "reasoning_effort": "high", "cache": {"ttl": "1h"}},
        "worker": {"provider": "openai", "name": "cheap", "temperature": 0.2, "max_tokens": 400}}
    assert "secret-value" not in str(described) and "MY_KEY" not in str(described)


def test_a_calls_event_names_its_role_and_what_the_prompt_cache_served(make_engine) -> None:
    served = ModelResponse(text="ok", model="m", usage=Usage(1200, 30, cached_tokens=1000, cache_write_tokens=0))
    e, _ = make_engine({"*": served})
    ctx = e.open_run("one call", record=False)
    ctx.call("verify", system="s", user="u")
    e.close_run(ctx, "ok")
    result = events(e, ctx.run_id, "llm.result")[-1]
    assert (result["role"], result["input"], result["output"], result["cached"], result["cache_write"]) == \
        ("critic", 1200, 30, 1000, 0)
    assert events(e, ctx.run_id, "llm.call")[-1]["role"] == "critic"


def test_a_calls_event_shows_the_parameters_it_was_sent_with(make_engine) -> None:
    e, _ = make_engine({"*": "ok"}, {"roles": {"critic": {"temperature": 0.0, "seed": 7}}})
    ctx = e.open_run("two calls", record=False)
    ctx.call("verify", system="s", user="u")
    ctx.call("thought.generate", system="s", user="u", temperature=0.7)
    e.close_run(ctx, "ok")
    critic, worker = events(e, ctx.run_id, "llm.call")[-2:]
    assert critic["params"] == {"temperature": 0.0, "seed": 7, "max_tokens": 2048}
    assert worker["params"] == {"temperature": 0.7, "max_tokens": 2048}


# -- the stable part of a prompt comes first --------------------------------------------------------------------------
def test_the_planners_system_prompt_is_the_same_for_every_task(make_engine) -> None:
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears, plums")
    e.run("Write a haiku about rivers")
    plans = [c for c in model.calls if c.purpose == "plan"]
    assert len(plans) == 2
    system = plans[0].messages[0].content
    assert plans[1].messages[0].content == system and "## Available code ops" in system
    assert "apples" not in system and "Available tools" not in system  # what varies is in the user turn
    for call, task in zip(plans, ("apples, pears, plums", "Write a haiku about rivers")):
        user = call.messages[1].content
        assert user.startswith("Recursion depth: 0 of 1.") and user.endswith(f"Task:\n{task}")
        tools = re.findall(r"^- ([\w-]+)\(", user.split("## Available tools\n", 1)[1], re.M)
        assert tools and tools == sorted(tools)  # the same set gives the same bytes


def test_the_loops_system_prompt_carries_no_task_and_its_tools_come_in_name_order(make_engine) -> None:
    e, model = make_engine({"loop": "Done.", "verify": VERIFIED}, NO_EXPLORE)
    e.run("What do my notes say?", mode="loop")
    e.run("Count the files in the project", mode="loop")
    first, second = [c for c in model.calls if c.purpose == "loop"]
    assert first.messages[0].content == second.messages[0].content
    assert "notes" not in first.messages[0].content and first.messages[1].content.endswith("Task:\nWhat do my notes say?")
    names = [t.name for t in first.tools]
    cut = names.index("delegate")
    assert names[:cut] == sorted(names[:cut]) and cut > 1


def test_the_runs_of_a_conversation_share_its_context_as_their_prefix(make_engine) -> None:
    """Regression: the loop's first turn put the task before the context, so each turn of a τ²-bench conversation
    broke the cached prefix just before the policy (53% of the prompt tokens cached, against 91% for τ²'s own
    agent on the same model)."""
    e, model = make_engine({"loop": "Done.", "verify": VERIFIED}, NO_EXPLORE)
    policy = "## The policy\nRefunds go to the original card. " + "Rule. " * 200
    earlier = policy + "\n\n## The conversation so far\ncustomer: hi\nagent: Hello, how can I help?"
    e.run("The customer's latest message: cancel order W123", mode="loop", context=earlier)
    e.run("The customer's latest message: yes, go ahead", mode="loop",
          context=earlier + "\ncustomer: cancel order W123\nagent: Shall I cancel W123?")
    first, second = [c.messages[1].content for c in model.calls if c.purpose == "loop"]
    shared = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))
    assert shared >= len(earlier)  # the whole context the two runs have in common, the policy first
    assert first.endswith("Task:\nThe customer's latest message: cancel order W123")


def test_anthropic_marks_the_stable_prefix_and_a_conversations_latest_turn() -> None:
    tools = [ToolSpec("a_tool", "A", SCHEMA), ToolSpec("b_tool", "B", SCHEMA)]
    one_off = ModelRequest([Message("system", "rules"), Message("user", "task")], tools=tools)
    body = AnthropicModel("c", "k").payload(one_off)
    assert body["system"] == [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}]
    assert str(body).count("cache_control") == 1  # a one-off request's unique tail is not written to the cache
    turns = one_off.messages + [Message("assistant", "", [ToolCall("c1", "a_tool", {})]),
                                Message("tool", "result", tool_call_id="c1")]
    body = AnthropicModel("c", "k").payload(ModelRequest(turns, tools=tools))
    assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert str(body).count("cache_control") == 2  # the system prompt, and the latest turn for the next one
    hour = AnthropicModel("c", "k", cache={"ttl": "1h"}).payload(one_off)
    assert hour["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in str(AnthropicModel("c", "k", cache=False).payload(ModelRequest(turns, tools=tools)))
    bare = AnthropicModel("c", "k").payload(ModelRequest([Message("user", "task")], tools=tools))
    assert bare["tools"][-1]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in bare["tools"][0]


def test_both_providers_report_what_the_prompt_cache_served() -> None:
    openai = openai_response({"choices": [{"message": {"content": "hi"}}],
                              "usage": {"prompt_tokens": 2000, "completion_tokens": 10,
                                        "prompt_tokens_details": {"cached_tokens": 1536}}}, "m")
    assert (openai.usage.input_tokens, openai.usage.cached_tokens, openai.usage.total) == (2000, 1536, 2010)
    claude = anthropic_response({"content": [{"type": "text", "text": "hi"}],
                                 "usage": {"input_tokens": 50, "cache_read_input_tokens": 1800,
                                           "cache_creation_input_tokens": 200, "output_tokens": 12}}, "m")
    # Anthropic's input_tokens is only the uncached rest: the prompt is the sum of the three
    assert (claude.usage.input_tokens, claude.usage.cached_tokens, claude.usage.cache_write_tokens,
            claude.usage.output_tokens) == (2050, 1800, 200, 12)


def test_the_loop_shortens_old_tool_outputs_in_batches_once_the_transcript_nears_its_limit() -> None:
    def transcript(n: int, chars: int = 8000) -> list[Message]:
        msgs = [Message("system", "rules"), Message("user", "task")]
        for i in range(n):
            msgs += [Message("assistant", "", [ToolCall(f"c{i}", "fs_read", {})]),
                     Message("tool", "x" * chars + str(i), tool_call_id=f"c{i}")]
        return msgs

    def elided(msgs: list[Message]) -> int:
        return sum(m.content.endswith("[elided]") for m in msgs)

    loop, size = ToolLoop(None), lambda msgs: TokenMeter().count(msgs)
    many = transcript(KEEP_RECENT_TOOL_RESULTS + ELIDE_BATCH)
    assert not loop._elide(many, size(many) * 2) and elided(many) == 0  # half full: what was read stays whole (NG-1212)
    near = int(size(many) / 0.8)
    waiting = transcript(KEEP_RECENT_TOOL_RESULTS + ELIDE_BATCH - 1)
    assert not loop._elide(waiting, near) and elided(waiting) == 0  # three wait: a rewrite costs the cached prefix
    assert loop._elide(many, near) and elided(many) == ELIDE_BATCH
    kept = many[3].content  # its head and its tail, a sixth of the limit
    assert near // 6 <= len(kept) <= near // 6 + 60 and kept.startswith("xxx") and "0\n[elided]" in kept
    over = transcript(KEEP_RECENT_TOOL_RESULTS + 1)
    assert loop._elide(over, 100) and elided(over) == 1  # over the limit: at once, and to the least
    assert ELIDE_LEAST <= len(over[3].content) <= ELIDE_LEAST + 60
    # a window of a million tokens is no reason to send it all at every turn, and a result keeps 5,000 at the most
    long = transcript(KEEP_RECENT_TOOL_RESULTS + ELIDE_BATCH, chars=4 * ELIDE_FROM_TOKENS // KEEP_RECENT_TOOL_RESULTS)
    assert loop._elide(long, 1_000_000) and ELIDE_KEEP <= len(long[3].content) <= ELIDE_KEEP + 60


# -- context carries what the task names --------------------------------------------------------------------------
def test_the_planner_sees_the_schema_only_of_the_record_types_a_task_names(make_engine) -> None:
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    with_records(e)
    e.run("apples, pears, plums")
    e.run("Which invoices are overdue?")
    plain, invoices = [c.messages[1].content for c in model.calls if c.purpose == "plan"]
    assert "The task names none of them" in plain and "INVOICE" in plain and "amount*:number" not in plain
    assert "- INVOICE [key number]: number*:string, amount*:number" in invoices
    assert "The task names none of them" not in invoices and "- EMPLOYEE" not in invoices


# -- the fast path ----------------------------------------------------------------------------------------------
def test_the_fast_path_is_on_by_default() -> None:
    assert DEFAULT_CONFIG["harness"]["fast_path"] is True


def test_a_simple_task_is_answered_in_one_call_and_still_checked(make_engine) -> None:
    e, model = make_engine({"direct": "Six sevens.\nANSWER: 42", "verify": VERIFIED}, FAST)
    e.skills.add("haiku-writer", SkillGraph.single("Write a haiku about {{task}}"),
                 description="Write a haiku about a topic")
    r = e.run("What is 6 times 7?")
    assert r.ok and r.mode == "direct" and r.text() == "42" and r.score == 0.9 and r.created_skill is None
    assert model.purposes() == ["direct", "verify"]
    assert events(e, r.run_id, "fast.answered") == [{"chars": 2}] and not events(e, r.run_id, "plan")
    direct = model.calls[0]
    assert direct.role == "worker" and "You are the RESPONDER" in direct.messages[0].content
    assert "Known skills" not in direct.messages[1].content  # it can call nothing: the skill listing stays out
    assert direct.messages[1].content.endswith("Task:\nWhat is 6 times 7?")


def test_the_responder_hands_a_task_it_cannot_do_to_the_planner(make_engine) -> None:
    e, model = make_engine({**LIST_SCRIPT, "direct": "NEEDS_PLAN"}, FAST)
    r = e.run("apples, pears, plums")
    assert r.ok and r.mode == "plan" and r.created_skill == "describe-list"
    assert model.purposes()[:2] == ["direct", "plan"]
    assert events(e, r.run_id, "fast.escalated") == [{"reason": "needs_plan"}]


def test_a_fast_answer_that_fails_its_check_is_planned_after_all(make_engine) -> None:
    failed = {"pass": False, "score": 0.2, "issues": ["it lists nothing"]}
    e, model = make_engine({**LIST_SCRIPT, "direct": "ANSWER: a fruit bowl", "refine": "still a fruit bowl",
                            "verify": [failed, failed, VERIFIED]}, FAST)
    r = e.run("apples, pears, plums")
    assert r.ok and r.mode == "plan" and r.score == 0.9 and "Describe: apples" in r.text()
    assert model.purposes()[:5] == ["direct", "verify", "refine", "verify", "plan"]
    assert events(e, r.run_id, "fast.escalated") == [{"reason": "failed_check", "score": 0.2}]
    assert [d["mode"] for d in events(e, r.run_id, "solve.mode")] == ["direct", "plan"]
    assert e.runs.graph(r.run_id)["graph"]["ops"][0]["name"] == "split"  # the plan's graph is the one kept


def test_a_fast_answer_that_it_has_no_access_is_planned_after_all(make_engine) -> None:
    """Regression: asked for today's weather in Telegram, with web search set up, the responder answered "Sorry, I
    have no access to current weather information" and the run ended there, the planner and its search never asked.
    The responder is now told the agent's tools and that anything current is a lookup, and an answer that it has no
    access goes to the planner whatever the model says."""
    for said in ("ANSWER: Извините, у меня нет доступа к актуальной информации о погоде.",
                 "ANSWER: I'm sorry, I don't have access to real-time weather data."):
        e, model = make_engine({**LIST_SCRIPT, "direct": said}, FAST)
        r = e.run("какая сегодня погода на кипре")
        assert r.mode == "plan" and model.purposes()[:2] == ["direct", "plan"]
        assert events(e, r.run_id, "fast.escalated") == [{"reason": "no_access"}]
        system = model.calls[0].messages[0].content
        assert "today's weather" in system and "fs_read" in system and "http_get" in system
    e, _ = make_engine({**LIST_SCRIPT, "direct": "ANSWER: 42"}, FAST)
    assert e.run("What is 6 times 7?").mode == "direct"  # an answer it can give stays fast


def test_a_fast_answer_that_there_is_no_information_is_planned_after_all(make_engine) -> None:
    """Regression: asked about a company in Telegram, the responder answered that the data given held nothing
    about it and the person should search LinkedIn and the registers; the planner, with web_search, was never
    asked."""
    for said in (("ANSWER: В предоставленных данных отсутствует информация о компании Acme Labs. Рекомендуется "
                  "выполнить поиск в LinkedIn."),
                 "ANSWER: There is no information about Acme Labs in the context. I recommend checking LinkedIn."):
        e, model = make_engine({**LIST_SCRIPT, "direct": said}, FAST)
        r = e.run("расскажи про компанию Acme Labs")
        assert r.mode == "plan" and model.purposes()[:2] == ["direct", "plan"]
        assert events(e, r.run_id, "fast.escalated") == [{"reason": "no_info"}]
    for kept in ("ANSWER: Есть три способа.", "ANSWER: Acme Labs is a fictional company in cartoons."):
        e, _ = make_engine({**LIST_SCRIPT, "direct": kept}, FAST)
        assert e.run("расскажи про компанию Acme Labs").mode == "direct", kept


def test_a_plan_that_found_nothing_without_searching_the_web_goes_on_in_the_tool_loop(make_engine) -> None:
    """Regression: "find everything about" a company was planned as a look in memory, which held nothing, and the
    answer was that there was no information; the web search the agent has was never tried. A plan that answers
    so, where a web tool may be used and none was, goes on in the tool loop, which searches."""
    nothing = "В памяти не найдено ответа на этот вопрос."
    answer = {"steps": [{"id": "s1", "kind": "llm", "name": "answer", "prompt": "{{task}}"}], "output": "s1"}
    e, model = make_engine({"plan": answer, "thought.cot": nothing, "loop": "Acme Labs: registered in 2024 [1].",
                            "verify": VERIFIED}, NO_EXPLORE)
    r = e.run("найди всю информацию про Acme Labs")
    assert r.ok and r.mode == "loop" and "registered in 2024" in r.text()
    assert events(e, r.run_id, "solve.retried") == [{"reason": "found_nothing", "said": nothing}]
    assert [d["mode"] for d in events(e, r.run_id, "solve.mode")] == ["plan", "loop"]
    loop = next(c for c in model.calls if c.purpose == "loop")
    assert prompts.search_after_all(nothing) in "\n".join(m.content for m in loop.messages)
    # a plan that did search the web, or an answer that found something, or no web tool: the plan's answer stands
    searched = {"steps": [{"id": "s1", "kind": "tool", "name": "open", "tool": "http_get",
                           "args": {"url": "https://example.org"}},
                          {"id": "s2", "kind": "llm", "name": "answer", "prompt": "{{s1}}", "after": ["s1"]}],
                "output": "s2"}
    e, _ = make_engine({"plan": searched, "thought.cot": nothing, "verify": VERIFIED},
                       {**NO_EXPLORE, "permissions": {"mode": "auto"}})
    e.tools.get("http_get").fn = lambda args, t: "nothing about it here"
    r = e.run("найди всю информацию про Acme Labs")
    assert r.ok and r.mode == "plan" and r.text() == nothing
    e, _ = make_engine({"plan": answer, "thought.cot": "Acme Labs: 3 people.", "verify": VERIFIED}, NO_EXPLORE)
    assert e.run("найди всю информацию про Acme Labs").mode == "plan"
    e, _ = make_engine({"plan": answer, "thought.cot": nothing, "verify": VERIFIED}, NO_EXPLORE)
    assert e.run("найди всю информацию про Acme Labs", harness={"_tools": ["calc"]}).mode == "plan"


def test_a_strategy_or_engine_the_bandit_tries_leaves_the_fast_path_open(make_engine) -> None:
    """Regression: on the owner's bot the self-tuning harness tried a tree of thoughts for a task type, and every
    task of that type skipped the fast path ("strategy"): "what can you do" went to a plan. A strategy or an engine
    the bandit tries applies to a plan's steps; only one the person chose keeps a task from the fast path."""
    e, model = make_engine({"direct": "ANSWER: 42"}, FAST)
    tried = {"strategy": "tot", "engine": "plan"}
    arm = e.harness.set("general", tried)
    e.harness.choose = lambda task_type: (arm, dict(tried))
    r = e.run("What is 6 times 7?")
    assert r.mode == "direct" and r.text() == "42" and not events(e, r.run_id, "fast.skipped")
    assert e.runs.get(r.run_id)["arm"] == arm  # the run still counts for the arm it pulled
    assert e.run("What is 6 times 7?", harness={"strategy": "tot"}).mode != "direct"  # the person's choice holds


def test_a_step_whose_kind_is_a_tools_name_is_mended_into_a_tool_step(make_engine) -> None:
    """Regression: the planner wrote "kind": "memory_search" and "kind": "web_search" in its plan, and again in the
    corrected one; both were refused and the task ran without its tools. Such a step is a tool step, as meant."""
    plan = {"steps": [{"id": "s1", "kind": "calc", "name": "multiply", "args": {"expression": "6*7"}},
                      {"id": "s2", "kind": "llm", "name": "say", "prompt": "Say: {{s1}}", "after": ["s1"]}],
            "output": "s2"}
    e, model = make_engine({"plan": plan, "thought.cot": first_line, "verify": VERIFIED}, NO_EXPLORE)
    r = e.run("multiply six by seven", mode="plan")
    assert r.ok and len([c for c in model.calls if c.purpose == "plan"]) == 1
    assert events(e, r.run_id, "plan.mended") == [{"steps": ["s1"]}]
    assert [d["tool"] for d in events(e, r.run_id, "tool.call")] == ["calc"] and "42" in r.text()


def test_an_answer_from_the_web_links_each_fact_to_its_page(make_engine) -> None:
    """Regression: an answer about a company listed eight facts taken from its site and its LinkedIn page and named
    the two only at the end. An answer drawn from the web that links too few of its facts is given its links in one
    call, from the pages the run read; a link to a page the run never saw keeps the answer as it was."""
    plain = ("Acme Labs:\n- it was registered in 2024 in Cyprus\n- three people work there today\n"
             "- it builds an operating system for agents\n- its office is in Larnaca, Cyprus")
    linked = plain.replace("Cyprus\n", "Cyprus ([Acme](https://example.org/about))\n").replace(
        "today", "today ([Acme](https://example.org/about))").replace(
        "agents", "agents ([Acme](https://example.org/about/))")
    read = {"tool_calls": [{"name": "http_get", "arguments": {"url": "https://example.org/about"}}]}

    def engine(refined):
        e, model = make_engine({"loop": [read, plain], "refine": refined, "verify": VERIFIED},
                               {**NO_EXPLORE, "permissions": {"mode": "auto"}})
        e.tools.get("http_get").fn = lambda args, t: "Acme Labs, registered in 2024, three people, Larnaca."
        return e, model

    e, model = engine(linked)
    r = e.run("find everything about Acme Labs", mode="loop")
    assert r.ok and r.text() == linked
    assert events(e, r.run_id, "answer.linked") == [{"kept": True, "links": 1}]
    ask = next(c for c in model.calls if c.purpose == "refine").messages[-1].content
    assert ask.startswith("Put links to the sources") and "https://example.org/about" in ask
    e, _ = engine(plain.replace("Cyprus\n", "Cyprus ([x](https://invented.example/a))\n").replace(
        "today", "today ([x](https://invented.example/a))").replace("agents", "agents ([x](https://invented.example/a))"))
    r = e.run("find everything about Acme Labs", mode="loop")
    assert r.text() == plain
    assert events(e, r.run_id, "answer.linked") == [{"kept": False, "links": 1, "why": "an address the run never saw"}]
    e, model = make_engine({"loop": plain, "verify": VERIFIED}, NO_EXPLORE)
    assert e.run("describe Acme Labs", mode="loop").text() == plain  # no page read: nothing to link
    assert "refine" not in model.purposes()
    assert "gets a link to that page right after it" in prompts.CHAT_STYLE and "links each fact" in prompts.RESEARCH


def test_an_answer_links_the_pages_a_sub_agent_read(make_engine) -> None:
    """Regression: prices of a phone in three shops, found by a skill learned from the tool loop (a step that runs
    the loop again, as a sub-run), came with no link at all: only the top run's own web calls were looked at."""
    plan = {"steps": [{"id": "a", "kind": "agent", "task": "Find the shop prices of {{task}}", "mode": "loop"},
                      {"id": "b", "kind": "llm", "prompt": "Report: {{a}}", "after": ["a"]}], "output": "b"}
    plain = "Phone X:\n- Shop A: 100\n- Shop B: 120\n- Shop C: 110"
    linked = plain.replace("100", "100 ([A](https://shop.example/x))").replace(
        "120", "120 ([A](https://shop.example/x))").replace("110", "110 ([A](https://shop.example/x))")
    read = {"tool_calls": [{"name": "http_get", "arguments": {"url": "https://shop.example/x"}}]}
    e, model = make_engine({**LIST_SCRIPT, "plan": plan, "loop": [read, "A 100, B 120, C 110"],
                            "thought.cot": plain, "refine": linked, "verify": VERIFIED},
                           {**NO_EXPLORE, "permissions": {"mode": "auto"}, "learn": {"auto_skills": False}})
    e.tools.get("http_get").fn = lambda args, t: "Phone X: Shop A 100, Shop B 120, Shop C 110."
    r = e.run("phone X", mode="plan")
    assert [c["kind"] for c in e.runs.children(r.run_id)] == ["agent"]
    assert r.ok and r.text() == linked
    assert events(e, r.run_id, "answer.linked") == [{"kept": True, "links": 1}]
    assert "https://shop.example/x" in next(c for c in model.calls if c.purpose == "refine").messages[-1].content


def test_the_responder_does_not_copy_an_earlier_answer(make_engine) -> None:
    """Regression: asked what it can do, the bot gave the same general answer each time ("I understand text,
    translate, suggest gift ideas"), copied from its first one: the responder saw that answer among similar past
    tasks and in memory as an episode, and never named the tools it has. Earlier answers stay the planner's
    experience; the responder is told to say what its tools let it do."""
    e, model = make_engine({**LIST_SCRIPT, "direct": "ANSWER: I can suggest gift ideas."}, FAST)
    first = e.run("what are your abilities?")
    assert first.mode == "direct"
    second = e.run("what are your abilities?")
    assert events(e, second.run_id, "context")[0]["cases"]  # the first run is a similar past task
    direct = [c for c in model.calls if c.purpose == "direct"][-1]
    assert "gift ideas" not in direct.messages[-1].content and "Similar past tasks" not in direct.messages[-1].content
    assert "not what an earlier answer said" in direct.messages[0].content and "fs_read" in direct.messages[0].content


def test_what_the_agent_can_do_is_said_from_its_tools_by_the_responder_and_by_a_plans_steps(make_engine) -> None:
    """Regression: asked what it can do, the bot answered "I help with texts, ideas and explanations", never naming
    the web search, the files or the commands it has: the question went to a plan, and its step knew nothing of
    the tools. The responder and every reasoning step of a plan are told what the agent can do, in plain words."""
    said = prompts.abilities([("web_search", ""), ("fs_read", ""), ("fs_write", ""), ("shell", ""),
                              ("mcp__notion__search", "mcp"), ("click", "desktop"), ("odd_tool", "")])
    assert said.startswith("search the web; ") and "read, write, edit and search files" in said
    assert "run commands" in said and "connected services (notion)" in said and "apps on this computer's screen" in \
        said and said.endswith("and use these tools: odd_tool")
    e, model = make_engine({"direct": "ANSWER: I can read files."}, FAST)
    assert e.run("what are your abilities?").mode == "direct"
    can = e.agent.abilities(e.open_run("x", record=False))
    assert "read, write, edit and search files" in can
    assert prompts.can_line(can) in model.calls[0].messages[0].content
    e, model = make_engine({**LIST_SCRIPT, "verify": VERIFIED}, NO_EXPLORE)
    assert e.run("apples, pears, plums", mode="plan").ok
    steps = [c for c in model.calls if c.messages[-1].content.startswith(("Describe:", "Combine"))]
    assert steps and all(prompts.can_line(can) in c.messages[0].content for c in steps)


def test_a_plans_steps_see_the_conversation_and_research_is_planned_in_parts(make_engine) -> None:
    """Regression: after a question about a company, "search the web, then" went to a plan whose step was to write
    the search query; it saw those words alone, not the conversation, and asked the person what to search for. A
    step now reads the context given with the task (a conversation, a policy), and the language of a request that is
    only a name is the language of what the person said before it. The planner plans research in parts: it sees
    what the first searches found, searches again when that is thin, and checks key facts in a second source."""
    e, model = make_engine({**LIST_SCRIPT, "verify": VERIFIED}, NO_EXPLORE)
    said = "Person: найди всё про компанию Acme Labs\nAssistant: Ничего не нашлось."
    r = e.run("apples, pears, plums", mode="plan", context=said,
              harness={"_request": "Acme Labs", "_earlier": ["найди всё про компанию Acme Labs"]})
    assert r.ok
    steps = [c for c in model.calls if c.messages[-1].content.startswith(("Describe:", "Combine"))]
    language = prompts.person_language("Acme Labs", ["найди всё про компанию Acme Labs"])
    assert "What they said before it" in language
    assert steps and all("## Context given with the task\n" + said in c.messages[0].content and
                         language in c.messages[0].content for c in steps)
    plan = next(c for c in model.calls if c.purpose == "plan")
    assert prompts.RESEARCH in plan.messages[0].content and "second, independent source" in prompts.RESEARCH
    for run in e.runs.list(limit=5):
        assert "_earlier" not in str(e.runs.get(run["id"])["harness"])  # private: not kept with the run


def test_a_plans_steps_write_in_the_language_of_the_persons_request(make_engine) -> None:
    """Regression: a Russian question about the weather was planned, and the last step, whose instructions the
    planner wrote in English, answered in English: "the language of the task" was read as the step's own."""
    e, model = make_engine({**LIST_SCRIPT, "verify": VERIFIED}, NO_EXPLORE)
    r = e.run("яблоки, груши, сливы", mode="plan")
    assert r.ok
    steps = [c for c in model.calls if c.messages[-1].content.startswith(("Describe:", "Combine"))]
    assert steps and all(prompts.person_language("яблоки, груши, сливы") in c.messages[0].content for c in steps)


def test_a_plan_knows_todays_date_and_the_persons_own_words(make_engine) -> None:
    """Regression: "what is the weather in Cyprus today" went to a plan, and with no date anywhere in it the answer
    took summer's +32°C from the search results on 18 December. The planner, the responder and each step are told
    today's date (harness.environment false: none, as for τ²), and a channel's ``_request`` sets the language."""
    told = "Today is " + __import__("datetime").date.today().strftime("%A")
    e, model = make_engine({"direct": "ANSWER: 42"}, FAST)
    assert e.run("What is 6 times 7?").mode == "direct" and told in model.calls[0].messages[-1].content
    e, model = make_engine({**LIST_SCRIPT, "verify": VERIFIED}, NO_EXPLORE)
    r = e.run("apples, pears, plums", mode="plan", harness={"_request": "яблоки"})
    assert r.ok
    plan = next(c for c in model.calls if c.purpose == "plan")
    assert told in plan.messages[-1].content
    steps = [c for c in model.calls if c.messages[-1].content.startswith(("Describe:", "Combine"))]
    assert steps and all(prompts.person_language("яблоки") in c.messages[0].content and told in
                         c.messages[0].content for c in steps)
    e, model = make_engine({**LIST_SCRIPT, "verify": VERIFIED}, NO_EXPLORE)
    assert e.run("apples, pears, plums", mode="plan", harness={"environment": False}).ok
    assert not any("Today is " in m.content for c in model.calls for m in c.messages)


def test_the_fast_path_steps_aside_where_a_plan_is_needed(make_engine, engine) -> None:
    e, _ = make_engine({}, FAST)
    with_records(e)

    def why(task: str, inputs: dict | None = None, *, on=e, **harness) -> str:
        ctx = on.open_run(task, harness=harness, record=False)
        try:
            return on.agent.fast_skip(task, {"task": task, **(inputs or {})}, ctx)
        finally:
            on.close_run(ctx, "ok")

    assert why("What is 6 times 7?") == ""
    assert why("Explain A/B testing in one paragraph") == ""
    assert why("What is 6 times 7?", fast_path=False) == "off"
    assert why("What is 6 times 7?", strategy="sc") == "strategy"  # a deliberate strategy is not bypassed
    assert why("What is 6 times 7?", _tools=["calc"]) == "tools granted"
    assert why("Summarize them", {"notes": "a, b"}) == "inputs"  # a plan reads them; the responder would not
    assert why("Which invoices are overdue?") == "records"
    assert why("Summarize notes.txt") == "files or links"
    assert why("What does https://example.org say?") == "files or links"
    # Regression: "find everything about" a company was answered "there is no information in the data given; search
    # LinkedIn", with web_search among the agent's tools; "search the web, then" was asked what to search for
    for lookup in ("найди всю инфу про Acme Labs", "так ты в инете поищи", "Search the web for Acme Labs",
                   "Can you look up the opening hours?", "выясни, кто владелец"):
        assert why(lookup) == "lookup", lookup
    assert why("What is 6 times 7?", on=engine) == "offline"


def test_an_explicit_plan_mode_or_a_failed_skill_gets_a_plan(make_engine) -> None:
    e, model = make_engine({**LIST_SCRIPT, "direct": "ANSWER: 42"}, FAST)
    r = e.run("apples, pears, plums", mode="plan")
    assert r.mode == "plan" and "direct" not in model.purposes()


def test_what_counts_as_handing_a_task_on() -> None:
    assert escalates("NEEDS_PLAN") and escalates("**NEEDS_PLAN**") and escalates("I need the file. NEEDS_PLAN")
    assert not escalates("Six sevens.\nANSWER: 42") and not escalates("ANSWER: NEEDS_PLAN is a word I know")
