"""The business benchmarks' harness, offline: which tasks a pilot draws, what it records of an attempt, what reaches
the engine under test, and τ²'s bridge between a conversation and Neuronium's runs (with stand-ins for τ²'s message
classes: the real ones are exercised by a run on τ²'s mock domain, which needs τ² installed)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from benchmarks import ROOT, business_bench, tau2_agent

TEST_MODEL = {"provider": "openai", "name": "test-model"}  # a 'real' model, answered by a script
PASS = {"pass": True, "score": 0.9, "issues": []}


def _engine_db(tmp_path: Path) -> Path:
    """The database of a real engine run: two loop calls, one tool call, a loop stopped at its turn limit, and a
    context clipped to fit."""
    from neuronium import Engine, ScriptedModel

    root = tmp_path / "engine"
    root.mkdir()
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    model = ScriptedModel({"loop": [{"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}}]}, "Read."],
                           "verify": PASS})
    e = Engine(root, config={"model": TEST_MODEL, "learn": {"explore": False, "auto_skills": False}}, model=model,
               env={})
    r = e.run("read a.txt", mode="loop", context="x" * 5000, harness={"max_turns": 1, "context_tokens": 1000})
    e.close()
    assert r.ok and r.text() == "Read."
    return root / ".neuronium" / "neuronium.db"


# --- Business Bench -------------------------------------------------------------------------------------------------


def _bench(tmp_path: Path, ids: list[str]) -> Path:
    bench = tmp_path / "bench"
    for t in ids:
        (bench / "tasks" / "desk" / t).mkdir(parents=True)
        (bench / "tasks" / "desk" / t / "task.yaml").write_text("id: " + t, encoding="utf-8")
    (bench / "tasks" / "desk" / "no-yaml").mkdir()
    (bench / "harnesses").mkdir()
    return bench


def test_business_bench_draws_the_same_tasks_everywhere_and_refuses_unknown_ones(tmp_path: Path) -> None:
    bench = _bench(tmp_path, ["d-task", "a-task", "c-task", "b-task", "_template"])
    assert business_bench.tasks_of(bench) == ["a-task", "b-task", "c-task", "d-task"]  # no template, no stray dir
    two = business_bench.choose(bench, 2, 0)
    assert two == sorted(two) and len(set(two)) == 2 and two == business_bench.choose(bench, 2, 0)
    assert business_bench.choose(bench, 9, 0) == ["a-task", "b-task", "c-task", "d-task"]
    assert business_bench.choose(bench, 1, 0, " c-task, a-task ") == ["c-task", "a-task"]  # named: as given
    with pytest.raises(SystemExit, match="unknown tasks: e-task"):
        business_bench.choose(bench, 1, 0, "a-task,e-task")


def test_the_adapter_is_linked_into_the_clone_once_and_never_over_another_file(tmp_path: Path) -> None:
    bench = _bench(tmp_path, ["a-task"])
    business_bench.link_adapter(bench)
    business_bench.link_adapter(bench)  # already there: nothing to do
    link = bench / "harnesses" / "neuronium.sh"
    assert link.is_symlink() and link.resolve() == business_bench.ADAPTER.resolve()
    link.unlink()
    link.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="is not Neuronium's adapter"):
        business_bench.link_adapter(bench)


def test_the_runner_environment_carries_no_credential_and_no_engine_setting(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"OPENAI_API_KEY": "k", "SOME_TOKEN": "t", "DB_PASSWORD": "p", "NEURONIUM_MODEL": "m",
                        "NEUROGRAD_HOME": "h", "ANTHROPIC_BASE_URL": "u", "HARMLESS": "ok"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NEURONIUM_BENCH_PASS_ENV", raising=False)
    config = tmp_path / "model.json"
    env = business_bench.runner_env(config, "loop", tmp_path / "work")
    assert not {"OPENAI_API_KEY", "SOME_TOKEN", "DB_PASSWORD", "NEURONIUM_MODEL", "NEUROGRAD_HOME",
                "ANTHROPIC_BASE_URL"} & set(env)
    assert env["HARMLESS"] == "ok" and env["NEURONIUM_BENCH_ENGINE"] == "loop"
    assert env["NEURONIUM_BENCH_CONFIG"] == str(config.resolve()) and env["BENCH_WORK_ROOT"] == str(tmp_path / "work")
    assert Path(env["PYTHONPATH"]) == ROOT.parent / "neuronium" / "src"
    monkeypatch.setenv("NEURONIUM_BENCH_PASS_ENV", "OPENAI_API_KEY")  # a run that names a key gets that key only
    env = business_bench.runner_env(None, "auto", tmp_path / "work")
    assert env["OPENAI_API_KEY"] == "k" and "SOME_TOKEN" not in env and "NEURONIUM_BENCH_CONFIG" not in env


def test_an_attempt_row_reads_the_graders_result_the_answer_and_the_engine_database(tmp_path: Path) -> None:
    run_dir = tmp_path / "results" / "smoke--a-task" / "a-task__neuronium__r1"
    (run_dir / "out").mkdir(parents=True)
    (run_dir / "out" / "answer.txt").write_text("y" * 3000, encoding="utf-8")
    (run_dir / "home" / "neuronium").mkdir(parents=True)
    shutil.copy(_engine_db(tmp_path), run_dir / "home" / "neuronium" / "neuronium.db")
    res = {"category": "reports", "passed": False, "exit_code": 0, "timed_out": False, "wall_s": 12.5,
           "checks": [{"name": "total", "passed": True}, {"name": "memo", "passed": False}]}
    r = business_bench.row("a-task", res, run_dir)
    assert {k: r[k] for k in ("id", "category", "passed", "checks_passed", "checks", "failed", "grader_errors",
                              "exit_code", "timed_out", "wall_s")} == {
        "id": "a-task", "category": "reports", "passed": False, "checks_passed": 1, "checks": 2, "failed": ["memo"],
        "grader_errors": [], "exit_code": 0, "timed_out": False, "wall_s": 12.5}
    assert r["answer"] == "y" * 2000
    assert r["purposes"]["loop"] == 2 and r["model_calls"] == sum(r["purposes"].values())
    assert r["input_tokens"] > 0 and r["output_tokens"] > 0  # as the provider reported them (here: the script)
    assert r["tool_calls"] == 1 and r["tools"] == {"fs_read": 1} and r["status"] == "ok"
    assert r["loop_stops"] == [{"turns": 1, "reason": "turns"}] and r["modes"] == ["loop"]
    bare = business_bench.row("b-task", {"passed": True}, tmp_path / "nothing")  # no checks, answer or database
    assert bare["passed"] and bare["checks"] == 0 and bare["answer"] == "" and "model_calls" not in bare


def test_the_business_bench_summary_counts_only_graded_attempts() -> None:
    rows = [{"id": "a", "category": "reports", "passed": True, "checks_passed": 3, "checks": 3, "model_calls": 5,
             "input_tokens": 900, "output_tokens": 90, "tool_calls": 4, "timed_out": False, "engine": "loop",
             "modes": ["loop"], "commit": "1111111"},
            {"id": "b", "category": "bookkeeping", "passed": False, "checks_passed": 1, "checks": 4, "model_calls": 7,
             "tool_calls": 2, "timed_out": True, "engine": "auto", "modes": ["direct", "plan"], "commit": "2222222"},
            {"id": "c", "error": "the runner left no result", "commit": "2222222"}]
    assert business_bench.summary(rows) == {
        "tasks": 3, "graded": 2, "passed": 1, "pass_rate": 0.5, "checks_passed": 4, "checks": 7,
        "by_category": {"bookkeeping": "0/1", "reports": "1/1"}, "model_calls": 12, "input_tokens": 900,
        "output_tokens": 90, "tool_calls": 6, "timed_out": 1, "engines": {"loop": 1, "auto": 1},
        "modes": {"loop": 1, "plan": 1}, "commits": {"1111111": 1, "2222222": 1}}  # a pilot may span a fix
    assert business_bench.summary([])["pass_rate"] is None


def test_the_adapter_keeps_the_engines_state_out_of_the_workspace(tmp_path: Path) -> None:
    """The graders search the whole workspace for deliverables: the engine's database, config and trace stay
    outside it, under the attempt's folder, and the answer and trace go to the out folder."""
    if not shutil.which("bash"):
        pytest.skip("the adapter is a bash script")
    ws, out, run_dir = tmp_path / "ws", tmp_path / "run" / "out", tmp_path / "run"
    ws.mkdir()
    (ws / "ledger.csv").write_text("date,amount\n2026-09-01,10\n", encoding="utf-8")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Total the ledger.", encoding="utf-8")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model": {"provider": "offline"}, "learn": {"explore": True}}), encoding="utf-8")
    keep = {k: v for k, v in os.environ.items() if not business_bench.SECRET.search(k)
            and not business_bench.ENGINE_VARS.match(k)}
    env = {**keep, "PYTHONPATH": str(ROOT.parent / "neuronium" / "src"), "NEURONIUM_PYTHON": sys.executable,
           "NEURONIUM_BENCH_CONFIG": str(config), "NEURONIUM_BENCH_ENGINE": "plan", "BENCH_RUN_DIR": str(run_dir),
           "BENCH_TIMEOUT_MS": "90000"}
    done = subprocess.run(["bash", str(business_bench.ADAPTER), str(ws), str(prompt), str(out)], env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.stdout, done.stderr, (out / "trace.txt").read_text(errors="replace"))
    assert sorted(p.name for p in ws.iterdir()) == ["ledger.csv"]  # nothing of the engine's
    assert (out / "answer.txt").read_text(encoding="utf-8").strip() and (out / "trace.txt").exists()
    state = run_dir / "home" / "neuronium"
    cfg = json.loads((state / "config.json").read_text(encoding="utf-8"))
    assert cfg["permissions"] == {"mode": "ask"} and cfg["model"] == {"provider": "offline"}
    assert cfg["learn"] == {"explore": True, "auto_skills": False}  # merged into the adapter's own settings
    import sqlite3
    con = sqlite3.connect(state / "neuronium.db")
    [(task, harness)] = con.execute("SELECT task, harness FROM runs WHERE parent_id IS NULL").fetchall()
    con.close()
    assert task.strip() == "Total the ledger." and json.loads(harness)["max_seconds"] == 60  # 90 s less 30


# --- τ²-bench -------------------------------------------------------------------------------------------------------


def test_each_customer_message_is_a_run_whose_context_is_the_policy_and_the_conversation() -> None:
    task = tau2_agent.turn_task("  I need to change my flight.  ")
    assert "The customer's latest message:\n\nI need to change my flight.\n\n" in task
    assert task.endswith("Your final answer is your next message to the customer, and only that message.")
    assert tau2_agent.turn_context(" No refunds. \n", []) == "## The policy\nNo refunds."
    entries = [("agent", "Hi! How can I help you today?"), ("customer", "Change my flight."),
               ("agent calls", 'get_user_details {"user_id": "u1"}'), ("result", '{"name": "Ann"}')]
    assert tau2_agent.turn_context("No refunds.", entries) == (
        "## The policy\nNo refunds.\n\n## The conversation so far (oldest first)\nagent: Hi! How can I help you "
        'today?\ncustomer: Change my flight.\nagent calls: get_user_details {"user_id": "u1"}\nresult: {"name": "Ann"}')


def test_tau2_tasks_are_drawn_by_seed_whatever_order_they_are_listed_in() -> None:
    ids = [str(i) for i in range(50)]  # airline's task ids
    assert tau2_agent.choose(ids, 3, 0) == ["8", "30", "32"]  # the smoke run's draw
    assert tau2_agent.choose(ids[::-1], 3, 0) == ["8", "30", "32"]
    assert tau2_agent.choose(ids, 10, 0) == ["8", "10", "23", "26", "30", "31", "32", "36", "37", "38"]
    assert tau2_agent.choose(ids, 0, 0, "32, 8") == ["32", "8"]
    with pytest.raises(SystemExit, match="unknown tasks: 50"):
        tau2_agent.choose(ids, 0, 0, "8,50")


def test_tau2_usage_and_summary_read_the_engine_database_and_the_scored_rows(tmp_path: Path) -> None:
    usage = tau2_agent.engine_usage(_engine_db(tmp_path))
    assert usage["purposes"]["loop"] == 2 and usage["model_calls"] == sum(usage["purposes"].values())
    assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0
    assert {k: usage[k] for k in ("tool_calls", "loop_stops", "context_clipped")} == {
        "tool_calls": 1, "loop_stops": 1, "context_clipped": 1}
    assert tau2_agent.engine_usage(tmp_path / "missing.db") == {}
    rows = [{"id": "8", "reward": 1.0, "passed": True, "termination": "user_stop", "model_calls": 9, "tool_calls": 3,
             "input_tokens": 500, "output_tokens": 50, "commit": "1111111"},
            {"id": "30", "reward": 0.0, "passed": False, "termination": "max_steps", "model_calls": 20,
             "commit": "1111111"},
            {"id": "32", "reward": None, "passed": False, "termination": "agent_error", "input_tokens": 7}]
    assert tau2_agent.summary(rows) == {"tasks": 3, "scored": 2, "passed": 1, "pass_rate": 0.5, "model_calls": 29,
                                        "input_tokens": 500, "output_tokens": 50, "tool_calls": 3,
                                        "terminations": {"user_stop": 1, "max_steps": 1}, "commits": {"1111111": 2}}


class _Message:
    """A stand-in for τ²'s pydantic messages: the fields the bridge reads."""

    def __init__(self, role: str, content: str | None = None, tool_calls: list | None = None, **kw: Any) -> None:
        self.role, self.content, self.tool_calls = role, content, tool_calls
        self.__dict__.update(kw)


class _ToolCall:
    def __init__(self, id: str, name: str, arguments: dict, requestor: str) -> None:
        self.id, self.name, self.arguments, self.requestor = id, name, arguments, requestor


class _HalfDuplexAgent:
    def __class_getitem__(cls, item: Any) -> type:
        return cls

    def __init__(self, tools: list, domain_policy: str) -> None:
        self.tools, self.domain_policy = tools, domain_policy


class _Tool:
    def __init__(self, name: str, description: str, params: dict) -> None:
        self.openai_schema = {"type": "function", "function": {"name": name, "description": description,
                                                               "parameters": params}}


@pytest.fixture
def fake_tau2(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    classes = {name: type(name, (_Message,), {}) for name in
               ("UserMessage", "AssistantMessage", "ToolMessage", "MultiToolMessage")}
    modules = {"tau2": {}, "tau2.agent": {}, "tau2.agent.base_agent": {"HalfDuplexAgent": _HalfDuplexAgent},
               "tau2.data_model": {}, "tau2.data_model.message": {**classes, "ToolCall": _ToolCall}}
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return types.SimpleNamespace(**classes)


def _agent(tmp_path: Path, handlers: dict[str, Any]):
    from neuronium import ScriptedModel

    tools = [_Tool("get_user_details", "Get a user's details.",
                   {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]})]
    model = ScriptedModel(handlers)
    config = {"model": TEST_MODEL, "permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
    agent = tau2_agent.agent_class()(tools, "Verify the user before any change.", config=config,
                                     home=tmp_path / "home", model=model)
    return agent, model


def test_a_tool_call_of_the_run_is_the_agents_message_and_its_result_goes_back_to_the_run(
        tmp_path: Path, fake_tau2: types.SimpleNamespace) -> None:
    lookup = {"tool_calls": [{"name": "get_user_details", "arguments": {"user_id": "u1"}}]}
    agent, model = _agent(tmp_path, {"loop": [lookup, "You are Ann; what would you like to change?", "Done."],
                                     "verify": PASS})
    t = fake_tau2
    state = agent.get_init_state([t.AssistantMessage("assistant", "Hi! How can I help you today?")])
    reply, state = agent.generate_next_message(t.UserMessage("user", "I am u1."), state)
    [call] = reply.tool_calls
    assert reply.content is None and (call.name, call.arguments) == ("get_user_details", {"user_id": "u1"})
    reply, state = agent.generate_next_message(t.ToolMessage("tool", '{"name": "Ann"}', id=call.id, error=False),
                                               state)
    assert reply.content == "You are Ann; what would you like to change?" and not reply.tool_calls
    first, second = [c for c in model.calls if c.purpose == "loop"]
    assert "I am u1." in first.messages[-1].content  # the task: the customer's message
    prompt = "\n".join(m.content or "" for m in first.messages)
    assert "Verify the user before any change." in prompt and "agent: Hi! How can I help you today?" in prompt
    assert '{"name": "Ann"}' in "\n".join(str(m.content) for m in second.messages)  # τ²'s result, back in the run
    assert [n for n, _ in agent.entries] == ["agent", "customer", "agent calls", "result", "agent"]
    reply, _ = agent.generate_next_message(t.UserMessage("user", "Nothing, thanks."), state)
    assert reply.content == "Done."
    last = "\n".join(m.content or "" for m in [c for c in model.calls if c.purpose == "loop"][-1].messages)
    assert 'agent calls: get_user_details {"user_id": "u1"}' in last and "customer: I am u1." in last
    assert len(agent.results) == 2 and all(r.ok for r in agent.results)
    agent.engine.close()


def test_a_failed_tool_call_reaches_the_run_as_an_error_and_a_failed_run_still_answers_the_customer(
        tmp_path: Path, fake_tau2: types.SimpleNamespace) -> None:
    lookup = {"tool_calls": [{"name": "get_user_details", "arguments": {"user_id": "u9"}}]}

    def down(request: Any) -> str:
        raise RuntimeError("the model is down")

    agent, model = _agent(tmp_path, {"loop": [lookup, "I could not find that user.", down], "verify": PASS})
    t = fake_tau2
    state = agent.get_init_state([])
    reply, state = agent.generate_next_message(t.UserMessage("user", "I am u9."), state)
    [call] = reply.tool_calls
    reply, state = agent.generate_next_message(
        t.ToolMessage("tool", "Error: User not found", id=call.id, error=True), state)
    assert reply.content == "I could not find that user."
    second = [c for c in model.calls if c.purpose == "loop"][1]
    assert "User not found" in "\n".join(str(m.content) for m in second.messages)
    reply, _ = agent.generate_next_message(t.UserMessage("user", "Try again."), state)
    assert reply.content == tau2_agent.FALLBACK and not agent.results[-1].ok  # the failure is in the row
    agent.engine.close()
