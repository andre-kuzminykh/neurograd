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


def test_a_tool_answer_that_is_an_error_reads_as_a_call_that_changed_nothing() -> None:
    """Regression (retail, task 36): the check held back the first change that would have worked as "a second
    change", counting a call τ² had refused, which the conversation showed as a result like any other. The live
    bridge and the replay mark it alike."""
    from benchmarks import tau2_guard_replay
    assert tau2_agent.speaker("tool") == "result" and tau2_agent.speaker("user") == "customer"
    failed = tau2_agent.speaker("tool", error=True)
    assert failed == "result (an error: the call changed nothing)"
    assert tau2_agent.speaker("user", error=True) == "customer"
    assert tau2_guard_replay.notes({"role": "tool", "content": "Error: same item", "error": True}) == [
        (failed, "Error: same item")]
    assert tau2_guard_replay.notes({"role": "tool", "content": "{}", "error": False}) == [("result", "{}")]
    assert tau2_agent.turn_context("P", [(failed, "Error: same item")]).endswith(
        "result (an error: the call changed nothing): Error: same item")


def test_tau2_tasks_are_drawn_by_seed_whatever_order_they_are_listed_in() -> None:
    ids = [str(i) for i in range(50)]  # airline's task ids
    assert tau2_agent.choose(ids, 3, 0) == ["8", "30", "32"]  # the smoke run's draw
    assert tau2_agent.choose(ids[::-1], 3, 0) == ["8", "30", "32"]
    assert tau2_agent.choose(ids, 10, 0) == ["8", "10", "23", "26", "30", "31", "32", "36", "37", "38"]
    assert tau2_agent.choose(ids, 0, 0, "32, 8") == ["32", "8"]
    with pytest.raises(SystemExit, match="unknown tasks: 50"):
        tau2_agent.choose(ids, 0, 0, "8,50")


def test_tau2_a_fresh_draw_leaves_out_the_tasks_the_earlier_pilots_ran_on() -> None:
    ids = [str(i) for i in range(50)]
    assert tau2_agent.choose(ids, 10, 0) == list(tau2_agent.DEV)  # the dev set is the earlier pilots' draw
    fresh = tau2_agent.choose(ids, 10, 1, exclude=tau2_agent.DEV)
    assert len(fresh) == 10 and not set(fresh) & set(tau2_agent.DEV)
    assert fresh == tau2_agent.choose(ids[::-1], 10, 1, exclude=tau2_agent.DEV)  # the seed decides, not the order
    assert len(tau2_agent.choose(ids, 99, 1, exclude=tau2_agent.DEV)) == 40
    test = ["2", "6", "8", "13", "16", "18", "19", "22", "24", "25", "26", "29", "30", "31", "32", "35", "37", "44",
            "45", "48"]  # τ²'s test split of airline: the A/B pilot's pool, so a model may train on the train split
    assert tau2_agent.choose(test, 10, 1, exclude=tau2_agent.DEV) == ["2", "16", "18", "19", "22", "24", "25", "29",
                                                                    "35", "45"]


def test_tau2_a_held_out_draw_leaves_out_the_pilot_the_fixes_were_read_from() -> None:
    ids = [str(i) for i in range(50)]
    assert tau2_agent.excluded(True, False) == tau2_agent.DEV and tau2_agent.excluded(False, False) == ()
    skip = tau2_agent.excluded(True, True)
    held = tau2_agent.choose(ids, 99, 1, exclude=skip)
    assert len(held) == 30 and not set(held) & set(skip)
    assert set(tau2_agent.PILOT_TASKS.split(",")) <= set(skip)  # the ten whose conversations were read


def test_tau2_preflight_asks_each_model_once_and_says_which_did_not_answer(tmp_path: Path) -> None:
    """Regression: in two retail pilots no check before a write ever finished, and nothing said why before 36
    conversations were paid for."""
    from neuronium import ScriptedModel
    from neuronium.models.base import ModelError

    def refused(_request):
        raise ModelError("api.openai.com answered 404: the model does not exist or you do not have access to it")
    config = {"model": TEST_MODEL, "roles": {"guard": {"reasoning_effort": "low"}}}
    model = ScriptedModel({"preflight": {"ok": True}})
    assert tau2_agent.preflight(config, tmp_path / "a", model=model) == []
    asked = [c for c in model.calls if c.purpose == "preflight"]
    assert [c.role for c in asked] == ["worker", "guard"] and all(c.json for c in asked)
    assert asked[1].reasoning_effort == "low"  # what the role sends, as a run would send it
    [said] = tau2_agent.preflight({"model": TEST_MODEL}, tmp_path / "b", model=ScriptedModel({"preflight": refused}))
    assert said.startswith("worker (") and "ModelError: api.openai.com answered 404" in said

    def withdrawn(_request):  # OpenAI's own answer in the retail run (label …-v2-fix), every check of 18 conversations
        raise ModelError('api.openai.com answered 404: { "error": { "message": "The model `gpt-5-mini` has been '
                         'deprecated, learn more here: https://platform.openai.com/docs/deprecations", "type": '
                         '"invalid_request_error", "param": null, "code": "model_not_found" } }')
    [said] = tau2_agent.preflight({"model": TEST_MODEL}, tmp_path / "c", model=ScriptedModel({"preflight": withdrawn}))
    assert "The model `gpt-5-mini` has been deprecated" in said and "model_not_found" in said


def test_tau2_a_stopped_run_says_why_where_the_runbook_shows_it(tmp_path: Path) -> None:
    """Regression (retail diagnostic run): ``tau2_ab.sh`` appends the driver's standard error to τ²'s log, so the
    preflight's reason for stopping reached only ``$TAU2_WORK/logs/pilot.log``, never ``docker logs``. Run as the
    runbook runs it, the reason is on standard output too; with both streams on one file it is there once."""
    said = "tau2_agent: a model Neuronium's config names did not answer, so no conversation was run"
    code = ("import sys\nfrom benchmarks import tau2_agent\n"
            "def stop(argv=None):\n    raise SystemExit(sys.argv[1])\n"
            "tau2_agent.main = stop\nsys.exit(tau2_agent.cli())\n")
    log = tmp_path / "pilot.log"
    with log.open("w") as err:
        run = subprocess.run([sys.executable, "-c", code, said], cwd=ROOT.parent, stdout=subprocess.PIPE, stderr=err,
                             text=True, timeout=60)
    assert run.returncode == 1 and said in run.stdout and said in log.read_text()
    both = tmp_path / "both.log"
    with both.open("w") as out:
        run = subprocess.run([sys.executable, "-c", code, said], cwd=ROOT.parent, stdout=out, stderr=out, timeout=60)
    assert run.returncode == 1 and both.read_text().count(said) == 1


def test_tau2_cli_prints_nothing_more_for_a_stop_without_words(monkeypatch, capsys) -> None:
    """A stop with a status and no message (argparse's own, which says it on standard error) adds nothing."""
    def stop(argv=None):
        raise SystemExit(2)
    monkeypatch.setattr(tau2_agent, "main", stop)
    with pytest.raises(SystemExit) as exc:
        tau2_agent.cli([])
    assert exc.value.code == 2 and capsys.readouterr().out == ""


def test_tau2_usage_keeps_the_calls_that_failed_and_why(tmp_path: Path) -> None:
    """Regression (retail, task 17): a failure inside the check before a write reached the agent as a bare "ERROR"
    that no row kept, so the cause of the agent's "technical issue" could not be read."""
    import sqlite3
    db = tmp_path / "events.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, type TEXT, data TEXT)")
    events = [("guard.checklist", {"key": "k1", "made": False, "error": "ModelError: HTTP 503"}),
              ("guard", {"action": "x {}", "allowed": False, "reason": "the check could not run",
                         "error": "ModelError: HTTP 503", "checklist": "k1"}),
              ("tool.error", {"tool": "x", "error": "the run's budget of tool calls is spent"}),
              ("tool.result", {"tool": "y", "ok": False, "error": "no such order"}),
              ("tool.result", {"tool": "y", "ok": True, "chars": 3}),
              ("guard.checklist", {"key": "k1", "made": False, "error": "no checklist could be read"})]
    con.executemany("INSERT INTO events (type, data) VALUES (?, ?)", [(k, json.dumps(d)) for k, d in events])
    con.commit()
    con.close()
    usage = tau2_agent.engine_usage(db)
    assert usage["guards"] == [{"action": "x {}", "allowed": False, "reason": "the check could not run",
                                "error": "ModelError: HTTP 503"}]
    assert usage["errors"] == [{"checklist": "k1", "error": "ModelError: HTTP 503"},
                               {"tool": "x", "error": "the run's budget of tool calls is spent"},
                               {"tool": "y", "error": "no such order"},
                               {"checklist": "k1", "error": "no checklist could be read"}]
    assert "errors" not in tau2_agent.engine_usage(_engine_db(tmp_path))  # a run where nothing failed


def test_tau2_usage_and_summary_read_the_engine_database_and_the_scored_rows(tmp_path: Path) -> None:
    usage = tau2_agent.engine_usage(_engine_db(tmp_path))
    assert usage["purposes"]["loop"] == 2 and usage["model_calls"] == sum(usage["purposes"].values())
    assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0 and usage["cached_tokens"] == 0
    assert sum(u["calls"] for u in usage["by_model"].values()) == usage["model_calls"]  # every call, by its model
    assert {k: usage[k] for k in ("tool_calls", "loop_stops", "context_clipped")} == {
        "tool_calls": 1, "loop_stops": 1, "context_clipped": 1}
    assert tau2_agent.engine_usage(tmp_path / "missing.db") == {}
    rows = [{"id": "8", "reward": 1.0, "passed": True, "termination": "user_stop", "model_calls": 9, "tool_calls": 3,
             "input_tokens": 500, "output_tokens": 50, "commit": "1111111"},
            {"id": "30", "reward": 0.0, "passed": False, "termination": "max_steps", "model_calls": 20,
             "commit": "1111111"},
            {"id": "32", "reward": None, "passed": False, "termination": "agent_error", "input_tokens": 7}]
    assert tau2_agent.summary(rows) == {"tasks": 3, "scored": 2, "passed": 1, "pass_rate": 0.5, "model_calls": 29,
                                        "input_tokens": 500, "cached_tokens": 0, "output_tokens": 50, "tool_calls": 3,
                                        "terminations": {"user_stop": 1, "max_steps": 1}, "commits": {"1111111": 2}}


PRICES = {"gpt-x": {"input_cost_per_token": 1e-6, "cache_read_input_token_cost": 1e-7, "output_cost_per_token": 4e-6},
          "gpt-y": {"input_cost_per_token": 2e-6, "output_cost_per_token": 8e-6}}  # no cache price: the input's


def test_tau2_cost_bills_prompt_cache_hits_at_their_price_and_finds_a_dated_or_prefixed_model() -> None:
    usage: dict[str, dict[str, int]] = {}
    tau2_agent.tally(usage, "gpt-x-2026-01-01", 1000, 800, 100)  # what a provider answers to "gpt-x"
    tau2_agent.tally(usage, "gpt-x-2026-01-01", 1000, 0, 0)
    assert usage == {"gpt-x-2026-01-01": {"calls": 2, "input": 2000, "cached": 800, "output": 100}}
    assert tau2_agent.price(usage, PRICES) == pytest.approx(1200e-6 + 80e-6 + 400e-6)
    assert tau2_agent.price({"openai/gpt-y": {"calls": 1, "input": 10, "cached": 10, "output": 1}}, PRICES) \
        == pytest.approx(20e-6 + 8e-6)
    assert tau2_agent.price({}, PRICES) == 0.0
    assert tau2_agent.price({"relay-user": {"calls": 1, "input": 5, "cached": 0, "output": 1}}, PRICES) is None


def test_tau2_meter_counts_the_agents_calls_apart_from_the_customers() -> None:
    def completion(**kwargs: Any) -> Any:
        usage = types.SimpleNamespace(prompt_tokens=kwargs["n"], completion_tokens=2,
                                      prompt_tokens_details=types.SimpleNamespace(cached_tokens=kwargs["n"] // 2))
        return types.SimpleNamespace(model=kwargs["model"] + "-2026-01-01", usage=usage)

    meter = tau2_agent.Meter()
    metered = meter.wrap(completion)
    write = meter.agent(lambda message, state: metered(model="gpt-x", n=100))
    metered(model="gpt-y", n=10)  # the customer opens
    write("hi", [])
    metered(model="gpt-y", n=30)
    with pytest.raises(KeyError):  # a failed agent call leaves the next calls to the customer
        meter.agent(lambda: metered(model="gpt-x"))()
    metered(model="gpt-y", n=2)
    assert meter.usage == {"agent": {"gpt-x-2026-01-01": {"calls": 1, "input": 100, "cached": 50, "output": 2}},
                           "user": {"gpt-y-2026-01-01": {"calls": 3, "input": 42, "cached": 21, "output": 6}},
                           "judge": {}}


def test_tau2_a_rows_error_keeps_no_part_of_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-abcdef123456")
    text = ("AuthenticationError: Incorrect API key provided: sk-proj-***********3456. You can find your API key "
            "at ... (sent sk-proj-abcdef123456; relay key rk-live_998877)")
    assert tau2_agent.redact(text) == ("AuthenticationError: Incorrect API key provided: [key] You can find your API "
                                       "key at ... (sent [key]; relay key [key])")
    assert tau2_agent.redact("RateLimitError: slow down") == "RateLimitError: slow down"


def test_tau2_budget_stops_before_a_task_that_could_take_the_spending_past_it() -> None:
    rows = {"neuronium": [{"id": "1", "cost": 0.30}, {"id": "2", "cost": 0.50}],
            "standard": [{"id": "1", "cost": 0.10}]}
    assert tau2_agent.fits(rows, ["neuronium", "standard"], None) == (True, "")
    assert tau2_agent.fits(rows, ["neuronium", "standard"], 1.50)[0]  # 0.90 spent + 0.50 + 0.10 ahead
    ok, why = tau2_agent.fits(rows, ["neuronium", "standard"], 1.49)
    assert not ok and "$0.9000 spent and up to $0.6000" in why
    assert tau2_agent.fits(rows, ["standard"], 1.0)[0]  # only the standard arm is left for this task
    assert tau2_agent.fits({"neuronium": []}, ["neuronium"], 0.01)[0]  # the first conversation has no price yet
    failed = {"neuronium": [{"id": "1", "cost": 0.0, "error": "RateLimitError"}], "standard": [{"id": "1"}]}
    assert tau2_agent.pending(failed, ["neuronium", "standard"], "1") == ["neuronium"]  # Regression: a failed
    # conversation counted as done, so a rerun never retried it and the task dropped out of the comparison
    assert tau2_agent.pending(failed, ["neuronium", "standard"], "2") == ["neuronium", "standard"]
    ok, why = tau2_agent.fits({"standard": [{"id": "1", "cost": None}]}, ["standard"], 5.0)
    assert not ok and "no price" in why  # an unpriced conversation stops a budgeted run: it cannot be kept


def test_tau2_cost_summary_counts_every_conversation_paid_for_and_pairs_the_arms() -> None:
    a = [{"id": "1", "reward": 1.0, "passed": True, "agent_cost": 0.2, "user_cost": 0.05, "cost": 0.25,
          "tau2_commit": "abc"},
         {"id": "2", "reward": 0.0, "passed": False, "agent_cost": 0.3, "user_cost": 0.05, "cost": 0.35,
          "tau2_commit": "abc"},
         {"id": "3", "reward": None, "passed": False, "agent_cost": 0.1, "user_cost": 0.0, "cost": 0.1,
          "tau2_commit": "abc", "error": "boom"}]
    s = tau2_agent.summary(a)
    assert (s["agent_cost"], s["user_cost"], s["cost"]) == (0.6, 0.1, 0.7)  # the failed conversation was paid too
    assert (s["agent_cost_per_pass"], s["cost_per_pass"], s["tau2_commits"]) == (0.6, 0.7, {"abc": 3})
    assert s["failed_conversations"] == 1
    again = tau2_agent.summary(a + [{**a[2], "reward": 1.0, "passed": True, "error": ""}])  # the failed one, rerun
    assert (again["tasks"], again["scored"], again["cost"], again["failed_conversations"]) == (3, 3, 0.8, 1)
    assert tau2_agent.summary([{**a[0], "cost": None}])["cost_per_pass"] is None
    b = [{"id": "1", "reward": 0.0, "passed": False}, {"id": "2", "reward": 1.0, "passed": True},
         {"id": "3", "reward": 1.0, "passed": True}]
    assert tau2_agent.paired(a, b) == {"tasks": 2, "both": 0, "only_first": ["1"], "only_second": ["2"],
                                       "neither": 0}
    assert tau2_agent.public({"llm": "m", "llm_args": {"api_key": "k", "api_base": "u", "temperature": 0}}) == {
        "llm": "m", "llm_args": {"api_base": "u", "temperature": 0}}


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


def test_with_the_guard_a_write_its_check_stops_never_reaches_tau2(tmp_path: Path,
                                                                    fake_tau2: types.SimpleNamespace) -> None:
    """Regression (τ² A/B, task 2): both agents sent a $50 certificate the policy did not allow, and Neuronium's only
    check came after the turn, when τ² had already changed its database. With ``--guard``, the tools τ² marks as
    changing it are checked before they run, and one the check stops is never sent to τ²."""
    from neuronium import ScriptedModel

    certificate = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": 50}}]}
    model = ScriptedModel({"loop": [certificate, "I am sorry about the delay."], "verify": PASS,
                           "guard": {"allow": False, "reason": "No certificate without a change or a cancellation."}})
    tools = [_Tool("send_certificate", "Send a travel certificate.", {"type": "object", "properties": {
        "user_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["user_id", "amount"]})]
    config = {"model": TEST_MODEL, "permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
    home = tmp_path / "home"
    agent = tau2_agent.agent_class()(tools, "Certificates only after a change or a cancellation.", config=config,
                                     home=home, model=model, guard=["send_certificate"])
    t = fake_tau2
    reply, _ = agent.generate_next_message(t.UserMessage("user", "My flight was delayed."), agent.get_init_state([]))
    assert not reply.tool_calls and reply.content == "I am sorry about the delay."  # τ² saw no certificate call
    agent.engine.close()
    usage = tau2_agent.engine_usage(home / ".neuronium" / "neuronium.db")
    assert (usage["guard_checks"], usage["guard_blocked"], usage["tool_calls"]) == (1, 1, 0)
    [held] = usage["guards"]  # the row says what was checked and why it was held, though the engine's db goes
    assert held["allowed"] is False and held["action"].startswith("send_certificate {")
    assert held["reason"] == "No certificate without a change or a cancellation."
    rows = [{"id": "2", "reward": 0.0, "passed": False, "guard_checks": 2, "guard_blocked": 1},
            {"id": "16", "reward": 1.0, "passed": True, "guard_checks": 1, "guard_blocked": 0}]
    assert {k: tau2_agent.summary(rows)[k] for k in ("guard_checks", "guard_blocked")} == {
        "guard_checks": 3, "guard_blocked": 1}
    assert "guard_checks" not in tau2_agent.summary([{"id": "2", "reward": 1.0, "passed": True}])


def test_with_a_checklist_a_held_write_says_what_to_do_instead_and_a_turn_without_one_is_not_rechecked(
        tmp_path: Path, fake_tau2: types.SimpleNamespace) -> None:
    """The run's settings reach each turn: the checklist made once from the policy and kept beside the label's
    results, the yes asked before a write, the check after a turn only where something acted. Regression (τ² tasks
    0 and 5): a check given only the policy let a write through that one part of a condition forbade."""
    from neuronium import ScriptedModel

    certificate = {"tool_calls": [{"name": "send_certificate", "arguments": {"user_id": "u1", "amount": 50}}]}
    lookup = {"tool_calls": [{"name": "get_user_details", "arguments": {"user_id": "u1"}}]}
    checklist = {"general": ["the user id is known"],
                 "tools": {"send_certificate": ["the reservation was changed or cancelled first"]}}
    held = {"allow": False, "reason": "a certificate needs a change or a cancellation first",
            "instead": "ask whether the customer wants to change or cancel"}
    model = ScriptedModel({"loop": [lookup, "What would you like to do?", certificate, "Would you like to change it?"],
                           "guard.checklist": checklist, "guard": held, "verify": PASS})
    tools = [_Tool("get_user_details", "Get a user's details.", {"type": "object", "properties": {
                 "user_id": {"type": "string"}}, "required": ["user_id"]}),
             _Tool("send_certificate", "Send a travel certificate.", {"type": "object", "properties": {
                 "user_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["user_id", "amount"]})]
    config = {"model": TEST_MODEL, "permissions": {"mode": "ask"}, "learn": {"explore": False, "auto_skills": False}}
    home, kept = tmp_path / "home", tmp_path / "tau2-airline-x-checklists"
    agent = tau2_agent.agent_class()(tools, "Certificates only after a change or a cancellation.", config=config,
                                     home=home, model=model, guard=["send_certificate"],
                                     harness={"checklist": True, "checklist_dir": str(kept), "confirm_writes": True,
                                              "verify_after": "writes"})
    t = fake_tau2
    reply, state = agent.generate_next_message(t.UserMessage("user", "I am u1."), agent.get_init_state([]))
    [call] = reply.tool_calls
    reply, state = agent.generate_next_message(t.ToolMessage("tool", '{"name": "Ann"}', id=call.id, error=False),
                                               state)
    assert reply.content == "What would you like to do?"  # a read only: the reply is not checked again
    reply, _ = agent.generate_next_message(t.UserMessage("user", "My flight was delayed."), state)
    assert reply.content == "Would you like to change it?" and not reply.tool_calls  # τ² saw no certificate call
    agent.engine.close()
    loops = [c for c in model.calls if c.purpose == "loop"]
    assert "send_certificate" in loops[0].messages[0].content and "explicit yes" in loops[0].messages[0].content
    assert "What to do instead: ask whether the customer wants to change or cancel." in loops[-1].messages[-1].content
    [reader] = [c for c in model.calls if c.purpose == "guard.checklist"]
    assert "Certificates only after a change or a cancellation." in reader.messages[-1].content  # the policy
    [check] = [c for c in model.calls if c.purpose == "guard"]
    assert check.messages[-1].content.endswith("- the user id is known\n"
                                               "- the reservation was changed or cancelled first\n")
    usage = tau2_agent.engine_usage(home / ".neuronium" / "neuronium.db")
    assert usage["checks_skipped"] == 1 and len(usage["checklists"]) == 1  # the first turn read, and only read
    assert [p.stem for p in kept.glob("*.json")] == usage["checklists"]
    [guarded] = usage["guards"]
    assert guarded["instead"] == "ask whether the customer wants to change or cancel"
    assert tau2_agent.HANDOFF.match("transfer_to_human_agents") and not tau2_agent.HANDOFF.match("get_user_details")


def test_tau2_retail_draws_from_all_its_tasks_none_of_which_were_read() -> None:
    assert tau2_agent.excluded(True, True, "retail") == ()  # airline's dev and pilot ids are other tasks there
    ids = [str(i) for i in range(114)]
    assert len(tau2_agent.choose(ids, 40, 1, exclude=tau2_agent.excluded(True, True, "retail"))) == 40


def test_tau2_trials_are_kept_apart_run_again_one_by_one_and_scored_as_pass_hat_k() -> None:
    rows = {"neuronium": [{"id": "1", "reward": 1.0, "passed": True},
                          {"id": "1", "reward": 0.0, "passed": False, "trial": 1},
                          {"id": "2", "reward": 1.0, "passed": True},
                          {"id": "2", "reward": None, "passed": False, "trial": 1, "error": "RateLimitError"}]}
    assert tau2_agent.pending(rows, ["neuronium"], "1", 1) == []
    assert tau2_agent.pending(rows, ["neuronium"], "2", 1) == ["neuronium"]  # the failed one runs again
    assert tau2_agent.pending(rows, ["neuronium"], "1", 2) == ["neuronium"]
    assert (tau2_agent.run_name("7", 0), tau2_agent.run_name("7", 2)) == ("7", "7.t2")
    done = rows["neuronium"][:3] + [{"id": "2", "reward": 1.0, "passed": True, "trial": 1}]
    assert tau2_agent.pass_hat(done) == {"1": 0.75, "2": 0.5}  # task 1: 1/2 then 0; task 2: 1 and 1
    assert tau2_agent.pass_hat(done[:3]) == {"1": 0.75}  # task 2 has one scored run: k goes up to the fewest
    assert tau2_agent.pass_hat([]) == {}
    s = tau2_agent.summary(done)
    assert (s["tasks"], s["scored"], s["trials"], s["pass_hat"]) == (2, 4, 2, {"1": 0.75, "2": 0.5})
    assert "trials" not in tau2_agent.summary(done[:1])  # one trial: as before
    other = [{"id": "1", "reward": 1.0, "passed": True}, {"id": "1", "reward": 1.0, "passed": True, "trial": 1}]
    assert tau2_agent.paired(done, other) == {"tasks": 2, "both": 1, "only_first": [], "only_second": ["1.t1"],
                                              "neither": 0}


def test_tau2_the_judges_calls_are_metered_and_priced_apart_from_the_customers() -> None:
    """Retail's reward asks τ²'s judge whether the agent's words met each assertion: those calls are paid for, by
    neither the agent nor the customer, so a row keeps them apart and counts them in its cost."""
    def completion(**kwargs: Any) -> Any:
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=None)
        return types.SimpleNamespace(model=kwargs["model"], usage=usage)

    meter = tau2_agent.Meter()
    metered = meter.wrap(completion)
    metered(model="gpt-y")
    meter.judge(lambda: metered(model="openai/gpt-j-2026-03-17"))()
    meter.agent(lambda: metered(model="gpt-j-2026-03-17"))()  # the agent's own call stays the agent's
    assert {side: sum(u["calls"] for u in usage.values()) for side, usage in meter.usage.items()} == {
        "agent": 1, "user": 1, "judge": 1}
    rows = [{"id": "1", "reward": 1.0, "passed": True, "agent_cost": 0.2, "user_cost": 0.05, "judge_cost": 0.01,
             "cost": 0.26, "checks_skipped": 3},
            {"id": "2", "reward": 0.0, "passed": False, "agent_cost": 0.1, "user_cost": 0.05, "cost": 0.15}]
    s = tau2_agent.summary(rows)
    assert (s["cost"], s["judge_cost"], s["checks_skipped"]) == (0.41, 0.01, 3)
    assert "judge_cost" not in tau2_agent.summary(rows[1:]) and "checks_skipped" not in tau2_agent.summary(rows[1:])


def test_tau2_a_judge_on_the_customers_own_model_is_still_metered_as_the_judge() -> None:
    """Regression (runs on local models): the judge's calls were told apart by the judge's model name, so with the
    customer and τ²'s judge served by one local model every one of the customer's calls counted as the judge's."""
    def completion(**kwargs: Any) -> Any:
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=None)
        return types.SimpleNamespace(model=kwargs["model"], usage=usage)

    meter = tau2_agent.Meter()
    metered = meter.wrap(completion)
    metered(model="openai/local-7b")  # the customer
    meter.judge(lambda: metered(model="openai/local-7b"))()
    with pytest.raises(KeyError):  # a judge's call that fails leaves the next calls to the customer
        meter.judge(lambda: metered())()
    metered(model="openai/local-7b")
    assert {side: sum(u["calls"] for u in usage.values()) for side, usage in meter.usage.items()} == {
        "agent": 0, "user": 2, "judge": 1}


def test_tau2_the_arms_models_are_compared_by_name_with_a_providers_prefix_or_without() -> None:
    """A model served locally may hold a slash in its name: ``openai/Qwen/Qwen3-32B-AWQ`` in τ²'s LiteLLM is
    ``Qwen/Qwen3-32B-AWQ`` in Neuronium's config, the same model, and the driver must not say the arms differ."""
    assert tau2_agent.same_model("openai/Qwen/Qwen3-32B-AWQ", "Qwen/Qwen3-32B-AWQ")
    assert tau2_agent.same_model("openai/gpt-4.1-mini", "gpt-4.1-mini") and tau2_agent.same_model("m", "m")
    assert not tau2_agent.same_model("openai/gpt-4.1", "gpt-4.1-mini")
    assert not tau2_agent.same_model("openai/qwen3-32b-mini", "mini")


def test_tau2_a_dated_model_litellms_local_table_lacks_is_entered_as_its_undated_one() -> None:
    """Regression: τ²'s judge of retail's assertions has a dated name LiteLLM's local table lacks, so LiteLLM could
    not tell its provider and every judged conversation failed before its call was sent."""
    table = {"gpt-j": {"litellm_provider": "openai", "input_cost_per_token": 1e-6, "output_cost_per_token": 4e-6},
             "gpt-x-2026-01-01": {"litellm_provider": "openai"}}
    entries = tau2_agent.dated_entries(table, ["gpt-j-2026-03-17", "openai/gpt-j-2026-04-01", "gpt-x-2026-01-01",
                                               "gpt-z-2026-01-01", "gpt-j", ""])
    assert entries == {"gpt-j-2026-03-17": table["gpt-j"], "gpt-j-2026-04-01": table["gpt-j"]}
    assert entries["gpt-j-2026-03-17"] is not table["gpt-j"]  # a copy: LiteLLM's own entry is left alone


def test_tau2_rows_keep_the_turns_the_cascade_sent_on_and_the_summary_counts_their_faults_by_kind(
        tmp_path: Path) -> None:
    """The cascade's events of a real engine run (``harness.cascade``): a turn whose call misses an argument, and one
    whose answer is a call written as text, each sent on to the cascade's model, which makes the call."""
    from neuronium import Engine, ScriptedModel

    root = tmp_path / "engine"
    root.mkdir()
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    read = {"tool_calls": [{"name": "fs_read", "arguments": {"path": "a.txt"}}]}
    model = ScriptedModel({"loop": [{"tool_calls": [{"name": "fs_read", "arguments": {}}]},
                                    '<tool_call>{"name": "fs_read", "arguments": {"path": "a.txt"}}</tool_call>',
                                    "Read."],
                           "cascade": read, "verify": PASS})
    config = {"model": TEST_MODEL, "roles": {"cascade": {"name": "strong"}},
              "learn": {"explore": False, "auto_skills": False}}
    e = Engine(root, config=config, model=model, env={})
    r = e.run("read a.txt", mode="loop", harness={"cascade": True})
    e.close()
    assert r.ok and r.text() == "Read."
    usage = tau2_agent.engine_usage(root / ".neuronium" / "neuronium.db")
    assert usage["cascaded"] == 2 and usage["purposes"]["cascade"] == 2
    assert usage["cascades"] == [{"faults": ["fs_read: missing path"], "calls": ["fs_read"]},
                                 {"faults": ["a call written as text (<tool_call>), not made"], "calls": ["fs_read"]}]
    row = {"id": "1", "reward": 1.0, "passed": True, **usage}
    s = tau2_agent.summary([row, {**row, "id": "2"}])
    assert s["cascaded"] == 4 and s["cascade_faults"] == {"argument missing": 2, "call written as text": 2}
    assert "cascaded" not in tau2_agent.summary([{"id": "3", "reward": 1.0, "passed": True}])  # off: as before


def test_tau2_the_faults_the_cascade_names_are_counted_by_kind() -> None:
    """Each kind of fault, in the words the engine itself uses for it (``neuronium.agent.loop.faults``)."""
    from neuronium.agent.loop import faults
    from neuronium.models.base import ModelResponse, ToolCall, ToolSpec

    specs = [ToolSpec("book", "", {"type": "object", "additionalProperties": False, "required": ["cabin"],
                                   "properties": {"cabin": {"type": "string", "enum": ["economy"]},
                                                  "missing": {"type": "integer"}}})]

    def kinds(resp: ModelResponse) -> list[str]:
        return [tau2_agent.fault_kind(f) for f in faults(resp, specs)]

    def call(name: str, args: Any) -> ModelResponse:
        return ModelResponse(tool_calls=[ToolCall("c1", name, args)])

    assert kinds(ModelResponse(text="")) == ["empty answer"]
    assert kinds(ModelResponse(text="[TOOL_CALLS] []")) == ["call written as text"]
    assert kinds(call("lookup", {})) == ["tool not offered"]
    assert kinds(call("book", {"_raw": "{"})) == ["arguments not JSON"]
    assert kinds(call("book", {})) == ["argument missing"]
    assert kinds(call("book", {"cabin": "economy", "seat": "2A"})) == ["argument unknown"]
    assert kinds(call("book", {"cabin": 1})) == ["argument of the wrong type"]
    assert kinds(call("book", {"cabin": "economy", "missing": "x"})) == ["argument of the wrong type"]
    assert kinds(call("book", {"cabin": "Economy"})) == ["value outside its enum"]
    assert tau2_agent.fault_kind("something new") == "other"
