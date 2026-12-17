"""The owner's runbook, ``vm/tau2_ab.sh``: the configs, labels and checks it makes from its settings, run in bash with
its settings and functions and no step (no τ², no model, no network)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks import ROOT

SCRIPT = ROOT / "vm" / "tau2_ab.sh"
LOCAL = "http://127.0.0.1:8000/v1"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the runbook is a bash script")


def ab(tmp_path: Path, env: dict[str, str], calls: str) -> tuple[subprocess.CompletedProcess, Path]:
    """The runbook's settings and functions under ``env``, then ``calls``, with a venv whose Python is this one."""
    work = tmp_path / "work"
    (work / "venv" / "bin").mkdir(parents=True, exist_ok=True)
    python = work / "venv" / "bin" / "python"
    if not python.exists():
        python.symlink_to(sys.executable)
    body = SCRIPT.read_text(encoding="utf-8").split('\ncase "${1:-}" in\n')[0]
    run = subprocess.run(["bash", "-c", body + "\n" + calls, "tau2_ab.sh"], cwd=SCRIPT.parent, text=True,
                         capture_output=True, timeout=60,
                         env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "TAU2_WORK": str(work),
                              **env})
    assert "unbound variable" not in run.stderr, run.stderr  # under bash -c too: no BASH_SOURCE there
    return run, work / "configs"


def configs(tmp_path: Path, env: dict[str, str]) -> dict[str, Any]:
    run, conf = ab(tmp_path, env, 'configs\necho "$LABEL"\nif on_openai; then echo paid; else echo free; fi')
    assert run.returncode == 0, run.stderr
    label, paid = run.stdout.split()
    out: dict[str, Any] = {"label": label, "paid": paid == "paid"}
    for name in ("model", "agent", "user", "judge", "prices"):
        path = conf / f"{name}.json"
        out[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return out


def test_the_runbook_writes_the_openai_runs_configs_and_labels_as_before(tmp_path: Path) -> None:
    """The settings of the runs on OpenAI keep their configs and labels: a run under way keeps its label."""
    c = configs(tmp_path, {})
    assert c["label"] == "ab-gpt-4.1-mini" and c["paid"] and c["judge"] is None and c["prices"] == {}
    assert c["model"] == {"model": {"provider": "openai", "name": "gpt-4.1-mini", "temperature": 0}}
    assert c["agent"] == {"llm": "gpt-4.1-mini", "llm_args": {"temperature": 0}}
    assert c["user"] == {"llm": "gpt-5.2", "llm_args": {"reasoning_effort": "low"}}
    c = configs(tmp_path, {"DOMAIN": "retail", "V2": "1", "COMPUTE": "1", "JUDGE": "gpt-5.4-mini"})
    assert c["label"] == "ab-gpt-4.1-mini-guard-judge-gpt-5.4-mini-v2-calc"  # the unseen-19 run's own settings
    assert c["model"]["roles"] == {"guard": {"provider": "openai", "name": "gpt-5.4-mini", "temperature": None,
                                             "token_param": "max_completion_tokens", "reasoning_effort": "low"}}
    c = configs(tmp_path, {"WRITER": "gpt-4.1", "WRITER_EFFORT": "", "JUDGE": "gpt-4.1", "JUDGE_EFFORT": ""})
    assert c["label"] == "ab-gpt-4.1-mini-writer-gpt-4.1"  # no guard: the judge is not in the label
    assert c["model"]["roles"] == {"guard": {"provider": "openai", "name": "gpt-4.1", "temperature": 0},
                                   "writer": {"provider": "openai", "name": "gpt-4.1", "temperature": 0}}


def test_every_model_served_locally_needs_no_key_and_names_each_model_in_its_label(tmp_path: Path) -> None:
    c = configs(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "Qwen/Qwen3-32B-AWQ", "CUSTOMER_MODEL": "qwen3:32b",
                           "GRADER": "qwen3:32b", "CUSTOMER_TEMPERATURE": "0.7", "DOMAIN": "retail", "V2": "1",
                           "JUDGE": "big", "JUDGE_EFFORT": "low", "CRITIC": "small", "LOCAL_TIMEOUT": "900"})
    assert not c["paid"]
    assert c["label"] == ("ab-Qwen-Qwen3-32B-AWQ-guard-judge-big-critic-small-v2"
                          "-customer-qwen3-32b-t0.7-grader-qwen3-32b")
    served = {"provider": "openai-compatible", "base_url": LOCAL, "temperature": 0, "timeout": 900}
    assert c["model"] == {"model": {**served, "name": "Qwen/Qwen3-32B-AWQ"}, "roles": {
        "guard": {**served, "name": "big", "reasoning_effort": "low"},  # set: sent
        "critic": {**served, "name": "small"}}}  # CRITIC_EFFORT not set: a model of yours is sent none
    args = {"api_base": LOCAL, "api_key": "local", "timeout": 900}
    assert c["agent"] == {"llm": "openai/Qwen/Qwen3-32B-AWQ", "llm_args": {**args, "temperature": 0}}
    assert c["user"] == {"llm": "openai/qwen3:32b", "llm_args": {**args, "temperature": 0.7}}
    assert c["judge"] == {"llm": "openai/qwen3:32b", "llm_args": {**args, "temperature": 0,
                                                                  "response_format": {"type": "json_object"}}}
    free = {"input_cost_per_token": 0.0, "cache_read_input_token_cost": 0.0, "output_cost_per_token": 0.0}
    assert c["prices"] == {n: free for n in ("Qwen/Qwen3-32B-AWQ", "Qwen3-32B-AWQ", "big", "qwen3:32b", "small")}


def test_a_model_left_on_openai_keeps_the_key_the_budget_and_its_own_settings(tmp_path: Path) -> None:
    """A role on OpenAI beside a model served locally names its provider, so it inherits none of the local server's
    settings, and the run keeps a budget and needs the key."""
    from neuronium.models.router import Router

    c = configs(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "local-7b", "CUSTOMER_MODEL": "gpt-5.2",
                           "CUSTOMER_BASE": "openai", "GUARD": "1", "JUDGE": "gpt-5.4-mini", "JUDGE_BASE": "openai"})
    assert c["paid"] and c["label"] == "ab-local-7b-guard-judge-gpt-5.4-mini"  # the leaderboard's customer
    assert c["user"] == {"llm": "gpt-5.2", "llm_args": {"reasoning_effort": "low"}}
    guard = Router(c["model"], lambda name: "").settings("guard")
    assert guard["provider"] == "openai" and "base_url" not in guard and guard["reasoning_effort"] == "low"
    assert c["prices"] == {"local-7b": {"input_cost_per_token": 0.0, "cache_read_input_token_cost": 0.0,
                                        "output_cost_per_token": 0.0}}
    run, _ = ab(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "local-7b", "CUSTOMER_MODEL": "gpt-5.2",
                           "CUSTOMER_BASE": "openai"}, "need_key")
    assert run.returncode == 1 and "OPENAI_API_KEY is not set" in run.stderr


@pytest.mark.parametrize("env, said", [
    ({"LOCAL_BASE": LOCAL}, "name AGENT_MODEL CUSTOMER_MODEL as your server names them"),
    ({"LOCAL_BASE": LOCAL, "AGENT_MODEL": "a", "CUSTOMER_MODEL": "c", "DOMAIN": "retail"}, "name GRADER"),
    ({"LOCAL_BASE": LOCAL, "AGENT_MODEL": "a", "CUSTOMER_MODEL": "c", "TRIALS": "2"},
     "every trial would repeat the first conversation"),
])
def test_a_local_run_that_cannot_be_right_stops_before_it_starts(tmp_path: Path, env: dict[str, str],
                                                                  said: str) -> None:
    run, _ = ab(tmp_path, env, "need_models")
    assert run.returncode == 1 and said in run.stderr


def test_a_local_run_with_its_models_named_and_a_customer_that_samples_may_start(tmp_path: Path) -> None:
    run, _ = ab(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "a", "CUSTOMER_MODEL": "c", "GRADER": "c",
                           "DOMAIN": "retail", "TRIALS": "4", "CUSTOMER_TEMPERATURE": "0.7"}, "need_models; need_key")
    assert run.returncode == 0, run.stderr


def test_a_cascade_model_is_a_role_of_its_own_and_named_in_the_label(tmp_path: Path) -> None:
    """CASCADE: the model a turn with a fault of form goes to (roles.cascade), on OpenAI or on a server of yours;
    the labels of runs without it stay as they were."""
    c = configs(tmp_path, {"CASCADE": "gpt-4.1", "CASCADE_EFFORT": ""})
    assert c["label"] == "ab-gpt-4.1-mini-cascade-gpt-4.1" and c["paid"]
    assert c["model"]["roles"] == {"cascade": {"provider": "openai", "name": "gpt-4.1", "temperature": 0}}
    c = configs(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "small", "CUSTOMER_MODEL": "c", "CASCADE": "big",
                           "CASCADE_BASE": "http://127.0.0.1:8001/v1", "WRITER": "big", "WRITER_BASE":
                           "http://127.0.0.1:8001/v1", "GUARD": "1", "JUDGE": "big", "CRITIC": "small"})
    assert not c["paid"]
    assert c["label"] == "ab-small-guard-judge-big-writer-big-cascade-big-critic-small-customer-c"
    other = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8001/v1", "temperature": 0,
             "timeout": 600}
    assert c["model"]["roles"]["cascade"] == {**other, "name": "big"} == c["model"]["roles"]["writer"]
    assert sorted(c["prices"]) == ["big", "c", "small"]


def test_the_runbook_hands_the_driver_each_setting_it_names(tmp_path: Path) -> None:
    run, _ = ab(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "small", "CUSTOMER_MODEL": "c", "CASCADE": "big",
                           "WRITER": "big"}, 'configs\nPY=echo\ndrive smoke --limit 1')
    assert run.returncode == 0, run.stderr
    line = run.stdout.splitlines()[0].split()
    assert {"--cascade", "--write-model", "--prices"} <= set(line) and "--budget" not in line  # all yours: free
    assert line[line.index("--label") + 1] == "ab-small-writer-big-cascade-big-customer-c"
    assert line[-2:] == ["--limit", "1"]
    run, _ = ab(tmp_path, {}, 'configs\nPY=echo\ndrive smoke')
    line = run.stdout.splitlines()[0].split()
    assert "--cascade" not in line and "--write-model" not in line and line[line.index("--budget") + 1] == "3"


def test_learn_writes_lessons_on_the_train_split_and_the_pilot_reads_them_on_the_test_split(tmp_path: Path) -> None:
    """LEARN=1: ``learn`` runs Neuronium alone on τ²'s train split with --learn, under the label's -train label, and
    no TASKS of the pilot's reach it; smoke and pilot give the driver the lessons file it wrote, under -learned."""
    env = {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "small", "CUSTOMER_MODEL": "c", "LEARN": "1", "TASKS": "5,9"}
    run, _ = ab(tmp_path, env, 'configs\nPY=echo\nTASKS="" BUDGET="$LEARN_BUDGET" drive learn --arm neuronium '
                '--split train --n "$TRAIN_N" --trials "$TRAIN_TRIALS" --learn --label "$LABEL-train"\n'
                'drive smoke --limit 1\necho "$LESSONS"')
    assert run.returncode == 0, run.stderr
    learn, smoke, lessons = (line.split() for line in run.stdout.splitlines() if not line.startswith("τ²'s log"))
    label = "ab-small-customer-c-learned"
    last = {flag: learn[len(learn) - 1 - learn[::-1].index(flag) + 1] for flag in ("--split", "--arm", "--label")}
    assert last == {"--split": "train", "--arm": "neuronium", "--label": f"{label}-train"}
    assert "--learn" in learn and "--lessons" not in learn and "--tasks" not in learn
    assert smoke[smoke.index("--lessons") + 1] == lessons[0] and lessons[0].endswith(
        f"tau2-airline-{label}-train-lessons.json") and smoke[smoke.index("--label") + 1] == label
    run, _ = ab(tmp_path, {**env, "HELD_OUT": "1"}, "need_models")
    assert run.returncode == 1 and "test split" in run.stderr
    run, _ = ab(tmp_path, {**env, "LEARN": "0"}, 'configs\nPY=echo\ndrive smoke\necho "$LABEL"')
    assert "--lessons" not in run.stdout and run.stdout.split()[-1] == "ab-small-customer-c"


def test_the_checked_arm_is_the_check_and_needs_guard(tmp_path: Path) -> None:
    """ARMS with checked: τ²'s agent with Neuronium's check before writes, so it runs with GUARD=1 only."""
    env = {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "small", "CUSTOMER_MODEL": "c", "ARMS": "neuronium,standard,checked"}
    run, _ = ab(tmp_path, env, "need_models")
    assert run.returncode == 1 and "GUARD=1" in run.stderr
    run, _ = ab(tmp_path, {**env, "GUARD": "1"}, 'need_models\nconfigs\nPY=echo\ndrive smoke')
    assert run.returncode == 0, run.stderr
    line = run.stdout.splitlines()[0].split()
    assert line[line.index("--arm") + 1] == "neuronium,standard,checked" and "--guard" in line


def test_the_agents_window_and_the_extra_fields_reach_every_model_you_serve(tmp_path: Path) -> None:
    """AGENT_WINDOW becomes the agent model's context_window (the loop compacts by it); LOCAL_EXTRA goes with every
    request to a model you serve, Neuronium's as "extra" and τ²'s LiteLLM's as "extra_body", and to no OpenAI model."""
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    c = configs(tmp_path, {"LOCAL_BASE": LOCAL, "AGENT_MODEL": "small", "CUSTOMER_MODEL": "c", "CASCADE": "big",
                           "DOMAIN": "retail", "GRADER": "c", "AGENT_WINDOW": "32768", "LOCAL_EXTRA": json.dumps(extra)})
    assert c["model"]["model"]["context_window"] == 32768 and c["model"]["model"]["extra"] == extra
    assert c["model"]["roles"]["cascade"]["extra"] == extra and "context_window" not in c["model"]["roles"]["cascade"]
    assert c["agent"]["llm_args"]["extra_body"] == extra and c["user"]["llm_args"]["extra_body"] == extra
    assert c["judge"]["llm_args"]["extra_body"] == extra
    assert c["label"] == "ab-small-cascade-big-customer-c-grader-c"  # a label of its own, as before
    c = configs(tmp_path, {"LOCAL_EXTRA": json.dumps(extra), "AGENT_WINDOW": "128000"})
    assert c["model"] == {"model": {"provider": "openai", "name": "gpt-4.1-mini", "temperature": 0,
                                    "context_window": 128000}}
    assert "extra_body" not in c["agent"]["llm_args"] and "extra_body" not in c["user"]["llm_args"]


def test_the_report_prints_time_lessons_and_every_pair(tmp_path: Path) -> None:
    """report: the seconds a conversation took, the lessons and what the train conversations taught, the cascade's
    faults, and every pair of arms."""
    pilot = tmp_path / "repo" / "benchmarks" / "results" / "pilot"
    pilot.mkdir(parents=True)
    arm = {"passed": 3, "scored": 4, "cost": 0, "agent_cost": 0, "agent_cost_per_pass": 0, "model_calls": 40,
           "input_tokens": 9000, "cached_tokens": 4000, "seconds": 480.0}
    pair = {"tasks": 4, "both": 2, "only_first": ["3"], "only_second": [], "neither": 1}
    (pilot / "tau2-airline-x.summary.json").write_text(json.dumps({
        "pilot": "tau2-airline-x", "budget": None, "stopped": None, "user_simulator": {"llm": "openai/c"},
        "neuronium_model": {"name": "small"}, "learn": True,
        "lessons": {"file": "tau2-airline-x-lessons.json", "active": 5, "retired": 1, "learned_on": 30},
        "arms": {"neuronium": {**arm, "cascaded": 2, "cascade_faults": {"call written as text": 2},
                               "learned": {"verdicts": 30, "failed": 12, "lessons_proposed": 20, "lessons_applied": 6,
                                           "retired": 1, "errors": 0}},
                 "standard": arm, "checked": {**arm, "guard_checks": 5, "guard_blocked": 2}},
        "paired": {"first": "neuronium", "second": "standard", **pair},
        "pairs": [{"first": a, "second": b, **pair} for a, b in (("neuronium", "standard"), ("neuronium", "checked"),
                                                                 ("standard", "checked"))]}))
    run, _ = ab(tmp_path, {}, f'REPO="{tmp_path / "repo"}"\nreport x')
    assert run.returncode == 0, run.stderr
    out = run.stdout
    assert out.count("120 s a conversation") == 3 and "faults that sent a turn on: call written as text 2" in out
    assert "lessons: 5 active, 1 retired, learned on 30 train conversations" in out and "(…" not in out
    assert "verdicts by code 30 (12 failed): lessons proposed 20, applied 6, retired 1" in out
    assert out.count("paired on 4 tasks") == 3 and "only checked" in out
