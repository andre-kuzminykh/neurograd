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
