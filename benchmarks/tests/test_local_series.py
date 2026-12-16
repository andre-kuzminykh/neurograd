"""benchmarks/vm/local_series.sh, run with stand-ins for docker and curl: the servers it starts and the three runs'
settings it hands tau2_ab.sh. No GPU, no network."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks import ROOT

SCRIPT = ROOT / "vm" / "local_series.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the series is a bash script")
MODELS = {"SMALL": "org/Small-8B-AWQ", "BIG": "org/Big-32B-AWQ"}


def series(tmp_path: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    """The script with ``docker`` and ``curl`` replaced by stand-ins that log their arguments and say yes."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    for tool, answer in (("docker", 'case "$1" in inspect) echo true ;; esac'), ("curl", "")):
        (bin_ / tool).write_text(f'#!/usr/bin/env bash\necho "{tool} $*" >> "{log}"\n{answer}\nexit 0\n')
        (bin_ / tool).chmod(0o755)
    return subprocess.run(["bash", str(SCRIPT), *args], text=True, capture_output=True, timeout=60,
                          env={"PATH": f"{bin_}:{os.environ.get('PATH', '')}", "HOME": str(tmp_path),
                               "TAU2_WORK": str(tmp_path / "work"), **env})


def calls(tmp_path: Path) -> list[str]:
    path = tmp_path / "calls.log"
    return [line for line in path.read_text().splitlines() if line.startswith("docker run")] if path.exists() else []


def test_serve_starts_the_big_model_first_in_fp16_with_tool_calls_and_two_servers_by_default(tmp_path: Path) -> None:
    run = series(tmp_path, {**MODELS, "REASONING_PARSER": "qwen3", "VLLM_ARGS": "--enforce-eager"}, "serve")
    assert run.returncode == 0, run.stderr
    big, small = calls(tmp_path)
    assert "--model org/Big-32B-AWQ --served-model-name Big-32B-AWQ" in big and "-p 8002:8000" in big
    assert "--model org/Small-8B-AWQ --served-model-name Small-8B-AWQ" in small and "-p 8001:8000" in small
    for line in (big, small):  # Turing: fp16; τ²'s agent needs the calls as calls
        assert "--dtype half --max-model-len 32768" in line and "--enable-auto-tool-choice --tool-call-parser hermes" \
            in line and "--reasoning-parser qwen3" in line and line.endswith("--enforce-eager")
        assert "HF_TOKEN" not in line  # passed by name only when it is set
    assert "--gpu-memory-utilization 0.62" in big and "--gpu-memory-utilization 0.3" in small
    run = series(tmp_path, {**MODELS, "CUSTOMER": "org/Customer-14B-AWQ", "HF_TOKEN": "x"}, "serve")
    third = calls(tmp_path)[-1]
    assert "-p 8003:8000" in third and "--served-model-name Customer-14B-AWQ" in third and "-e HF_TOKEN " in third


def test_serve_and_the_runs_need_both_models_named(tmp_path: Path) -> None:
    run = series(tmp_path, {"SMALL": "org/Small-8B-AWQ"}, "serve")
    assert run.returncode == 1 and "name SMALL and BIG" in run.stderr and not calls(tmp_path)


def test_each_run_changes_one_role_and_keeps_the_customer_and_the_judge(tmp_path: Path) -> None:
    """small, cascade and big: the agent's model and server change, the customer and τ²'s judge stay on the big
    model's server, the agent's window is the servers' context, and the cascade run is Neuronium's arm alone."""
    body = SCRIPT.read_text(encoding="utf-8").split('\ncase "${1:-}" in\n')[0]
    show = "\n".join(f'(settings {run}; echo "{run} $AGENT_MODEL $AGENT_BASE ${{CASCADE:--}} ${{CASCADE_BASE:--}} '
                     f'$CUSTOMER_MODEL $CUSTOMER_BASE $GRADER $GRADER_BASE $AGENT_WINDOW ${{ARMS:--}} '
                     f'$("$AB" label)")' for run in ("small", "cascade", "big"))
    run = subprocess.run(["bash", "-c", body + "\n" + show, "local_series.sh"], cwd=SCRIPT.parent, text=True,
                         capture_output=True, timeout=60,
                         env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "DOMAIN": "retail",
                              "TAU2_WORK": str(tmp_path / "work"), "MAX_LEN": "24576", **MODELS})
    assert run.returncode == 0 and not run.stderr, run.stderr  # under bash -c too: no BASH_SOURCE there
    rows = {line.split()[0]: line.split()[1:] for line in run.stdout.splitlines()}
    small, big = "http://localhost:8001/v1", "http://localhost:8002/v1"
    customer = ["Big-32B-AWQ", big, "Big-32B-AWQ", big, "24576"]
    assert rows["small"] == ["Small-8B-AWQ", small, "-", "-", *customer, "-",
                             "ab-Small-8B-AWQ-customer-Big-32B-AWQ-grader-Big-32B-AWQ"]
    assert rows["cascade"] == ["Small-8B-AWQ", small, "Big-32B-AWQ", big, *customer, "neuronium",
                               "ab-Small-8B-AWQ-cascade-Big-32B-AWQ-customer-Big-32B-AWQ-grader-Big-32B-AWQ"]
    assert rows["big"] == ["Big-32B-AWQ", big, "-", "-", *customer, "-",
                           "ab-Big-32B-AWQ-customer-Big-32B-AWQ-grader-Big-32B-AWQ"]


def test_the_runs_are_compared_side_by_side_from_their_summaries(tmp_path: Path) -> None:
    body = SCRIPT.read_text(encoding="utf-8").split('\ncase "${1:-}" in\n')[0]
    pilot = tmp_path / "repo" / "benchmarks" / "results" / "pilot"
    pilot.mkdir(parents=True)
    arm = {"passed": 5, "scored": 10, "seconds": 1200.0, "model_calls": 80, "input_tokens": 9, "cached_tokens": 4}
    (pilot / "tau2-airline-ab-Small-8B-AWQ-cascade-Big-32B-AWQ-customer-Big-32B-AWQ.summary.json").write_text(
        json.dumps({"arms": {"neuronium": {**arm, "cascaded": 3, "cascade_faults": {"call written as text": 3}}}}))
    run = subprocess.run(["bash", "-c", body + f'\nREPO="{tmp_path / "repo"}"\ncompare', "local_series.sh"],
                         cwd=SCRIPT.parent, text=True, capture_output=True, timeout=60,
                         env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path),
                              "TAU2_WORK": str(tmp_path / "work"), **MODELS})
    assert run.returncode == 0 and not run.stderr, run.stderr
    lines = run.stdout.splitlines()
    assert lines[1].startswith("small    not run yet") and lines[3].startswith("big      not run yet")
    assert lines[2].split()[:5] == ["cascade", "neuronium", "5/10", "120", "80"]
    assert lines[2].endswith("3  call written as text 3")
