"""Business Bench (desk track) with Neuronium as the agent: the benchmark's own runner and graders.

Business Bench (github.com/erphq/business-bench) gives an agent a folder of business files and a request — rebuild
a ledger, reconcile two statements into a workbook, draft a memo from a PDF — and deterministic graders check what
the agent leaves in the folder. A task passes when every required check passes. The benchmark's runner
(``bench/run.py``) copies a task's workspace into an opaque folder, calls an adapter
``harnesses/<name>.sh <workspace> <prompt_file> <out_dir>``, and grades the workspace.

This module links Neuronium's adapter (``adapters/business_bench.sh``) into a clone of the benchmark, runs the
benchmark's runner on chosen tasks, and appends each attempt to ``results/pilot/business-bench-<label>.jsonl``:
pass or fail, the checks, the time, and the model and tool calls Neuronium made (read from the engine's own
database, kept beside the attempt). A rerun skips tasks already recorded under the label.

    git clone https://github.com/erphq/business-bench BENCH
    python3.12 -m venv VENV && VENV/bin/pip install -r BENCH/requirements.txt    # the graders' pinned packages
    python -m benchmarks.business_bench --bench BENCH --python VENV/bin/python --config model.json \\
        --n 10 --seed 0 --engine loop --label relay

``--config`` chooses the model as in the pilots (``benchmarks/README.md``). The runner is local: the agent's
processes can reach the machine, so this is not an answer-isolated evaluation (the benchmark says the same of its
local mode). Its time limit is the task's unless ``--timeout`` gives another, which a slow model such as the relay
needs; a result under a changed limit is not comparable with the benchmark's published ones.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from . import ROOT
from .common import engine_env, environment

PILOT = ROOT / "results" / "pilot"
ADAPTER = ROOT / "adapters" / "business_bench.sh"
NAME = "neuronium"  # the cell's name in the benchmark's runner: harnesses/neuronium.sh
SECRET = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)
ENGINE_VARS = re.compile(r"^(NEURONIUM|NEUROGRAD|OPENAI|ANTHROPIC)_")


def tasks_of(bench: Path) -> list[str]:
    root = bench / "tasks" / "desk"
    return sorted(d.name for d in root.iterdir() if (d / "task.yaml").is_file() and not d.name.startswith("_"))


def choose(bench: Path, n: int, seed: int, tasks: str = "") -> list[str]:
    """The tasks named, or ``n`` drawn with ``seed``: the same draw on every machine."""
    ids = tasks_of(bench)
    if tasks:
        want = [t.strip() for t in tasks.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            raise SystemExit(f"business_bench: unknown tasks: {', '.join(unknown)}")
        return want
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def link_adapter(bench: Path) -> None:
    """``harnesses/neuronium.sh`` in the clone, a link to this repository's adapter."""
    target = bench / "harnesses" / f"{NAME}.sh"
    if target.is_symlink() and target.resolve() == ADAPTER.resolve():
        return
    if target.exists() or target.is_symlink():
        raise SystemExit(f"business_bench: {target} exists and is not Neuronium's adapter")
    target.symlink_to(ADAPTER.resolve())


def runner_env(config: Path | None, engine: str, work: Path) -> dict[str, str]:
    """The runner's environment, and through it the adapter's: this process's, without anything that looks like a
    credential or an engine setting, plus what ``NEURONIUM_BENCH_PASS_ENV`` names and the adapter's settings."""
    env = {k: v for k, v in os.environ.items() if not SECRET.search(k) and not ENGINE_VARS.match(k)}
    env.update(engine_env())
    env.update(PYTHONPATH=str(ROOT.parent / "neuronium" / "src"), NEURONIUM_BENCH_ENGINE=engine,
               NEURONIUM_PYTHON=sys.executable, BENCH_WORK_ROOT=str(work))
    if config:
        env["NEURONIUM_BENCH_CONFIG"] = str(config.resolve())
    return env


def engine_usage(db: Path) -> dict[str, Any]:
    """What the engine did in an attempt, from its database: model calls by purpose, the tokens the provider
    reported, tool calls by tool, how the tool loop stopped, the modes the task ran in (``auto`` picks one: plan,
    loop or a direct answer, and a direct answer that fails its check is planned after all) and the run's status."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        events = con.execute("SELECT run_id, type, data FROM events ORDER BY id").fetchall()
        runs = con.execute("SELECT id, status FROM runs WHERE parent_id IS NULL ORDER BY rowid").fetchall()
    finally:
        con.close()
    top = {run_id for run_id, _ in runs}
    purposes: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    stops, modes = [], []
    for run_id, kind, raw in events:
        data = json.loads(raw or "{}")
        if kind == "llm.call":
            purposes[str(data.get("purpose"))] += 1
        elif kind == "llm.result":  # what the provider reported; nothing, from a relay
            tokens.update(input_tokens=int(data.get("input") or 0), output_tokens=int(data.get("output") or 0))
        elif kind == "tool.call":
            tools[str(data.get("tool") or data.get("name"))] += 1
        elif kind == "loop.turn_limit":
            stops.append({"turns": data.get("turns"), "reason": data.get("reason")})
        elif kind == "solve.mode" and run_id in top:  # the task's own run, not a sub-agent's
            modes.append(str(data.get("mode")))
    return {"model_calls": sum(purposes.values()), "purposes": dict(purposes), "input_tokens": tokens["input_tokens"],
            "output_tokens": tokens["output_tokens"], "tool_calls": sum(tools.values()), "tools": dict(tools),
            "loop_stops": stops, "modes": modes, "status": runs[-1][1] if runs else None}


def attempt(bench: Path, python: str, task: str, label: str, env: dict[str, str],
            timeout: int | None) -> dict[str, Any]:
    """One task through the benchmark's runner; the row this module records for it. The runner takes a label it
    has not used yet, so each task gets its own (``<label>--<task>``); an attempt it already finished is read, not
    run again."""
    run_dir = bench / "results" / f"{label}--{task}" / f"{task}__{NAME}__r1"
    result_file = run_dir / "result.json"
    if not result_file.exists():
        cmd = [python, "bench/run.py", "--harness", NAME, "--tasks", task, "--label", f"{label}--{task}",
               "--parallel", "1"]
        if timeout:
            cmd += ["--timeout", str(timeout)]
        subprocess.run(cmd, cwd=bench, env=env, check=False)
    if not result_file.exists():
        return {"id": task, "error": "the runner left no result"}
    return row(task, json.loads(result_file.read_text(encoding="utf-8")), run_dir)


def row(task: str, res: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    checks = res.get("checks") or []
    answer = run_dir / "out" / "answer.txt"
    return {"id": task, "category": res.get("category"), "passed": bool(res.get("passed")),
            "checks_passed": sum(bool(c.get("passed")) for c in checks), "checks": len(checks),
            "failed": [c.get("name") for c in checks if not c.get("passed")],
            "grader_errors": res.get("grader_errors") or [], "exit_code": res.get("exit_code"),
            "timed_out": bool(res.get("timed_out")), "wall_s": res.get("wall_s"),
            "answer": answer.read_text(encoding="utf-8", errors="replace")[:2000] if answer.exists() else "",
            **engine_usage(run_dir / "home" / "neuronium" / "neuronium.db")}


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [r for r in rows if "passed" in r]
    by_cat: dict[str, list[bool]] = {}
    for r in graded:
        by_cat.setdefault(str(r.get("category")), []).append(r["passed"])
    return {"tasks": len(rows), "graded": len(graded), "passed": sum(r["passed"] for r in graded),
            "pass_rate": round(sum(r["passed"] for r in graded) / len(graded), 3) if graded else None,
            "checks_passed": sum(r["checks_passed"] for r in graded), "checks": sum(r["checks"] for r in graded),
            "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(by_cat.items())},
            **{k: sum(r.get(k) or 0 for r in graded) for k in ("model_calls", "input_tokens", "output_tokens",
                                                                "tool_calls")},
            "timed_out": sum(r.get("timed_out", False) for r in graded),
            "engines": dict(Counter(str(r.get("engine")) for r in graded if r.get("engine"))),  # as asked
            "modes": dict(Counter(r["modes"][-1] for r in graded if r.get("modes"))),  # as each task ran in the end
            "commits": dict(Counter(r["commit"] for r in graded if r.get("commit")))}  # the code the attempts ran


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="business_bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", required=True, help="a clone of github.com/erphq/business-bench")
    ap.add_argument("--python", default=sys.executable, help="the interpreter of the benchmark's runner and graders")
    ap.add_argument("--config", help="a JSON file merged into the engine's config (the model)")
    ap.add_argument("--tasks", default="", help="task ids, comma-separated (default: --n drawn with --seed)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default="auto", choices=["auto", "plan", "loop"])
    ap.add_argument("--timeout", type=int, help="seconds per task in place of the task's own limit")
    ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "business-bench-work"),
                    help="where the runner makes its opaque attempt folders: outside the clone, so that the folder "
                         "an agent works in does not sit beside the tasks and their reference answers")
    ap.add_argument("--label", required=True)
    a = ap.parse_args(argv)
    bench = Path(a.bench).resolve()
    link_adapter(bench)
    out = PILOT / f"business-bench-{a.label}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()} \
        if out.exists() else set()
    work = Path(a.work).resolve()
    if work == bench or bench in work.parents:
        raise SystemExit("business_bench: --work must be outside the benchmark's clone")
    work.mkdir(parents=True, exist_ok=True)
    env = runner_env(Path(a.config) if a.config else None, a.engine, work)
    # the settings the config changes and the code an attempt ran, kept with each attempt (the model's address is
    # not one of them): a pilot run in waves may span a fix
    harness = (json.loads(Path(a.config).read_text(encoding="utf-8")).get("harness") or {}) if a.config else {}
    commit = environment()["commit"]
    out.parent.mkdir(parents=True, exist_ok=True)
    for task in choose(bench, a.n, a.seed, a.tasks):
        if task in done:
            continue
        r = {**attempt(bench, a.python, task, a.label, env, a.timeout), "engine": a.engine, "timeout": a.timeout,
             "harness": harness, "commit": commit}
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{task}: {'PASS' if r.get('passed') else 'FAIL'} {r.get('checks_passed')}/{r.get('checks')} checks, "
              f"{r.get('model_calls')} model calls, {r.get('wall_s')} s", flush=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    path = out.with_suffix(".summary.json")
    # the environment is the one that wrote this summary; the code each attempt ran is in "commits"
    path.write_text(json.dumps({"pilot": f"business-bench-{a.label}", "environment": environment(),
                                "timeout": a.timeout, **summary(rows)}, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    # the whole results file, every run so far under this label, not only this call's tasks
    print(f"all {len(rows)} rows in {out.name}: " + json.dumps(summary(rows), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
