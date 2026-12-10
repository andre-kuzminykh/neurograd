"""Published τ² runs, scored again by the τ² commit a pilot runs on: a baseline graded like the pilot's own rows.

τ² ships the conversations behind its published results. Their rewards were given by the τ² of their day; the
airline's tasks and grader have changed since (in airline task 2, all four published GPT-4.1 mini runs that passed
sent the customer a $50 certificate, which the pinned commit's database check fails). This replays each published
conversation on the installed τ²'s environment and grades it with its evaluator, offline: the database is
replayed, and what the customer had to be told is matched as substrings, as ``tau2_agent`` does by default.

    VENV/bin/python -m benchmarks.tau2_regrade --tau2 ~/tau2-ab/tau2-bench     # in the venv τ² is installed in

By default it scores GPT-4.1 mini's airline runs (GPT-4.1 as the customer, four runs of each of the 50 tasks) and
reports them over all tasks and over the A/B pilot's ten.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

RUNS = "gpt-4.1-mini-2025-04-14_airline_base_gpt-4.1-2025-04-14_4trials.json"
PILOT_TASKS = "2,16,18,19,22,24,25,29,35,45"  # the A/B pilot's draw: test split, seed 1, outside the dev set


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tau2", default=os.path.join(os.environ.get("TAU2_WORK", os.path.expanduser("~/tau2-ab")),
                                                   "tau2-bench"), help="the τ² checkout the pilot ran on")
    ap.add_argument("--runs", default=RUNS, help="a file of data/tau2/results/final, or a path")
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--tasks", default=PILOT_TASKS, help="task ids reported on their own, comma-separated")
    a = ap.parse_args(argv)

    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.evaluator.evaluator_communicate import CommunicateScoring

    root = Path(a.tau2).expanduser()
    runs = Path(a.runs) if Path(a.runs).exists() else root / "data" / "tau2" / "results" / "final" / a.runs
    tasks_file = root / "data" / "tau2" / "domains" / a.domain / "tasks.json"
    tasks = {str(t["id"]): Task.model_validate(t) for t in json.loads(tasks_file.read_text(encoding="utf-8"))}
    published, rescored, errors = defaultdict(list), defaultdict(list), []
    for raw in json.loads(runs.read_text(encoding="utf-8"))["simulations"]:
        tid = str(raw["task_id"])
        published[tid].append((raw.get("reward_info") or {}).get("reward") == 1.0)
        try:
            reward = evaluate_simulation(SimulationRun.model_validate(raw), tasks[tid], EvaluationType.ALL,
                                         solo_mode=False, domain=a.domain, strict_replay=False,
                                         communicate_scoring=CommunicateScoring(scorer="substring")).reward
        except Exception as exc:  # a run that cannot be replayed counts as failed, and is listed
            errors.append(f"{tid}: {type(exc).__name__}: {exc}"[:300])
            reward = 0.0
        rescored[tid].append(reward == 1.0)

    ids = [t.strip() for t in a.tasks.split(",") if t.strip()]
    report: dict = {"runs": runs.name, "errors": errors}
    for name, by in (("published", published), ("rescored", rescored)):
        every = [x for t in sorted(by) for x in by[t]]
        chosen = [x for t in ids for x in by.get(t, [])]
        report[name] = {"tasks": len(by), "passed": sum(every), "runs": len(every),
                        "pass_rate": round(sum(every) / len(every), 3) if every else None,
                        "chosen": {"passed": sum(chosen), "runs": len(chosen)},
                        "by_task": {t: f"{sum(by.get(t, []))}/{len(by.get(t, []))}" for t in ids}}
        print(f"{name:9} {sum(every)}/{len(every)} runs passed ({report[name]['pass_rate']}); tasks {a.tasks}: "
              f"{sum(chosen)}/{len(chosen)}  " + " ".join(f"{t}:{v}" for t, v in report[name]["by_task"].items()))
    if errors:
        print(f"{len(errors)} runs could not be replayed and count as failed:", *errors[:5], sep="\n  ")
    return report


if __name__ == "__main__":
    main()
