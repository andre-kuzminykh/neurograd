"""The rules' tests (``--rules-code``, ``harness.guard_code``), written from τ²'s train split and put to its expected
actions before a run counts.

A test may only stop a call, and one that stops a call the task expects costs the task. Each task of a split is
played from its expected actions on τ²'s own database, in order, and before each expected call that changes the
database every test kept for that tool is evaluated on the call's arguments and the results of the calls before
it, as the check before the action evaluates it. A test that comes out false there would have held back a call the
task needs: a false hold. ``--reads diligent`` (the default) first makes every read the call's arguments and the
results so far can fill, as an agent that looks before it acts would; ``expected`` uses only the task's own reads.

    VENV/bin/python -m benchmarks.tau2_rules_check --domain airline --label L --config CONF/model.json --write --prune
    VENV/bin/python -m benchmarks.tau2_rules_check --domain airline --label L

``--write`` (the only part that calls a model: the reader of the rules once, then one call per tool) has Neuronium
make the policy's checklist and write each checked tool's tests now, from the results of the first train task that
calls the tool, played up to that call, and keeps them where the label's conversations read them; ``--handoff`` as
the driver's. ``--prune`` sets each test that comes out false on an expected call to null in the kept file, with
the case that showed it, and checks again. The split is τ²'s train split by default: the tasks a fix may be read
from. The report goes to ``<label>-rules-check.json`` beside the label's results.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Iterator

from . import tau2_agent
from .common import engine_env

SCALARS = (str, int, float, bool)


def kept_tests(folder: Path) -> dict[str, list[dict[str, Any]]]:
    """The tests kept for a label, by tool, from its checklists' folder (``*.code.*.json``)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.code.*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for i, item in enumerate(data.get("tests") or []):
            if isinstance(item, dict) and item.get("test"):
                out.setdefault(str(data.get("tool") or ""), []).append(
                    {"condition": str(item.get("condition") or ""), "test": str(item["test"]), "file": path.name,
                     "index": i})
    return out


def known_values(args: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """What an agent could fill a read's arguments with: the plain fields of the results so far, then the call's."""
    known: dict[str, Any] = {}
    for r in records:
        try:
            result = json.loads(r["result"]) if isinstance(r["result"], str) else r["result"]
        except ValueError:
            continue
        if isinstance(result, dict):
            known.update({k: v for k, v in result.items() if isinstance(v, SCALARS)})
    known.update({k: v for k, v in args.items() if isinstance(v, SCALARS)})
    return known


def play(domain: str, task: Any, reads: str = "diligent") -> Iterator[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    """Each expected call of ``task`` that changes the database, as (tool, arguments, the records before it), the
    task's expected actions run in order on τ²'s database, and before each such call, with ``reads`` diligent,
    every read its arguments and the results so far can fill."""
    from tau2.data_model.message import ToolCall
    from tau2.runner import build_environment

    env = build_environment(domain)
    state = getattr(task, "initial_state", None)
    if state is not None:
        env.set_state(state.initialization_data, state.initialization_actions, state.message_history or [])
    names = set(env.tools.get_tools())
    readers = [t for t in env.get_tools() if not env.tools.tool_mutates_state(t.name)]
    records: list[dict[str, Any]] = []

    def call(name: str, arguments: dict[str, Any]) -> None:
        msg = env.get_response(ToolCall(id=f"check_{len(records)}", name=name, arguments=arguments,
                                        requestor="assistant"))
        if not msg.error:
            records.append({"tool": name, "args": dict(arguments), "result": msg.content})

    for action in (task.evaluation_criteria.actions if task.evaluation_criteria else None) or []:
        name, arguments = action.name, dict(action.arguments or {})
        if name not in names:
            continue
        if env.tools.tool_mutates_state(name):
            if reads == "diligent":
                known = known_values(arguments, records)
                for tool in readers:
                    need = list((tool.openai_schema["function"].get("parameters") or {}).get("required") or [])
                    if not need or any(k not in known for k in need):
                        continue
                    fill = {k: known[k] for k in need}
                    if not any(r["tool"] == tool.name and r["args"] == fill for r in records):
                        call(tool.name, fill)
            yield name, arguments, list(records)
        call(name, arguments)


def check(domain: str, split: str, tests: dict[str, list[dict[str, Any]]], reads: str) -> dict[str, Any]:
    from neuronium.agent.rulecode import evaluate
    from tau2.runner import get_tasks

    calls: list[dict[str, Any]] = []
    for task in get_tasks(domain, task_split_name=split):
        for name, arguments, records in play(domain, task, reads):
            verdicts = []
            for t in tests.get(name, []):
                value, why = evaluate(t["test"], arguments, records)
                verdicts.append({**t, "holds": value, **({"why": why} if why else {})})
            calls.append({"task": str(task.id), "action": name, "args": arguments, "tests": verdicts})
    verdicts = [v for c in calls for v in c["tests"]]
    false = [{"task": c["task"], "action": c["action"], "args": c["args"], "condition": v["condition"],
              "test": v["test"], "file": v["file"], "index": v["index"]}
             for c in calls for v in c["tests"] if v["holds"] is False]
    return {"tools_with_tests": {k: len(v) for k, v in sorted(tests.items())},
            "expected_calls": len(calls), "expected_calls_tested": sum(1 for c in calls if c["tests"]),
            "verdicts": {"held": sum(v["holds"] is True for v in verdicts),
                         "false": sum(v["holds"] is False for v in verdicts),
                         "undecided": sum(v["holds"] is None for v in verdicts)},
            "calls_held_back": len({(f["task"], f["action"], json.dumps(f["args"], sort_keys=True)) for f in false}),
            "false_holds": false}


def write(domain: str, split: str, config: dict[str, Any], folder: Path, handoff: bool
          ) -> tuple[dict[str, int], list[str]]:
    """The policy's checklist and each checked tool's tests, made by Neuronium as a conversation's first check
    would make them (the same tools, guard list, rules, models and folder: the same keys), from the records of the
    first task of ``split`` that calls the tool, played up to that call; a tool no task calls gets the records of
    the task with the most. Returns the tests written, by tool, and why any could not be (the model's words)."""
    from neuronium import Engine
    from neuronium.tools.base import Tool
    from neuronium.util import canonical_json
    from tau2.runner import build_environment, get_tasks

    env = build_environment(domain)
    changes = sorted(t.name for t in env.get_tools() if env.tools.tool_mutates_state(t.name))
    guard = sorted(set(changes) | {t.name for t in env.get_tools() if handoff and tau2_agent.HANDOFF.match(t.name)})
    tasks = list(get_tasks(domain, task_split_name=split))
    examples: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    most: list[dict[str, Any]] = []
    for task in tasks:
        for name, arguments, records in play(domain, task):
            examples.setdefault(name, (arguments, records))
            if len(records) > len(most):
                most = records
    written: dict[str, int] = {}
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tau2-rules-") as home:
        engine = Engine(Path(home), config=config, env=engine_env())
        try:
            names = []
            for tool in env.get_tools():  # as the bridge adds them (NeuroniumAgent): the checklist's key needs them
                spec = tool.openai_schema["function"]
                engine.tools.add(Tool(spec["name"], spec.get("description") or "",
                                      spec.get("parameters") or {"type": "object", "properties": {}},
                                      lambda args, _ctx: "", risk="write", source="tau2"))
                names.append(spec["name"])
            for name in guard:
                arguments, records = examples.get(name, ({}, most))
                harness = {"_tools": names, "guard": guard, "rules": env.get_policy(), "checklist_dir": str(folder),
                           "guard_code": True, "_records": records}
                ctx = engine.open_run(f"write the tests of {name}", record=False, harness=harness)
                try:
                    key, made = engine.agent.rules_checklist(ctx)
                    conditions = (made["general"] + made["tools"].get(name, [])) if made else []
                    action = f"{name} {canonical_json(arguments)}" if name in examples else \
                        f"{name} (no task of this split calls it)"
                    tests = engine.agent.rule_tests(name, action, key, conditions, ctx) if conditions else None
                    written[name] = sum(1 for t in tests or [] if t.get("test"))
                    for ev in engine.events.of_run(ctx.run_id, ("guard.checklist", "guard.code")):
                        why = ev["data"].get("error")
                        if why and f"{name}: {why}" not in errors:
                            errors.append(f"{ev['data'].get('tool') or 'checklist'}: {why}")
                finally:
                    engine.close_run(ctx, "ok")
        finally:
            engine.close()
    return written, sorted(set(errors))


def prune(folder: Path, false: list[dict[str, Any]]) -> int:
    """Each test that came out false on an expected call set to null in its file, with the case; how many."""
    by_file: dict[str, dict[int, dict[str, Any]]] = {}
    for f in false:
        by_file.setdefault(f["file"], {}).setdefault(f["index"], f)
    n = 0
    for name, cases in by_file.items():
        path = folder / name
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, f in cases.items():
            item = data["tests"][i]
            if item.get("test"):
                item.update(test=None, pruned=f"false on train task {f['task']}: {f['action']} "
                                              f"{json.dumps(f['args'], ensure_ascii=False)[:160]}", was=f["test"])
                n += 1
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return n


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--label", required=True, help="the label whose conversations read the tests (--rules-code)")
    ap.add_argument("--split", default="train", help="τ²'s split whose expected actions are played (train)")
    ap.add_argument("--reads", default="diligent", choices=["diligent", "expected"])
    ap.add_argument("--write", action="store_true", help="write the checklist and the tests now (calls the model)")
    ap.add_argument("--config", help="with --write: Neuronium's config, as the driver's")
    ap.add_argument("--handoff", action="store_true", help="with --write: the hand-off is checked too, as the driver's")
    ap.add_argument("--prune", action="store_true", help="set each test false on an expected call to null")
    a = ap.parse_args(argv)
    if a.write and not a.config:
        raise SystemExit("tau2_rules_check: --write needs --config")
    base = f"tau2-{a.domain}-{a.label}"
    folder = tau2_agent.PILOT / f"{base}-checklists"
    report: dict[str, Any] = {"domain": a.domain, "label": a.label, "split": a.split, "reads": a.reads}
    if a.write:
        report["written"], report["errors"] = write(a.domain, a.split, tau2_agent.load_config(a.config), folder,
                                                    a.handoff)
        print(f"tests written, by tool: {report['written']}", flush=True)
        for e in report["errors"][:5]:
            print(f"  could not write: {e}", flush=True)
    tests = kept_tests(folder)
    if not tests:
        raise SystemExit(f"tau2_rules_check: no tests in {folder}: write them with --write, or run --rules-code")
    report.update(check(a.domain, a.split, tests, a.reads))
    if a.prune and report["false_holds"]:
        report["pruned"] = prune(folder, report["false_holds"])
        report["before_pruning"] = {k: report[k] for k in ("verdicts", "calls_held_back", "false_holds")}
        report.update(check(a.domain, a.split, kept_tests(folder), a.reads))
    (tau2_agent.PILOT / f"{base}-rules-check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
    shown = report.get("before_pruning") or report
    print(f"{a.domain} {a.split}: {report['expected_calls']} expected calls that change the database, "
          f"{report['expected_calls_tested']} with tests; tests held {shown['verdicts']['held']}, undecided "
          f"{shown['verdicts']['undecided']}, false {shown['verdicts']['false']} ({shown['calls_held_back']} "
          "expected calls would have been held back)", flush=True)
    for f in shown["false_holds"][:20]:
        print(f"  false hold: task {f['task']} {f['action']} {json.dumps(f['args'])[:120]}\n"
              f"    {f['condition']}\n    {f['test']}", flush=True)
    if "pruned" in report:
        print(f"pruned {report['pruned']} tests; now false {report['verdicts']['false']}, held "
              f"{report['verdicts']['held']}, undecided {report['verdicts']['undecided']}", flush=True)
    return report


if __name__ == "__main__":
    main()
