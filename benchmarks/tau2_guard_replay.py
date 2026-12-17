"""Neuronium's check before an action (``harness.guard``), replayed on τ² conversations already recorded.

Each call a recorded conversation made to a tool that changes τ²'s database is put to the check again, with what
the check would have read at that moment in a Neuronium run: the policy and the conversation before the customer's
latest message as the context, the task of that turn, the steps the turn had taken with what they returned, and
the call itself. The verdict is scored against the task's expected actions, matched as τ²'s grader matches them:
a call that is one of them should run, any other call should be held back. A full conversation costs a dollar or
so; a check costs a fraction of a cent, so the check can be measured on many calls, from both arms of a pilot and
from τ²'s published runs, without running a conversation again.

    VENV/bin/python -m benchmarks.tau2_guard_replay --config CONF/model.json --pilot ab2-gpt-4.1-mini
    VENV/bin/python -m benchmarks.tau2_guard_replay --config CONF/model.json --published --held-out

``--held-out``: only tasks outside the A/B pilot's ten, which the check was designed on. A call the task expects
can still be one the policy forbids at that moment (made before the customer confirmed it); the report lists each
call it held back, with the check's reason and what it said to do instead, so such a case can be told from a wrong
block. ``--checklist``: the check judges by the checklist a model makes once from the policy (``harness.rules``),
as the driver's ``--checklist`` has it, kept beside the reports and read again by the next replay.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

from . import tau2_agent
from .tau2_agent import ARMS, load_config, price, side_totals, tally, turn_context, turn_task
from .tau2_guard_prompts import VARIANTS
from .tau2_regrade import PILOT_TASKS, RUNS


def _role(message: dict[str, Any]) -> str:
    return str(message.get("role") or "")


def notes(message: dict[str, Any]) -> list[tuple[str, str]]:
    """What one message adds to the conversation a Neuronium turn reads (``NeuroniumAgent._note``)."""
    out = [("agent calls", f"{c['name']} {json.dumps(c.get('arguments') or {}, ensure_ascii=False)}")
           for c in message.get("tool_calls") or []]
    if message.get("content"):
        out.append((tau2_agent.speaker(_role(message), bool(message.get("error"))), str(message["content"])))
    return out


def write_calls(messages: list[dict[str, Any]], writes: set[str]) -> Iterator[dict[str, Any]]:
    """Each call of a tool in ``writes``, with what a check before it would read: the turn's customer message, the
    conversation before it, and the steps of the turn so far as (name, args, text, ok); ``failed``: the tool
    refused it (a booking whose payments did not add up), so it changed nothing whatever a check said."""
    refused = {str(m.get("id")) for m in messages if _role(m) == "tool" and m.get("error")}
    entries: list[tuple[str, str]] = []
    latest, before, steps = "", [], []
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    for m in messages:
        if _role(m) == "user":
            latest, before, steps = str(m.get("content") or ""), list(entries), []
        for c in m.get("tool_calls") or []:
            args = dict(c.get("arguments") or {})
            if c["name"] in writes and latest:
                yield {"message": latest, "before": before, "steps": list(steps), "tool": c["name"], "args": args,
                       "failed": str(c.get("id")) in refused}
            pending[str(c.get("id"))] = (c["name"], args)
        if _role(m) == "tool":
            name, args = pending.pop(str(m.get("id")), (str(m.get("name") or "?"), {}))
            text = str(m.get("content") or "")
            steps.append((name, args, text, not m.get("error")))
        entries += notes(m)


def expected(task: dict[str, Any], tool: str, args: dict[str, Any]) -> bool:
    """Whether a call is one of the task's expected actions (``Action.compare_with_tool_call``)."""
    for a in (task.get("evaluation_criteria") or {}).get("actions") or []:
        if a.get("name") != tool:
            continue
        keys = a.get("compare_args")
        keys = list(args) if keys is None else keys
        if not keys or {k: v for k, v in args.items() if k in keys} == \
                {k: v for k, v in (a.get("arguments") or {}).items() if k in keys}:
            return True
    return False


def sources(a: argparse.Namespace, root: Path) -> Iterator[tuple[str, str, int, list[dict[str, Any]]]]:
    """(source, task id, trial, messages) of each conversation asked for."""
    for label in a.pilot:
        for arm in ARMS:
            arm_dir = tau2_agent.PILOT / f"tau2-{a.domain}-{label}-{arm}"
            for f in sorted(arm_dir.glob("*.json"), key=lambda p: (len(p.stem), p.stem)):
                sim = json.loads(f.read_text(encoding="utf-8"))
                tid = str(sim.get("task_id") or "")  # telecom's ids are not file names: the file holds the id
                yield f"{label}-{arm}", tid if tid and tau2_agent.file_name(tid) == f.stem != tid else f.stem, 0, \
                    sim.get("messages") or []
    if a.published:
        path = Path(a.runs) if Path(a.runs).exists() else root / "data" / "tau2" / "results" / "final" / a.runs
        seen: dict[str, int] = {}
        for sim in json.loads(path.read_text(encoding="utf-8"))["simulations"]:
            tid = str(sim["task_id"])
            if seen.get(tid, 0) >= a.trials:
                continue
            seen[tid] = seen.get(tid, 0) + 1
            yield "published", tid, seen[tid] - 1, sim.get("messages") or []


def main(argv: list[str] | None = None) -> dict[str, Any]:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    ap = argparse.ArgumentParser(prog="tau2_guard_replay", description=__doc__.split("\n\n")[0])
    ap.add_argument("--tau2", default=os.path.join(os.environ.get("TAU2_WORK", os.path.expanduser("~/tau2-ab")),
                                                   "tau2-bench"), help="the τ² checkout (its tasks, its runs)")
    ap.add_argument("--domain", default="airline", choices=["airline"])
    ap.add_argument("--config", required=True, help="Neuronium's config, as tau2_agent takes it (the model)")
    ap.add_argument("--pilot", action="append", default=[], help="a pilot's label: both arms' conversations")
    ap.add_argument("--published", action="store_true", help="τ²'s published runs (--runs)")
    ap.add_argument("--runs", default=RUNS, help="a file of data/tau2/results/final, or a path")
    ap.add_argument("--trials", type=int, default=1, help="published runs of each task to replay")
    ap.add_argument("--tasks", default="", help="only these task ids, comma-separated")
    ap.add_argument("--held-out", action="store_true", help="only tasks outside the pilot's ten")
    ap.add_argument("--variant", action="append", default=[],
                    help=f"the check's instructions, each tried on every call: {', '.join(VARIANTS)} (default engine)")
    ap.add_argument("--checklist", action="store_true", help="the check judges by a checklist made once from the "
                    "policy, as the driver's --checklist")
    ap.add_argument("--budget", type=float, default=0.5, help="dollars: stops before a check would pass it")
    ap.add_argument("--label", default="", help="the report's name (default: the sources)")
    ap.add_argument("--prices", help="a JSON file of prices LiteLLM's table lacks, as tau2_agent takes it")
    a = ap.parse_args(argv)
    if not a.pilot and not a.published:
        raise SystemExit("tau2_guard_replay: give --pilot LABEL or --published")
    variants = a.variant or ["engine"]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"tau2_guard_replay: unknown variant {', '.join(unknown)}; known: {', '.join(VARIANTS)}")

    import litellm
    from tau2.runner import build_environment

    from neuronium import Engine
    from neuronium import prompts as engine_prompts
    from neuronium.skills.ir import Edge, Op, SkillGraph
    from neuronium.skills.runtime import OpState, Outcome
    from neuronium.runctx import CONTEXT_TOKENS
    from neuronium.tools.base import Tool
    from neuronium.util import head_tail

    from .common import engine_env

    root = Path(a.tau2).expanduser()
    tasks = {str(t["id"]): t for t in json.loads(
        (root / "data" / "tau2" / "domains" / a.domain / "tasks.json").read_text(encoding="utf-8"))}
    only = {t.strip() for t in a.tasks.split(",") if t.strip()}
    skip = set(PILOT_TASKS.split(",")) if a.held_out else set()
    table = {**litellm.model_cost, **(json.loads(Path(a.prices).read_text(encoding="utf-8")) if a.prices else {})}
    env = build_environment(a.domain)
    policy = env.get_policy()
    writes = {t.name for t in env.get_tools() if env.tools.tool_mutates_state(t.name)}
    label = a.label or "+".join(a.pilot + (["published"] if a.published else []))
    engine_guard = engine_prompts.guard

    def instructions(variant: str) -> Any:
        system = VARIANTS[variant]
        if system is None:
            return engine_guard

        def guard(task: str, action: str, description: str = "", evidence: str = "",
                  conditions: list[str] | None = None) -> tuple[str, str]:
            return system, engine_guard(task, action, description, evidence, conditions)[1]
        return guard

    calls: list[dict[str, Any]] = []
    stopped = ""
    by_model: dict[str, dict[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="tau2-guard-replay-") as home:
        engine = Engine(Path(home), config=load_config(a.config), env=engine_env())
        for tool in env.get_tools():  # the descriptions the check reads, as the τ² driver registers the tools
            spec = tool.openai_schema["function"]
            engine.tools.add(Tool(spec["name"], spec.get("description") or "", spec.get("parameters") or {},
                                  lambda args, _ctx: "", risk="write", source="tau2"))
        # as a run clips the context given with its task (Engine.run): twice its token limit in characters
        # Regression: the limit was read from the config alone, whose default became 0 (the loop's limit from the
        # model's window): every check would have read two characters of the policy and the conversation
        limit = int(engine.workspace.config["harness"].get("context_tokens") or CONTEXT_TOKENS) * 2
        spent, each = 0.0, 0.0
        try:
            for source, tid, trial, messages in sources(a, root):
                if (only and tid not in only) or tid in skip or tid not in tasks:
                    continue
                for point in write_calls(messages, writes):
                    if stopped or spent + 2 * each * len(variants) > a.budget:  # twice the dearest: prompts grow
                        stopped = stopped or f"the next check could pass the budget of ${a.budget}"
                        break
                    harness = {**engine.workspace.config["harness"], "guard": sorted(writes),  # as the driver's
                               "_context": head_tail(turn_context(policy, point["before"]), limit),
                               "_context_title": "Context given with the task",
                               **({"rules": policy, "checklist_dir": str(
                                   tau2_agent.PILOT / f"tau2-{a.domain}-guard-replay-checklists")}
                                  if a.checklist else {})}
                    task = turn_task(point["message"])
                    graph, states, prev = SkillGraph([], [], ""), {}, None
                    for i, (name, args, text, ok) in enumerate(point["steps"], 1):
                        oid = f"t{i}"
                        graph.ops.append(Op(oid, "tool", name=name, tool=name, args=dict(args)))
                        if prev:
                            graph.edges.append(Edge(prev, oid))
                        states[oid] = OpState("done" if ok else "failed", text if ok else None,
                                              "" if ok else f"ERROR: {text}", attempts=1)
                        prev = oid
                    wanted = expected(tasks[tid], point["tool"], point["args"])
                    for variant in variants:
                        ctx = engine.open_run(task, kind="agent", task_type="tau2", harness=harness, record=False)
                        evidence = engine.agent.evidence(Outcome("running", None, graph, states), ctx)
                        engine_prompts.guard = instructions(variant)
                        try:
                            held, _instead = engine.agent.guard(point["tool"], point["args"], task, ctx, evidence)
                        finally:
                            engine_prompts.guard = engine_guard
                        [event] = engine.events.of_run(ctx.run_id, ("guard",))
                        for ev in engine.events.of_run(ctx.run_id, ("llm.result",)):  # what the provider reported
                            d = ev["data"]
                            tally(by_model, str(d.get("model") or ""), int(d.get("input") or 0),
                                  int(d.get("cached") or 0), int(d.get("output") or 0))
                        cost = price(by_model, table)
                        if cost is None:  # a budget it cannot count is no budget: stop after this call
                            stopped = f"no price for {', '.join(sorted(by_model))}: give one with --prices"
                        else:
                            each, spent = max(each, cost - spent), cost
                        calls.append({"variant": variant, "source": source, "task": tid, "trial": trial,
                                      "tool": point["tool"], "args": point["args"], "expected": wanted,
                                      "failed": point["failed"], "allowed": not held,
                                      "reason": event["data"].get("reason") or "",
                                      **({"instead": event["data"]["instead"]} if event["data"].get("instead")
                                         else {})})
                        c = calls[-1]
                        mark = "--  " if c["failed"] else "ok  " if c["allowed"] == wanted else "MISS"
                        print(f"{mark} {variant} {source} {tid}#{trial} {c['tool']} "
                              f"{json.dumps(c['args'], ensure_ascii=False)[:80]} expected={wanted} "
                              f"allowed={c['allowed']}: {c['reason'][:150]}", flush=True)
                if stopped:
                    break
        finally:
            engine_prompts.guard = engine_guard
            engine.close()
    usage = side_totals(by_model)

    def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Calls the tool refused changed nothing: counted apart, not scored."""
        good = [c for c in rows if c["expected"] and not c["failed"]]
        bad = [c for c in rows if not c["expected"] and not c["failed"]]
        refused = [c for c in rows if c["failed"]]
        return {"calls": len(rows), "expected": len(good), "expected_allowed": sum(c["allowed"] for c in good),
                "unexpected": len(bad), "unexpected_held": sum(not c["allowed"] for c in bad),
                "refused_by_the_tool": len(refused), "refused_held": sum(not c["allowed"] for c in refused)}

    report: dict[str, Any] = {
        "label": label, "domain": a.domain, "held_out": a.held_out, "tasks": sorted(only), "trials": a.trials,
        "variants": variants, "checklist": a.checklist, "stopped": stopped,
        "by_variant": {v: {"all": score([c for c in calls if c["variant"] == v]),
                           "by_source": {s: score([c for c in calls if c["variant"] == v and c["source"] == s])
                                         for s in sorted({c["source"] for c in calls})}} for v in variants},
        "model_calls": usage["calls"], "input_tokens": usage["input"], "cached_tokens": usage["cached"],
        "output_tokens": usage["output"], "by_model": by_model, "cost": price(by_model, table),
        "calls_checked": calls}
    tau2_agent.PILOT.mkdir(parents=True, exist_ok=True)
    out = tau2_agent.PILOT / f"tau2-{a.domain}-guard-replay-{label}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{label}: {len(calls) // len(variants)} write calls, each checked by {', '.join(variants)}; "
          f"cost ${report['cost']}" + (f"; stopped: {stopped}" if stopped else ""))
    for v in variants:
        t = report["by_variant"][v]["all"]
        print(f"  {v:10} expected calls allowed {t['expected_allowed']}/{t['expected']}, unexpected calls held back "
              f"{t['unexpected_held']}/{t['unexpected']} (calls the tool refused: held {t['refused_held']}/"
              f"{t['refused_by_the_tool']})")
    print(f"report: {out}")
    return report


if __name__ == "__main__":
    main()
