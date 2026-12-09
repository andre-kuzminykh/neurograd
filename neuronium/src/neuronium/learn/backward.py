"""The backward pass: feedback on a result becomes a textual gradient on every operation that produced it.

1. **Diagnose** (one call): which operation *caused* the problem, with evidence and one proposed edit — the
   causal step, not merely where the problem surfaced.
2. **Propagate**: walk the realized graph from the output back to its inputs. Each operation receives the
   feedback of what came after it, answers how its own output should have differed and how much it is to blame,
   and passes that on to the operations it read from (TextGrad over the executed graph).
3. **Recurse**: an operation that was a sub-agent or a skill ran its own graph in a child run — the gradient on
   that operation becomes the feedback for the child run, and the pass continues inside it. Learning is as
   recursive as solving.

Offline, the diagnosis is a stated heuristic (the first failed operation, else the one named, else the output)
and the gradient is the person's own words.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..skills.ir import SkillGraph
from ..util import as_text, clip

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..runctx import Ctx


@dataclass
class Grad:
    run_id: str
    op: str
    kind: str
    name: str
    skill: str | None
    version: int | None
    blame: float
    text: str
    depth: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def feedback_text(signal: dict[str, Any]) -> str:
    parts = [f"Reward: {signal.get('reward', 0.5):.2f} (0 = wrong, 1 = right)"]
    if signal.get("comment"):
        parts.append(f"Comment: {signal['comment']}")
    if signal.get("correction"):
        parts.append(f"The correct result should be:\n{clip(signal['correction'], 3000)}")
    return "\n".join(parts)


def backward(engine: "Engine", run_id: str, signal: dict[str, Any], ctx: "Ctx", *, depth: int = 0,
             max_depth: int = 3) -> dict[str, Any]:
    run = engine.runs.get(run_id) or {}
    realized = engine.runs.graph(run_id)
    if not realized:
        return {"run_id": run_id, "diagnosis": {}, "grads": []}
    graph = SkillGraph.from_dict(realized.get("graph") or {})
    states = realized.get("states") or {}
    task = run.get("task") or ""
    skill = run.get("skill")
    version = _skill_version(engine, run)
    fb = feedback_text(signal)
    offline = ctx.offline("gradient")
    budget = int(engine.workspace.config["learn"].get("max_gradients", 8))

    diagnosis = _diagnose(graph, states, task, run, fb, signal, ctx, offline)
    ctx.emit("learn.diagnosis", run=run_id, step=diagnosis.get("step"), source=diagnosis.get("source"),
             argument=clip(str(diagnosis.get("argument") or diagnosis.get("evidence") or ""), 300), depth=depth)

    order = [i for i in reversed(graph.topo()) if i in _ancestors(graph, graph.output) | {diagnosis.get("step")}]
    downstream: dict[str, str] = {graph.output: fb}
    if diagnosis.get("step") and diagnosis["step"] != graph.output:
        downstream[diagnosis["step"]] = fb + f"\nDiagnosis: {diagnosis.get('argument') or diagnosis.get('evidence') or ''}"
    grads: list[Grad] = []
    for op_id in order:
        if len(grads) >= budget:
            break
        note = downstream.get(op_id)
        op = graph.op(op_id)
        if not note or op is None:
            continue
        st = states.get(op_id) or {}
        if offline:
            blame = 1.0 if op_id == diagnosis.get("step") else (0.5 if op_id == graph.output else 0.2)
            text = signal.get("correction") or signal.get("comment") or ""
            if st.get("status") == "failed":
                text = (text + "\n" if text else "") + f"It failed: {st.get('error', '')}"
        else:
            try:
                data = ctx.ask_json("gradient", *prompts.gradient(
                    task, op.describe(), clip(_inputs(graph, op_id, states), 3000),
                    clip(as_text(st.get("output") or st.get("error") or ""), 3000), clip(note, 4000)))
                blame = max(0.0, min(1.0, float(data.get("blame", 0.0))))
                text = str(data.get("gradient") or "")
            except (ValueError, TypeError, AttributeError):
                blame, text = 0.0, ""
        grads.append(Grad(run_id, op_id, op.kind, op.label(), skill, version, round(blame, 3), text, depth))
        if text and blame > 0:
            for p in graph.preds(op_id):
                downstream[p] = (downstream.get(p, "") + f"\nFrom {op_id} ({op.label()}): {text}").strip()
    ctx.emit("learn.gradients", run=run_id, ops=len(grads), depth=depth)

    children: list[dict[str, Any]] = []
    if depth < max_depth:
        spawned = _children_by_op(engine, run_id)
        for g in grads:
            if g.kind in ("agent", "skill") and g.blame >= 0.3 and g.text:
                for child_id in spawned.get(g.op, []):
                    child_signal = {"reward": signal.get("reward", 0.5), "comment": g.text, "correction": ""}
                    children.append(backward(engine, child_id, child_signal, ctx, depth=depth + 1,
                                             max_depth=max_depth))
    return {"run_id": run_id, "diagnosis": diagnosis, "grads": [g.to_dict() for g in grads], "children": children}


def flatten(result: dict[str, Any]) -> list[dict[str, Any]]:
    out = list(result.get("grads") or [])
    for child in result.get("children") or []:
        out.extend(flatten(child))
    return out


def _diagnose(graph: SkillGraph, states: dict[str, Any], task: str, run: dict[str, Any], fb: str,
              signal: dict[str, Any], ctx: "Ctx", offline: bool) -> dict[str, Any]:
    failed = [i for i in graph.topo() if (states.get(i) or {}).get("status") == "failed"]
    named = signal.get("node") if signal.get("node") in graph.ids() else None
    fallback = {"step": named or (failed[0] if failed else graph.output), "source": "heuristic",
                "evidence": "the operation named in the feedback" if named else
                ("the first operation that failed" if failed else "the output operation")}
    if offline:
        return fallback
    listing = "\n".join(
        f"{op.describe()}\n   input: {clip(_inputs(graph, op.id, states), 500)}\n   "
        f"{(states.get(op.id) or {}).get('status', '?')}: "
        f"{clip(as_text((states.get(op.id) or {}).get('output') or (states.get(op.id) or {}).get('error') or ''), 500)}"
        for op in graph.ops)
    try:
        data = ctx.ask_json("diagnose", *prompts.diagnose(task, clip(listing, 9000),
                                                          clip(run.get("output") or "", 2000), fb))
    except ValueError:
        return fallback
    if not isinstance(data, dict) or data.get("step") not in graph.ids():
        return fallback
    data["source"] = "model"
    return data


def _ancestors(graph: SkillGraph, node: str) -> set[str]:
    seen: set[str] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(graph.preds(n, ("data", "cond", "error", "fallback")))
    return seen


def _inputs(graph: SkillGraph, op_id: str, states: dict[str, Any]) -> str:
    op = graph.op(op_id)
    parts = []
    if op is not None:
        body = op.prompt or op.task or (op.args and as_text(op.args)) or (op.inputs and as_text(op.inputs)) or ""
        if body:
            parts.append(f"template: {clip(as_text(body), 800)}")
    for p in graph.preds(op_id):
        out = (states.get(p) or {}).get("output")
        parts.append(f"{p}: {clip(as_text(out), 600)}")
    return "\n".join(parts) or "(the task)"


def _skill_version(engine: "Engine", run: dict[str, Any]) -> int | None:
    name = run.get("skill")
    if not name:
        return None
    for ev in engine.events.of_run(run["id"], ("skill.selected",)):
        if ev["data"].get("skill") == name:
            return ev["data"].get("version")
    sk = engine.skills.get(name)
    return sk.version if sk else None


def _children_by_op(engine: "Engine", run_id: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ev in engine.events.of_run(run_id, ("child.start",)):
        if ev.get("node") and ev["data"].get("child"):
            out.setdefault(ev["node"], []).append(ev["data"]["child"])
    return out
