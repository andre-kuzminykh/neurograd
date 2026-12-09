"""The tool loop: the model calls tools until the task is done (the dynamic, ReAct-style mode).

Good for exploratory work — code, files, systems — where the next step depends on what the last one
found. Every call still goes through the registry (policy, approvals, trace), independent read-only calls
run in parallel, ``delegate`` spawns a sub-agent, matching skills appear as tools, and the transcript is
kept small: old tool outputs are elided by rule first, then the middle is summarized by a model only when
it is still too long. The loop's trajectory is recorded as a realized graph, like a plan's, so learning and
skill crystallization treat both modes the same way.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from .. import prompts
from ..events import BudgetExceeded
from ..models.base import Message, ToolCall, ToolSpec
from ..skills.ir import Edge, Op, SkillGraph
from ..skills.runtime import OpState, Outcome
from ..util import as_text, canonical_json, clip, estimate_tokens, head_tail

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx
    from .recursive import Agent

DELEGATE = ToolSpec(
    "delegate",
    "Hand a self-contained sub-task to a new sub-agent with its own context; returns its result. Use it for "
    "complex independent parts, never for the whole task unchanged.",
    {"type": "object", "properties": {
        "task": {"type": "string", "description": "the sub-task, self-contained"},
        "context": {"type": "string", "description": "only what the sub-agent needs to know"}},
     "required": ["task"]})

KEEP_RECENT_TOOL_RESULTS = 6
ELIDE_ABOVE = 1500
ELIDE_BATCH = 4  # old outputs are shortened four at a time: every rewrite of earlier text costs the prompt cache


class ToolLoop:
    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(self, task: str, context: str, ctx: "Ctx") -> Outcome:
        e = self.agent.engine
        max_depth = int(ctx.h("max_depth", 1))
        tools = self.agent.tools_for(task, ctx)
        # the tools render first in a request: the stable ones lead, in name order, and what is chosen for this
        # task (delegation, matching skills) follows, so a provider's prompt cache keeps serving the prefix
        specs = [t.spec() for t in tools]
        if ctx.depth < max_depth:
            specs.append(DELEGATE)
        skill_tools: dict[str, str] = {}
        skill_specs: list[ToolSpec] = []
        for hit in e.skill_rag.search(task, k=4, exclude=ctx.skills, model=e.model_name()):
            sk = hit.skill  # the best seeds, and the skills the graph says they need or run with
            if hit.relevance >= 0.3 or hit.via == "graph":
                name = f"skill__{sk.name}"[:64].replace("-", "_")
                skill_tools[name] = sk.name
                skill_specs.append(ToolSpec(name, f"Run the learned skill '{sk.name}': {sk.description}",
                                            {"type": "object", "properties": {"task": {"type": "string"}},
                                             "required": ["task"]}))
        specs += sorted(skill_specs, key=lambda t: t.name)
        messages = [Message("system", prompts.loop_system(ctx.depth, max_depth)),
                    Message("user", prompts.loop_task(task, context))]
        graph = SkillGraph([], [], "")
        states: dict[str, OpState] = {}
        seen: Counter[str] = Counter()
        prev: str | None = None
        for _ in range(int(ctx.h("max_turns", 12))):
            self._elide(messages, int(ctx.h("context_tokens", 24000)))
            self._compact(messages, ctx)
            resp = ctx.call("loop", messages=messages, tools=specs)
            if not resp.tool_calls:  # an answer cut off at the output limit is asked to go on (Ctx.continued)
                return self._finish(graph, states, prev, ctx.continued("loop", messages, resp).strip(),
                                    "final answer")
            messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls))
            results = self._call_all(resp.tool_calls, ctx, skill_tools)
            stuck = False
            for call, (text, ok) in zip(resp.tool_calls, results):
                messages.append(Message("tool", text, tool_call_id=call.id, name=call.name))
                oid = f"t{len(graph.ops) + 1}"
                graph.ops.append(_op(oid, call, skill_tools))
                if prev:
                    graph.edges.append(Edge(prev, oid))
                states[oid] = OpState("done" if ok else "failed", text if ok else None, "" if ok else text,
                                      attempts=1)
                prev = oid
                sig = call.name + canonical_json(call.arguments)
                seen[sig] += 1
                stuck = stuck or seen[sig] >= 3
            if stuck:
                ctx.emit("loop.stuck")
                messages.append(Message("user", "You are repeating a call with the same arguments. Use the results "
                                                "you already have, try a different approach, or give the final answer."))
        ctx.emit("loop.turn_limit", turns=int(ctx.h("max_turns", 12)))
        messages.append(Message("user", "The turn limit is reached. Give the best final answer now from what you "
                                        "have, and say plainly what is unfinished."))
        resp = ctx.call("loop", messages=messages)
        return self._finish(graph, states, prev, ctx.continued("loop", messages, resp).strip(),
                            "answer at the turn limit")

    # -- helpers ---------------------------------------------------------------------------------------------
    def _finish(self, graph: SkillGraph, states: dict[str, OpState], prev: str | None, text: str, name: str
                ) -> Outcome:
        oid = f"t{len(graph.ops) + 1}"
        graph.ops.append(Op(oid, "llm", name=name, prompt="(the loop's final answer)"))
        if prev:
            graph.edges.append(Edge(prev, oid))
        states[oid] = OpState("done", text, attempts=1)
        graph.output = oid
        return Outcome("ok", text, graph, states)

    def _call_all(self, calls: list[ToolCall], ctx: "Ctx", skill_tools: dict[str, str]) -> list[tuple[str, bool]]:
        e = self.agent.engine
        reads = all((e.tools.get(c.name) is not None and e.tools.get(c.name).risk == "read") for c in calls)  # type: ignore[union-attr]
        if reads and len(calls) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
                return [f.result() for f in [pool.submit(self._call, c, ctx, skill_tools) for c in calls]]
        return [self._call(c, ctx, skill_tools) for c in calls]

    def _call(self, call: ToolCall, ctx: "Ctx", skill_tools: dict[str, str]) -> tuple[str, bool]:
        e = self.agent.engine
        ctx.budget.charge_op()
        args = call.arguments if isinstance(call.arguments, dict) else {}
        try:
            if call.name == "delegate":
                if ctx.depth >= int(ctx.h("max_depth", 1)):
                    return "ERROR: delegation is not available at this depth; do the work yourself", False
                result = self.agent.run_child(str(args.get("task") or ""), ctx, context=str(args.get("context") or ""))
                return (result.text(), True) if result.ok else (f"ERROR: sub-agent failed: {result.error}", False)
            if call.name in skill_tools:
                out = self.agent.call_skill(skill_tools[call.name], {"task": str(args.get("task") or "")}, ctx)
                return as_text(out), True
            res = e.tools.call(call.name, args, ctx=ctx, approver=e.approver)
            return res.text(), res.ok
        except BudgetExceeded:
            raise
        except Exception as exc:  # a failing tool is an answer the model can react to
            return f"ERROR: {type(exc).__name__}: {exc}", False

    def _elide(self, messages: list[Message], limit: int = 24000) -> None:
        """Rule-based elision first: old, long tool outputs keep only their head and tail. Shortening one rewrites
        earlier text, and a provider's prompt cache serves a prefix only up to the first change, so they are
        shortened in batches (or at once when the transcript is over the context budget)."""
        tool_idx = [i for i, m in enumerate(messages) if m.role == "tool"]
        due = [i for i in tool_idx[:-KEEP_RECENT_TOOL_RESULTS]
               if len(messages[i].content) > ELIDE_ABOVE and not messages[i].content.endswith("[elided]")]
        if len(due) < ELIDE_BATCH and sum(estimate_tokens(m.content) for m in messages) <= limit:
            return
        for i in due:
            messages[i].content = head_tail(messages[i].content, 600) + "\n[elided]"

    def _compact(self, messages: list[Message], ctx: "Ctx") -> None:
        """Summarize the middle of the transcript only when it is still over the context budget."""
        limit = int(ctx.h("context_tokens", 24000))
        if sum(estimate_tokens(m.content) for m in messages) <= limit or len(messages) < 8:
            return
        cut = next((i for i in range(len(messages) - 4, 2, -1) if messages[i].role == "assistant"), None)
        if cut is None:
            return
        middle = messages[2:cut]
        transcript = "\n".join(f"{m.role}: {clip(m.content, 2000)}" + (
            f" [calls: {', '.join(c.name for c in m.tool_calls)}]" if m.tool_calls else "") for m in middle)
        summary = ctx.text("compact", None, prompts.compact(transcript))
        messages[2:cut] = [Message("user", "Summary of the earlier work (for you):\n" + summary)]
        ctx.emit("loop.compacted", removed=len(middle))


def _op(oid: str, call: ToolCall, skill_tools: dict[str, str]) -> Op:
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if call.name == "delegate":
        return Op(oid, "agent", name="delegate", task=str(args.get("task") or ""),
                  meta={"context": args.get("context", "")} if args.get("context") else {})
    if call.name in skill_tools:
        return Op(oid, "skill", name=call.name, skill=skill_tools[call.name], inputs=dict(args))
    return Op(oid, "tool", name=call.name, tool=call.name, args=dict(args))

