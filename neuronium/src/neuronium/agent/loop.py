"""The tool loop: the model calls tools until the task is done (the dynamic, ReAct-style mode).

Good for exploratory work — code, files, systems — where the next step depends on what the last one
found. Every call still goes through the registry (policy, approvals, trace), independent read-only calls
run in parallel, ``delegate`` spawns a sub-agent, matching skills appear as tools, and the transcript is
kept small: old tool outputs are elided by rule first, then the middle is summarized by a model only when
it is still too long. The loop's trajectory is recorded as a realized graph, like a plan's, so learning and
skill crystallization treat both modes the same way.

The loop runs until the model answers or the run's budget (model calls, operations, time) is nearly spent; it
then asks for the best answer from what it has, keeping ``RESERVE_CALLS`` model calls for that answer and the
check after it. ``max_turns`` caps it further when set (0, the default: no cap of its own).

Two settings give a turn to a stronger model. ``harness.write_model`` asks the ``writer`` role again for a turn
whose calls act. ``harness.cascade`` asks the ``cascade`` role again for a turn whose answer has a fault of form
that code can see with no model (``faults``): nothing in it, a call written out as text, a tool not offered,
arguments missing, of the wrong type or outside their values. The cheap model answers first, every turn.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable

from .. import prompts
from ..events import BudgetExceeded
from ..models.base import Message, ModelError, ToolCall, ToolSpec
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
RESERVE_CALLS = 3  # model calls a loop keeps when it stops: its final answer and the check after it
STOPPED = {"turns": "The turn limit is reached.", "llm_calls": "The run's budget of model calls is nearly spent.",
           "ops": "The run's budget of tool calls is spent.", "seconds": "The run's time is nearly up.",
           "stuck": "You keep repeating the same call."}
WHY = {"turns": "its turn limit was reached", "llm_calls": "the model-call budget was nearly spent",
       "ops": "the tool-call budget was spent", "seconds": "the time budget was nearly spent",
       "stuck": "it kept repeating the same call"}
STUCK_TURNS = 3  # turns that repeat a call a third time before the loop stops asking
# what a local server's tool parser leaves in the text when it misses a call the model meant to make (Hermes and
# Qwen, Mistral, Llama, Functionary, gpt-oss, DeepSeek, Kimi and Granite formats, InternLM)
WRITTEN_CALL = ("<tool_call>", "</tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "<function=", "to=functions.",
                "<|tool_call", "tool\u2581call", "<|action_start|>")
FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)
MAX_FAULTS = 5  # the faults a cascade event names


class ToolLoop:
    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(self, task: str, context: str, ctx: "Ctx") -> Outcome:
        e = self.agent.engine
        max_depth = int(ctx.h("max_depth", 1))
        tools = self.agent.tools_for(task, ctx)
        allowed = self.agent.granted(ctx)  # a caller's exact grant: delegation only when named, no skills
        delegate = ctx.depth < max_depth and (allowed is None or "delegate" in allowed)
        # the tools render first in a request: the stable ones lead, in name order, and what is chosen for this
        # task (delegation, matching skills) follows, so a provider's prompt cache keeps serving the prefix
        specs = [t.spec() for t in tools]
        if delegate:
            specs.append(DELEGATE)
        skill_tools: dict[str, str] = {}
        skill_specs: list[ToolSpec] = []
        hits = e.skill_rag.search(task, k=4, exclude=ctx.skills, model=e.model_name()) if allowed is None else []
        for hit in hits:
            sk = hit.skill  # the best seeds, and the skills the graph says they need or run with
            if hit.relevance >= 0.3 or hit.via == "graph":
                name = f"skill__{sk.name}"[:64].replace("-", "_")
                skill_tools[name] = sk.name
                skill_specs.append(ToolSpec(name, f"Run the learned skill '{sk.name}': {sk.description}",
                                            {"type": "object", "properties": {"task": {"type": "string"}},
                                             "required": ["task"]}))
        specs += sorted(skill_specs, key=lambda t: t.name)
        # with harness.confirm_writes, the tools that act (or the ones it lists) are named, and the person's yes is
        # asked for before them
        want = ctx.h("confirm_writes", False)
        confirm = sorted(t.name for t in tools if t.name in {str(n) for n in want}) \
            if isinstance(want, (list, tuple)) else \
            sorted(t.name for t in tools if self.agent.acts(t.name, ctx)) if want else None
        compute = "calc" if any(t.name == "calc" for t in tools) else ""  # figures from a tool, not the model
        # harness.write_model, with a ``writer`` role in the models' config: a turn whose calls change records is
        # asked again of the writer's model, and its answer is the turn (risk-tiered models)
        writer = bool(ctx.h("write_model", False)) and e.router.role_for("writer") == "writer"
        # harness.cascade, with a ``cascade`` role: a turn of the loop's model with a fault of form (``faults``) is
        # asked again of the cascade's model, and its answer is the turn (cheap first, a check with no model)
        cascade = bool(ctx.h("cascade", False))
        if cascade and e.router.role_for("cascade") != "cascade":
            cascade = False
            ctx.emit("loop.cascade", off="no cascade entry in the models' roles: every turn stays on the loop's model")
        messages = [Message("system", prompts.loop_system(ctx.depth, max_depth, delegate=delegate,
                                                          confirm=confirm or None, compute=compute)),
                    Message("user", prompts.loop_task(task, context))]
        graph = SkillGraph([], [], "")
        states: dict[str, OpState] = {}
        last_sig, streak, streak_turn = "", 0, 0  # the same call made turn after turn, with no other between
        prev: str | None = None
        turns, cap, repeats = 0, int(ctx.h("max_turns", 0) or 0), 0
        while not (why := self._stop_reason(ctx, turns, cap)):
            turns += 1
            self._elide(messages, int(ctx.h("context_tokens", 24000)))
            self._compact(messages, ctx)
            first = ctx.call("loop", messages=messages, tools=specs)
            resp, who = self._stronger(first, messages, specs, ctx, writer=writer, cascade=cascade)
            if not resp.tool_calls:  # an answer cut off at the output limit is asked to go on (Ctx.continued)
                more = {} if who == "loop" else {"role": who}  # a stronger model's words go on on its model
                return self._finish(graph, states, prev, ctx.continued(who, messages, resp, **more).strip(),
                                    "final answer")
            messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls))
            results = self._call_all(resp.tool_calls, ctx, skill_tools, task,
                                     lambda: self.agent.evidence(Outcome("running", None, graph, states), ctx))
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
                if sig != last_sig:
                    last_sig, streak, streak_turn = sig, 1, turns
                elif streak_turn != turns:  # identical calls in one batch count once
                    streak, streak_turn = streak + 1, turns
                stuck = stuck or streak >= 3
            if stuck:
                ctx.emit("loop.stuck")
                repeats += 1
                if repeats >= STUCK_TURNS:  # no turn cap stops it now: a loop that only repeats itself answers
                    why = "stuck"
                    break
                messages.append(Message("user", "You are repeating a call with the same arguments. Use the "
                                                "results you already have, try a different approach, or give the "
                                                "final answer."))
        ctx.emit("loop.turn_limit", turns=turns, reason=why)
        messages.append(Message("user", f"{STOPPED[why]} Give the best final answer now from what you have, and "
                                        "say plainly what is unfinished."))
        resp = ctx.call("loop", messages=messages)
        return self._finish(graph, states, prev, ctx.continued("loop", messages, resp).strip(),
                            "answer at the turn limit")

    # -- helpers ---------------------------------------------------------------------------------------------
    def _stronger(self, first: Any, messages: list[Message], specs: list[ToolSpec], ctx: "Ctx", *, writer: bool,
                  cascade: bool) -> tuple[Any, str]:
        """The answer that is the turn, and whose it is (the purpose its calls were made for: ``loop``,
        ``writer``, ``cascade``). A turn whose calls act goes to the writer (``harness.write_model``); one with a
        fault of form to the cascade's model (``harness.cascade``). With both on, a call that acts is the writer's
        whoever made it: the cascade's answer that acts is asked of the writer too, and a turn the writer answered
        is not checked for faults (the stronger model's answer is the turn, as it is)."""
        acts = writer and any(self.agent.acts(c.name, ctx) for c in first.tool_calls)
        if acts:
            resp = self._escalate(first, messages, specs, ctx)
            if resp is not first:
                return resp, "writer"
        found = faults(first, specs) if cascade else []
        if not found:
            return first, "loop"
        strong = self._cascade(first, found, messages, specs, ctx)
        if strong is first:
            return first, "loop"
        if writer and not acts and strong.tool_calls:  # a writer already asked for this turn is not asked again
            resp = self._escalate(strong, messages, specs, ctx)
            if resp is not strong:
                return resp, "writer"
        return strong, "cascade"

    def _cascade(self, resp: Any, found: list[str], messages: list[Message], specs: list[ToolSpec],
                 ctx: "Ctx") -> Any:
        """A turn of the loop's model with a fault of form (``faults``), asked again, with the same messages and
        tools, of the cascade's model (``harness.cascade``, the ``cascade`` role): its answer, calls or words, is
        the turn. The cheap model answers every turn first; code with no model decides which ones the stronger
        model sees, so the cost of a strong model is paid only on the turns the cheap one got wrong in form. The
        ``loop.cascade`` event names the faults, the stronger model's calls, and the faults its answer still has
        (``still``). One that cannot answer, or a run with no model calls to spare, leaves the first answer, and the
        event says why (``error``, ``skipped``)."""
        if ctx.budget.left()["llm_calls"] <= RESERVE_CALLS:  # the loop's answer and the check after it come first
            ctx.emit("loop.cascade", faults=found, skipped="the run's budget of model calls is nearly spent")
            return resp
        try:
            strong = ctx.call("cascade", messages=messages, tools=specs, role="cascade")
        except ModelError as exc:
            ctx.emit("loop.cascade", faults=found, error=clip(str(exc), 300))
            return resp
        still = faults(strong, specs)
        ctx.emit("loop.cascade", faults=found, calls=sorted({c.name for c in strong.tool_calls}),
                 **({"still": still} if still else {}))
        return strong

    def _escalate(self, resp: Any, messages: list[Message], specs: list[ToolSpec], ctx: "Ctx") -> Any:
        """A turn whose calls change records, asked again of the writer's model (``harness.write_model``): its
        answer, calls or words, is the turn. The step where an error costs most gets the stronger model, and the
        turns that only read or talk stay on the cheaper one. A writer that cannot answer leaves the first answer,
        which the check before the action still judges (``loop.escalated``, ``error``).
        Regression: on τ²-bench retail most failures of one run were the agent model's own, made in the turn that
        changed records: an exchange to the item it replaced, a change of items made before a change of address
        it then barred, a return made before the exchange it then barred, five items changed where three were
        asked (tasks 18, 42, 27, 36)."""
        acting = sorted({c.name for c in resp.tool_calls if self.agent.acts(c.name, ctx)})
        if not acting:
            return resp
        try:
            strong = ctx.call("writer", messages=messages, tools=specs, role="writer")
        except ModelError as exc:
            ctx.emit("loop.escalated", tools=acting, error=clip(str(exc), 300))
            return resp
        ctx.emit("loop.escalated", tools=acting,
                 calls=sorted({c.name for c in strong.tool_calls}))
        return strong

    @staticmethod
    def _stop_reason(ctx: "Ctx", turns: int, cap: int) -> str:
        """Why the loop must stop before another turn ("" while it may go on): its own cap, or a budget with no
        room left for a turn and the answer after it. Time keeps a tenth of the budget (at least 30 seconds)."""
        if cap and turns >= cap:
            return "turns"
        left = ctx.budget.left()
        if left["llm_calls"] <= RESERVE_CALLS:
            return "llm_calls"
        if left["ops"] <= 0:
            return "ops"
        if left["seconds"] < max(30.0, 0.1 * ctx.budget.max_seconds):
            return "seconds"
        return ""

    def _finish(self, graph: SkillGraph, states: dict[str, OpState], prev: str | None, text: str, name: str
                ) -> Outcome:
        oid = f"t{len(graph.ops) + 1}"
        graph.ops.append(Op(oid, "llm", name=name, prompt="(the loop's final answer)"))
        if prev:
            graph.edges.append(Edge(prev, oid))
        states[oid] = OpState("done", text, attempts=1)
        graph.output = oid
        return Outcome("ok", text, graph, states)

    def _call_all(self, calls: list[ToolCall], ctx: "Ctx", skill_tools: dict[str, str], task: str = "",
                  steps: "Callable[[], str] | None" = None) -> list[tuple[str, bool]]:
        e = self.agent.engine
        reads = all((e.tools.get(c.name) is not None and e.tools.get(c.name).risk == "read") for c in calls)  # type: ignore[union-attr]
        if reads and len(calls) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
                return [f.result() for f in [pool.submit(self._call, c, ctx, skill_tools, task, steps)
                                             for c in calls]]
        return [self._call(c, ctx, skill_tools, task, steps) for c in calls]

    def _call(self, call: ToolCall, ctx: "Ctx", skill_tools: dict[str, str], task: str = "",
              steps: "Callable[[], str] | None" = None) -> tuple[str, bool]:
        """One call of the model's: a sub-agent, a skill, or a registered tool, which ``harness.guard`` may check
        first against the context's rules (``steps``: what the run knows so far, built only when a check runs)."""
        e = self.agent.engine
        allowed = self.agent.granted(ctx)
        if allowed is not None and call.name not in allowed:  # a name the model was not shown: not a way round
            ctx.emit("tool.denied", tool=call.name, reason="not granted")
            return f"ERROR: {call.name} is not one of the tools this run may use", False
        if not ctx.budget.try_op():  # the run can still answer: the loop stops before its next turn
            ctx.emit("tool.error", tool=call.name, error="the run's budget of tool calls is spent")
            return "ERROR: the run's budget of tool calls is spent; this call was not made", False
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
            if self.agent.guarded(call.name, ctx):
                held, instead = self.agent.guard(call.name, args, task, ctx, steps() if steps else "")
                if held:
                    return prompts.guard_blocked(call.name, held, instead), False
            res = e.tools.call(call.name, args, ctx=ctx, approver=e.approver)
            return res.text(), res.ok
        except BudgetExceeded:
            raise
        except Exception as exc:  # a failing tool is an answer the model can react to; recorded for a reader
            ctx.emit("tool.error", tool=call.name, error=clip(f"{type(exc).__name__}: {exc}", 300))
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


def faults(resp: Any, specs: list[ToolSpec]) -> list[str]:
    """What is wrong with the form of a model's turn, found by code with no model ([] when nothing is): an answer
    with nothing in it; a call written out as text instead of made (a local server whose tool parser missed it);
    a call of a tool not offered; arguments that are not a JSON object; a required argument missing; one of a type
    the tool's schema does not allow (shallow: the arguments themselves, not what is inside them), a value outside
    its ``enum``, a name the schema does not know when it allows no others. Judgement is not checked here: a
    well-formed call of the wrong tool is the check before the action's to catch, or the writer's to make.
    Why (``harness.cascade``): a call a local server's tool parser missed reaches the loop as words, and the loop
    takes words with no call for the final answer; a call with an argument missing or of the wrong type costs a
    turn, or a wrong record, before the model sees the tool's error."""
    offered = {s.name: s for s in specs}
    found: list[str] = []
    if not resp.tool_calls and not (resp.text or "").strip():
        found.append("an empty answer: no call and no words")
    written = _written_call(resp.text or "", set(offered))
    if written:
        found.append(f"a call written as text ({written}), not made")
    for call in resp.tool_calls:
        spec = offered.get(call.name)
        if spec is None:
            found.append(f"{clip(call.name or '(no name)', 60)} is not one of the tools offered")
            continue
        found += [f"{call.name}: {f}" for f in _argument_faults(call.arguments, spec.parameters or {})]
    return [clip(f, 200) for f in found[:MAX_FAULTS]]


def _written_call(text: str, names: set[str]) -> str:
    """The mark of a call written in a model's words (a known tool-call tag, or the whole text one JSON call of an
    offered tool, fenced or not); "" when there is none."""
    for mark in WRITTEN_CALL:
        if mark in text:
            return mark
    body = text.strip()
    fenced = FENCE.match(body)
    body = fenced.group(1) if fenced else body
    if not body.startswith(("{", "[")):
        return ""
    try:
        value = json.loads(body)
    except ValueError:
        return ""
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, dict) and item.get("name") in names and ("arguments" in item or "parameters" in item):
            return f"JSON naming {item['name']}"
    return ""


def _argument_faults(args: Any, schema: dict[str, Any]) -> list[str]:
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    if not isinstance(args, dict) or ("_raw" in args and "_raw" not in props):  # the adapter's mark: not JSON
        return ["the arguments are not a JSON object"]
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    out = [f"missing {k}" for k in required if k not in args]
    for name, value in args.items():
        prop = props.get(name)
        if not isinstance(prop, dict):
            if schema.get("additionalProperties") is False:
                out.append(f"{clip(str(name), 60)} is not one of its arguments")
            continue
        kinds = _kinds(prop)
        if kinds and not any(_is(value, k) for k in kinds):
            out.append(f"{name} is {_kind_of(value)}, not {' or '.join(kinds)}")
        elif isinstance(prop.get("enum"), list) and value not in prop["enum"]:
            out.append(f"{name} {clip(json.dumps(value, ensure_ascii=False, default=str), 60)} is not one of "
                       f"{clip(', '.join(map(str, prop['enum'])), 100)}")
    return out


def _kinds(prop: dict[str, Any]) -> list[str]:
    """The JSON types a property allows: its ``type``, or each branch's of an ``anyOf``/``oneOf`` that all give
    one; [] when the schema does not say (no check)."""
    kind = prop.get("type")
    if isinstance(kind, str):
        return [kind]
    if isinstance(kind, list):
        return [k for k in kind if isinstance(k, str)]
    branches = prop.get("anyOf") or prop.get("oneOf")
    if isinstance(branches, list) and branches and all(isinstance(b, dict) and isinstance(b.get("type"), str)
                                                       for b in branches):
        return [b["type"] for b in branches]
    return []


def _is(value: Any, kind: str) -> bool:
    """Whether a JSON value is of a JSON-schema type (an integer may come as 3.0; true is not a number; a type
    this does not know decides nothing)."""
    if kind == "null":
        return value is None
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    if kind == "integer":
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if kind == "number":
        return isinstance(value, (int, float))
    types = {"string": str, "boolean": bool, "object": dict, "array": list}
    return kind not in types or isinstance(value, types[kind])


def _kind_of(value: Any) -> str:
    for kind in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _is(value, kind):
            return kind
    return type(value).__name__


def _op(oid: str, call: ToolCall, skill_tools: dict[str, str]) -> Op:
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if call.name == "delegate":
        return Op(oid, "agent", name="delegate", task=str(args.get("task") or ""),
                  meta={"context": args.get("context", "")} if args.get("context") else {})
    if call.name in skill_tools:
        return Op(oid, "skill", name=call.name, skill=skill_tools[call.name], inputs=dict(args))
    return Op(oid, "tool", name=call.name, tool=call.name, args=dict(args))

