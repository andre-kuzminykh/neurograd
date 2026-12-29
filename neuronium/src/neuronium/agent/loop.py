"""The tool loop: the model calls tools until the task is done (the dynamic, ReAct-style mode).

Good for exploratory work — code, files, systems — where the next step depends on what the last one
found. Every call still goes through the registry (policy, approvals, trace), independent read-only calls
run in parallel, ``delegate`` spawns a sub-agent, matching skills appear as tools, and the transcript is
kept within its limit: near it, old tool outputs are elided by rule first, then the middle is summarized by a model
only when it is still too long. "Too long" is ``harness.context_tokens`` when set, else a threshold from the model's window
(``context_window`` of the loop's model or role: ``context_threshold``), else 24,000 tokens; the transcript's size
is the provider's count of the last prompt plus an estimate of what came after it (``TokenMeter``). The summary
is asked of the loop's own model with the same messages and tools, so the provider's prompt cache serves them, and
a request the provider refuses as over the window is compacted hard once and asked again. The loop's trajectory is recorded as a realized graph, like a plan's, so learning and
skill crystallization treat both modes the same way.

For a task of several steps the model keeps a list of them with the ``steps`` call (NG-704, ``agent/steps.py``): sent
together with the calls of a step, it costs no request, is no step of the graph and charges nothing. It is offered when
the task's words show several parts, or once the run is long.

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
import random
import re
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from typing import TYPE_CHECKING, Any, Callable, Sequence

from .. import prompts
from ..events import BudgetExceeded, Unsettled
from ..models.base import CallCut, ContextOverflow, Image, Message, ModelError, ModelResponse, ToolCall, ToolSpec
from ..progress import REPEATED
from ..runctx import CONTEXT_TOKENS
from ..skills.expr import StepError
from ..skills.ir import Edge, Op, SkillGraph
from ..skills.runtime import OpError, OpState, Outcome
from ..store import loads
from ..tools.builtin import FileLedger
from ..transcript import NOT_STARTED, OUTCOME_UNKNOWN, Transcript, tail_calls
from ..util import as_text, canonical_json, clip, estimate_tokens, head_tail, kept
from . import by_hand, project
from .hooks import HOOK_CONTINUES, Call, Result
from .questions import Questions
from .steps import STEPS, Steps, offered

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx
    from .recursive import Agent

DELEGATE = ToolSpec(
    "delegate",
    "Hand a self-contained sub-task to a new sub-agent with its own context; returns its result. Use it for "
    "complex independent parts, never for the whole task unchanged.",
    {"type": "object", "properties": {
        "task": {"type": "string", "description": "the sub-task, self-contained"},
        "context": {"type": "string", "description": "only what the sub-agent needs to know"},
        "read_only": {"type": "boolean", "description": "true when it only has to look things up and report: it gets "
                                                        "only the tools that read, and several such calls in one "
                                                        "turn run at the same time"}},
     "required": ["task"]})
ASK_PERSON = ToolSpec(
    "ask_person",
    "Ask the person a question when you cannot go on well without their answer: a choice that is theirs to make, or "
    "a fact only they know and no tool can read. Ask one clear question. It waits up to wait_seconds for the "
    "answer; when none comes, go on with the most reasonable assumption and name it, and an answer that comes later "
    "reaches you as a message.",
    {"type": "object", "properties": {
        "question": {"type": "string", "description": "one clear question, with what the person needs to answer it"},
        "options": {"type": "array", "items": {"type": "string"},
                    "description": "the answers to choose from, when it is a choice"},
        "wait_seconds": {"type": "number", "minimum": 0,
                         "description": "seconds to wait for the answer before going on; leave it out for the "
                                        "workspace's usual wait"}},
     "required": ["question"]})

KEEP_RECENT_TOOL_RESULTS = 6
ELIDE_FROM = 0.6  # of the transcript's limit: under it every tool result stays whole (NG-1212)
ELIDE_FROM_TOKENS = 60_000  # and under this, however large the window: a request this long is dear at every turn
ELIDE_KEEP = 5000  # characters an old, long result keeps, its head and tail, at the most (a sixth of the limit)
ELIDE_LEAST = 600  # and at the least; all it keeps after the provider refused the request as too long
ELIDE_SPARE = 900  # a result is shortened when that takes at least this much off it
ELIDE_BATCH = 4  # old outputs are shortened four at a time: every rewrite of earlier text costs the prompt cache
RESERVE_CALLS = 3  # model calls a loop keeps when it stops: its final answer and the check after it
STEP_RETRIES = 5  # times a loop step whose model call failed in a passing way is asked again (harness.step_retries)
TIME_EVERY = 3600.0  # seconds of a run between reminders of the time (NG-408), with harness.environment on
STOPPED = {"turns": "The turn limit is reached.", "llm_calls": "The run's budget of model calls is nearly spent.",
           "tokens": "The day's limit of tokens is nearly spent.",
           "ops": "The run's budget of tool calls is spent.", "seconds": "The run's time is nearly up.",
           "stuck": "You keep repeating the same call.",
           "cut": "Your calls are longer than your output limit allows, so they were not made."}
WHY = {"turns": "its turn limit was reached", "llm_calls": "the model-call budget was nearly spent",
       "tokens": "the day's limit of tokens was nearly spent",
       "ops": "the tool-call budget was spent", "seconds": "the time budget was nearly spent",
       "stuck": "it kept repeating the same call", "cut": "its calls were longer than its output limit"}
STUCK_TURNS = 3  # turns that repeat a call a third time before the loop stops asking
MAX_CUTS = 3  # turns in a row cut in the middle of a call before the loop stops asking (NG-1211)
LOOKED_AT = ("fs_write", "fs_edit", "shell", "python")  # what these change is here: the model can look at it itself
# what a local server's tool parser leaves in the text when it misses a call the model meant to make (Hermes and
# Qwen, Mistral, Llama, Functionary, gpt-oss, DeepSeek, Kimi and Granite formats, InternLM)
WRITTEN_CALL = ("<tool_call>", "</tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "<function=", "to=functions.",
                "<|tool_call", "tool\u2581call", "<|action_start|>")
FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)
MAX_FAULTS = 5  # the faults a cascade event names
DEFAULT_CONTEXT = CONTEXT_TOKENS  # the transcript's limit when neither context_tokens nor the model's window is set
COMPACT_TAIL = 0.2  # of the limit, the recent turns a compaction keeps word for word: about 16% of the window
SUMMARY = "Summary of the earlier work (for you):\n"


class Pictured(str):
    """A tool's answer as the loop's model reads it, with the pictures the tool showed (NG-905): the text is what
    the run's records keep; the pictures go into its tool message."""

    images: list[Image]

    def __new__(cls, text: str, images: list[Image]) -> "Pictured":
        made = super().__new__(cls, text)
        made.images = list(images)
        return made


def pictures(text: str) -> list[Image]:
    return list(getattr(text, "images", None) or [])


def context_threshold(window: int, max_output: int) -> int:
    """The transcript size, in tokens, at which the loop compacts, for a model with a context window of ``window``
    tokens and an output limit of ``max_output``: ``min(0.8·W, W − max_output − margin)``, the margin
    ``min(65536, 0.1·W)`` (a fixed 65,536 would leave nothing of a 32k window), and never under a quarter of the
    window (an output limit that takes the whole window is a setting to fix, not a reason to compact every turn).
    128,000 and 8,192 give 102,400; 32,000 and 4,096 give 24,704; 1,000,000 and 32,768 give 800,000."""
    window, max_output = max(0, int(window)), max(0, int(max_output))
    margin = min(65536, window // 10)
    return max(window // 4, min(window * 8 // 10, window - max_output - margin))


def message_tokens(m: Message) -> int:
    """An estimate of one message's tokens: its words, the calls it makes and a little for its framing."""
    calls = canonical_json([[c.name, c.arguments] for c in m.tool_calls]) if m.tool_calls else ""
    return estimate_tokens(m.content) + estimate_tokens(calls) + sum(i.tokens for i in m.images) + 4


class TokenMeter:
    """The size of the next request: the provider's count of the last prompt (``usage.input_tokens``) as the anchor,
    and an estimate of only the messages added after it (NG-406). An estimate by characters is off by a fifth either
    way on its own; most of a transcript is then counted exactly. A change to the messages it counted (elision,
    compaction) or a provider that reports no usage leaves the estimate of the whole."""

    def __init__(self) -> None:
        self.base = self.upto = 0

    def anchor(self, messages: list[Message], prompt_tokens: int) -> None:
        """Call right after a request, before its answer is added: ``messages`` as they were sent. A count under
        half of the estimate is no count of the whole prompt, and the estimate stays.
        Regression: a server that reports only what its cache did not hold made a long transcript look short, and
        nothing shortened it before the provider refused it."""
        if prompt_tokens > 0 and 2 * prompt_tokens >= sum(message_tokens(m) for m in messages):
            self.base, self.upto = int(prompt_tokens), len(messages)
        else:
            self.reset()

    def reset(self) -> None:
        self.base = self.upto = 0

    def count(self, messages: list[Message]) -> int:
        if self.upto and len(messages) >= self.upto:
            return self.base + sum(message_tokens(m) for m in messages[self.upto:])
        return sum(message_tokens(m) for m in messages)


def looks_only(call: ToolCall) -> bool:
    """Whether a ``delegate`` call asks for a sub-agent that may only read (NG-1208)."""
    return isinstance(call.arguments, dict) and call.arguments.get("read_only") is True


class ToolLoop:
    def __init__(self, agent: "Agent") -> None:
        self.agent = agent

    def run(self, task: str, context: str, ctx: "Ctx", *,
            resume: "tuple[Transcript, list[Message]] | None" = None) -> Outcome:
        """The loop on ``task``; ``resume``: the transcript of a run that stopped, and its conversation, to go on
        from (``Engine.resume``)."""
        # NG-803: the questions this loop asks a person; whatever ends the loop withdraws those still open
        before, ctx.questions = ctx.questions, Questions()
        # NG-501: what the loop's model sees is written first
        outer, ctx.transcript = ctx.transcript, resume[0] if resume else self._transcript(ctx)
        above, ctx.steps = ctx.steps, None  # NG-704: the list is this loop's own
        try:
            return self._run(task, context, ctx, resume[1] if resume else None)
        finally:
            ctx.questions.close(ctx)
            ctx.questions = before
            ctx.transcript = outer
            ctx.steps = above

    @staticmethod
    def _transcript(ctx: "Ctx") -> "Transcript | None":
        """A new transcript for this run's loop: kept for a run that records (not an evaluation's, not a shadow
        run's) while ``harness.transcript`` is on. A root run keeps, with it, the private settings its continuation
        needs."""
        if not ctx.record or ctx.harness.get("_shadow") or not ctx.h("transcript", True):
            return None
        store = ctx.engine.store
        with store.transaction():  # a loop that runs again under the same run id starts its transcript afresh
            store.execute("DELETE FROM transcript WHERE run_id=?", [ctx.run_id])
            store.execute("DELETE FROM tool_calls WHERE run_id=?", [ctx.run_id])
        t = Transcript(store, ctx.run_id, hide=ctx.tools.sensitive)
        if ctx.depth == 0:
            t.carry(ctx.harness)
        return t

    def _run(self, task: str, context: str, ctx: "Ctx", resume: "list[Message] | None" = None) -> Outcome:
        e = self.agent.engine
        max_depth = int(ctx.h("max_depth", 1))
        step = ctx.harness.get("_step")  # it is an agent of a process that a person laid out (``by_hand.Told``)
        tools = self.agent.tools_for(task, ctx)
        allowed = self.agent.granted(ctx)  # a caller's exact grant: delegation only when named, no skills
        delegate = ctx.depth < max_depth and (allowed is None or "delegate" in allowed)
        # the tools render first in a request: the stable ones lead, in name order, and what is chosen for this
        # task (delegation, a person to ask, its list of steps, matching skills) follows, so a provider's prompt cache
        # keeps serving the prefix
        specs = [t.spec() for t in tools]
        if delegate:
            specs.append(DELEGATE)
        listed = bool(specs) and self._keeps_steps(ctx, allowed)  # with nothing to do it by, a list is only words
        if self._can_ask(ctx, allowed):
            specs.append(ASK_PERSON)
        if listed:
            ctx.steps = Steps()
            if allowed is not None or offered(task, 1):  # a caller that grants it by name wants it
                specs.append(STEPS)
        skill_tools: dict[str, str] = {}
        skill_specs: list[ToolSpec] = []
        hits = e.skill_rag.search(task, k=4, exclude=self.agent.skipped_skills(ctx), model=e.model_name()) \
            if allowed is None else []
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
        graph = SkillGraph([], [], "")
        states: dict[str, OpState] = {}
        last_sig, streak, streak_turn = "", 0, 0  # the same call made turn after turn, with no other between
        last: list[str] = []  # the steps of the turn before: what the model had read when it made the next ones
        turns, cap, repeats, cuts = 0, int(ctx.h("max_turns", 0) or 0), 0, 0
        hooks, continues = e.loop_hooks, 0
        checks, rounds = int(ctx.h("check_rounds", 0) or 0), 0  # NG-1207: times a failed check sends it back to work
        limit, meter = self._context_limit(ctx), TokenMeter()
        told = monotonic()  # when the run was last told the time: its first turn states the date
        # NG-302: the files this loop has read, and so may change; what it knows is what its own transcript holds
        # (a continued run has read nothing yet: a change of a file needs a new read)
        ctx.files = FileLedger() if ctx.h("read_before_edit", True) else None
        ctx.vision = e.router.vision(ctx.role_for("loop"), ctx.preset)  # NG-905: fs_read shows a picture to a model that sees
        if resume is not None:  # NG-503: the conversation of a run that stopped, every call of it answered
            self._steps_back(ctx)
            messages = self._close_tail(list(resume), ctx, skill_tools, task)
            last, turns = self._replay(messages, graph, states, skill_tools, ctx)
            told -= TIME_EVERY  # it may go on a day later: its first turn is told the time
        elif step is not None:
            messages = step.messages(task, ctx, [s.name for s in specs], self._environment(ctx), compute=compute,
                                     delegate=delegate)
        else:
            messages = [Message("system", prompts.loop_system(ctx.depth, max_depth, delegate=delegate,
                                                              confirm=confirm or None, compute=compute,
                                                              instructions=self._instructions(ctx), tools=bool(specs))),
                        Message("user", prompts.loop_task(task, context, self._environment(ctx) if specs else ""))]
        # where this loop reads on in what the person said while the task ran (Budget.said): the top loop from what
        # its task does not have yet (a plan that found nothing hands it the task with what was added before)
        base = heard = ctx.budget.planned if ctx.depth == 0 else 0
        while not (why := self._stop_reason(ctx, turns, cap)):
            turns += 1
            self._late(messages, ctx)  # a person's answer that came after its question's wait
            heard, last = self._heard(messages, graph, states, last, ctx, task, heard, base)  # and what they added
            told = self._clock(messages, ctx, told)
            if listed and STEPS not in specs and (ctx.steps or offered(task, turns)):
                specs.append(STEPS)
            if self._elide(messages, limit, meter):
                meter.reset()
            if self._compact(messages, specs, ctx, limit, meter):
                meter.reset()
            try:
                first = self._ask(messages, specs, ctx, limit, meter)
                resp, who = self._stronger(first, messages, specs, ctx, writer=writer, cascade=cascade)
            except CallCut:
                resp, who = ModelResponse(finish="length"), "loop"
                lost: str | None = ""
            else:  # the last call of a turn cut at the limit is not whole, whatever it looks like
                lost = resp.tool_calls[-1].name if resp.cut_off and resp.tool_calls else None
            if lost is not None:  # NG-1211: asked for again smaller, never made as half of itself
                cuts += 1
                ctx.emit("loop.cut", tool=lost, n=cuts, of=MAX_CUTS)
                if cuts >= MAX_CUTS:
                    why = "cut"
                    break
                messages.append(Message("user", prompts.call_cut(lost, ctx.max_tokens_for(who))))
                continue
            cuts = 0
            if not resp.tool_calls:  # an answer cut off at the output limit is asked to go on (Ctx.continued)
                more = {} if who == "loop" else {"role": who}  # a stronger model's words go on on its model
                answer = ctx.continued(who, messages, resp, **more).strip()
                if ctx.questions.has_due() and not self._stop_reason(ctx, turns, cap):
                    messages.append(Message("assistant", answer))  # answered on an assumption the person has now
                    continue  # answered: the next turn brings their answer, once
                if ctx.budget.news(heard)[0] and not self._stop_reason(ctx, turns, cap):
                    messages.append(Message("assistant", answer))  # the person added something as it answered:
                    continue  # the next turn brings it, and the answer covers it
                again, by = hooks.on_stop(answer, ctx) if len(hooks) and continues < int(
                    ctx.h("hook_continues", HOOK_CONTINUES) or 0) else ("", "")
                if again and not self._stop_reason(ctx, turns, cap):  # a subscription sends it on, once a time
                    continues += 1
                    ctx.emit("hook.continued", hook=by, n=continues, message=clip(again, 300))
                    messages += [Message("assistant", answer), Message("user", again)]
                    continue
                self._steps_end(ctx)
                lacks = self.agent.sent_back(task, answer, Outcome("running", None, graph, states), ctx,
                                             rounds) if checks > 0 else []
                if lacks and rounds < checks and not self._stop_reason(ctx, turns, cap):
                    rounds += 1
                    ctx.emit("loop.sent_back", n=rounds, of=checks, issues=lacks[:4])
                    messages += [Message("assistant", answer),
                                 Message("user", self._with_steps(prompts.sent_back(lacks), ctx))]
                    continue
                self._steps_end(ctx, over=True)
                self._settle(ctx)
                return self._finish(graph, states, last, answer, "final answer")
            messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls))
            if ctx.transcript is not None:  # NG-502: the calls are written before any of them runs
                ctx.transcript.sync(messages)
                ctx.transcript.acting(len(messages) - 1, resp.tool_calls)
            calls = [c for c in resp.tool_calls if not self._lists(c, ctx)]  # what the turn does; its list is no step
            noted = {n: self._note(c, ctx, resp.text, alone=not calls) for n, c in enumerate(resp.tool_calls)
                     if self._lists(c, ctx)}
            made = [_op(f"t{len(graph.ops) + n}", call, skill_tools, ctx) for n, call in enumerate(calls, 1)]
            if made:
                ctx.emit("loop.turn", n=turns, ops=[op.brief() for op in made], after=list(last))
            results = self._call_all(calls, ctx, skill_tools, task,
                                     lambda: self.agent.evidence(Outcome("running", None, graph, states), ctx, check=False),
                                     [op.id for op in made])
            did = zip(made, results)
            for n, call in enumerate(resp.tool_calls):
                if n in noted:
                    messages.append(Message("tool", noted[n], tool_call_id=call.id, name=call.name))
                    continue
                op, (text, ok) = next(did)
                messages.append(Message("tool", str(text), tool_call_id=call.id, name=call.name,
                                        images=pictures(text)))
                if ctx.tools.sensitive(call.name):  # the model read the screen; the run's records keep the status
                    text = kept(text)
                states[op.id] = OpState("done" if ok else "failed", text if ok else None, "" if ok else text,
                                        attempts=1)
            stuck = False
            for sig in [c.name + canonical_json(c.arguments) for c in calls] or [STEPS.name]:
                if sig != last_sig:
                    last_sig, streak, streak_turn = sig, 1, turns
                elif streak_turn != turns:  # identical calls in one batch count once
                    streak, streak_turn = streak + 1, turns
                stuck = stuck or streak >= 3
            last = _after(graph, last, made)
            self._settle(ctx)
            if stuck:
                ctx.emit("loop.stuck")
                repeats += 1
                if repeats >= STUCK_TURNS:  # no turn cap stops it now: a loop that only repeats itself answers
                    why = "stuck"
                    break
                messages.append(Message("user", "You are repeating a call with the same arguments. Use the "
                                                "results you already have, try a different approach, or give the "
                                                "final answer." if calls else prompts.steps_idle()))
        ctx.emit("loop.turn_limit", turns=turns, reason=why)
        self._late(messages, ctx)
        messages.append(Message("user", f"{STOPPED[why]} Give the best final answer now from what you have, and "
                                        "say plainly what is unfinished."))
        resp = self._ask(messages, None, ctx, limit, meter)
        self._steps_end(ctx, over=True)
        self._settle(ctx)
        return self._finish(graph, states, last, ctx.continued("loop", messages, resp).strip(),
                            "answer at the turn limit")

    # -- helpers ---------------------------------------------------------------------------------------------
    @staticmethod
    def _instructions(ctx: "Ctx") -> str:
        """The project's instruction files for the system message (NG-407), read once a run: the names
        ``harness.instructions`` lists (``AGENTS.md``, ``NEURONIUM.md``; none: off) from the repository's root down
        to the project's folder, within ``harness.instructions_chars``. ``context.instructions`` names the files.
        What the run's caller instructs (NG-1203) comes after them, and last how the person likes answers."""
        told = prompts.caller_instructions(str(ctx.harness.get("_instructions") or ""))
        wishes = prompts.person_preferences(ctx.wishes)  # NG-1341: after every rule
        told = "\n\n".join(p for p in (told, wishes) if p)
        names = ctx.h("instructions", list(project.INSTRUCTIONS))
        names = [names] if isinstance(names, str) else [str(n) for n in names or []]
        if not names:
            return told
        found = project.read_instructions(ctx.engine.tools.root, names,
                                          int(ctx.h("instructions_chars", project.INSTRUCTIONS_CHARS) or 0))
        if found.files or found.left_out:
            ctx.emit("context.instructions", files=found.names(), chars=sum(len(t) for _, t in found.files),
                     **({"cut": found.cut} if found.cut else {}),
                     **({"left_out": found.left_out} if found.left_out else {}))
        return "\n\n".join(p for p in (prompts.project_instructions(found.files, found.cut, found.left_out), told) if p)

    @staticmethod
    def _environment(ctx: "Ctx") -> str:
        """The environment's lines for the first user turn (NG-408): today's date, the working folder, the system and
        the permission mode (a surface that answers approvals by a mode of its own, such as a chat's, names it in
        ``_permission_mode``). ``harness.environment`` false: none."""
        if not ctx.h("environment", True):
            return ""
        tools = ctx.tools
        mode = str(ctx.harness.get("_permission_mode") or tools.policy.mode)
        return prompts.environment(project.environment(tools.root, mode))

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
        if left["tokens"] < 0.1 * ctx.budget.max_tokens:  # the answer still has to be written
            return "tokens"
        if left["seconds"] < max(30.0, 0.1 * ctx.budget.max_seconds):
            return "seconds"
        return ""

    def _finish(self, graph: SkillGraph, states: dict[str, OpState], last: list[str], text: str, name: str
                ) -> Outcome:
        oid = f"t{len(graph.ops) + 1}"
        _after(graph, last, [Op(oid, "llm", name=name, prompt="(the loop's final answer)")])
        states[oid] = OpState("done", text, attempts=1)
        graph.output = oid
        return Outcome("ok", text, graph, states)

    def _call_all(self, calls: list[ToolCall], ctx: "Ctx", skill_tools: dict[str, str], task: str = "",
                  steps: "Callable[[], str] | None" = None, ids: "Sequence[str]" = ()) -> list[tuple[str, bool]]:
        """The calls of one turn, in order; neighbours that cannot change anything at the same time: tools that
        read, and sub-agents that may only read (NG-1208). One that may act runs alone, after those before it.
        ``ids``: their steps in the run's graph; what each does (its tool's events, its sub-agent's run, a question
        to the person) is traced under its own (``_step``).
        Regression: one call that acts among several that read made every one of them wait its turn."""
        def reads(c: ToolCall) -> bool:
            return looks_only(c) if c.name == "delegate" else (
                (t := ctx.tools.get(c.name)) is not None and t.risk == "read")

        groups: list[list[tuple[ToolCall, str | None]]] = []
        for call, oid in zip(calls, [*ids, *[None] * (len(calls) - len(ids))]):
            if groups and reads(call) and reads(groups[-1][-1][0]):
                groups[-1].append((call, oid))
            else:
                groups.append([(call, oid)])
        done: list[tuple[str, bool]] = []
        for group in groups:
            if len(group) == 1:
                done.append(self._step(*group[0], ctx, skill_tools, task, steps))
                continue
            held = [self._held(c, ctx) for c, _ in group]  # in their order: the last places of a budget go to the first of them
            with ThreadPoolExecutor(max_workers=min(8, len(group))) as pool:
                done += [f.result() for f in [pool.submit(self._step, c, oid, ctx, skill_tools, task, steps, held=h)
                                              for (c, oid), h in zip(group, held)]]
        return done

    def _held(self, call: ToolCall, ctx: "Ctx") -> tuple[str, str]:
        """Why a call may not be made: this run may not use the tool, or has no place left for a call. Nothing: it may,
        and has taken its place."""
        if why := self.agent.blocked(call.name, ctx):  # a name the model was not shown: not a way round
            return "denied", why
        return ("", "") if ctx.budget.try_op() else ("spent", "")

    def _step(self, call: ToolCall, oid: str | None, ctx: "Ctx", skill_tools: dict[str, str], task: str,
              steps: "Callable[[], str] | None" = None, sub: dict[str, Any] | None = None,
              held: tuple[str, str] | None = None) -> tuple[str, bool]:
        """One call as a step of the run's graph: when it began (one that acts waits for those before it) and how it
        ended, traced under its id. ``sub``, ``held``: see ``_call``."""
        at = ctx.with_node(oid) if oid else ctx
        at.emit("loop.call", tool=call.name)
        t0, text, ok = monotonic(), "", False
        try:
            text, ok = self._call(call, at, skill_tools, task, steps, sub, held)
            return text, ok
        finally:
            self._called(call, at, text, ok, monotonic() - t0)

    @staticmethod
    def _called(call: ToolCall, at: "Ctx", text: str, ok: bool, seconds: float = 0.0) -> None:
        shown = kept(str(text)) if at.tools.sensitive(call.name) else clip(str(text), 240)
        at.emit("loop.called", tool=call.name, ok=ok, seconds=round(seconds, 3),
                **({"preview" if ok else "error": shown} if shown else {}))

    def _call(self, call: ToolCall, ctx: "Ctx", skill_tools: dict[str, str], task: str = "",
              steps: "Callable[[], str] | None" = None, sub: dict[str, Any] | None = None,
              held: tuple[str, str] | None = None) -> tuple[str, bool]:
        """One call of the model's: a sub-agent, a skill, a step of the process this agent stands in (``by_hand.Own``), or
        a registered tool, which ``harness.guard`` may check first against the context's rules (``steps``: what the run
        knows so far, built only when a check runs). The workspace's subscriptions see it first and its result after
        (NG-101): they may refuse it, ask a person, change its arguments, and change what the model reads of its result.
        ``sub``: the sub-run it was in when the run stopped, which goes on (NG-1501). ``held``: what ``_held`` said, when
        it was asked already."""
        e = self.agent.engine
        what, why = self._held(call, ctx) if held is None else held
        if what == "denied":
            ctx.emit("tool.denied", tool=call.name, reason=why)
            return f"ERROR: {call.name} is not one of the tools this run may use{prompts.switched_off(why)}", False
        if what:  # the run can still answer: the loop stops before its next turn
            ctx.emit("tool.error", tool=call.name, error="the run's budget of tool calls is spent")
            return "ERROR: the run's budget of tool calls is spent; this call was not made", False
        args = call.arguments if isinstance(call.arguments, dict) else {}
        written, own = call, by_hand.own_of(call.name, ctx)
        if own is not None and own.calls:  # a call of a tool with the rest of it filled in: from here on, that tool's
            try:
                if lacks := own.lacks(args):
                    raise StepError(f"{call.name}: missing argument(s) {lacks}")
                call, ctx, own = own.called(call, args), ctx.at(registry=own.ctx.registry), None
            except StepError as exc:
                ctx.emit("tool.error", tool=call.name, error=clip(str(exc), 300))
                return f"ERROR: {exc}", False
            args = call.arguments
        hooks, asked = e.loop_hooks, False
        if len(hooks):
            verdict = hooks.before_tool(Call(call.name, args, "loop", call.id), ctx)
            if verdict.action == "deny":
                return prompts.hook_denied(call.name, verdict.by, verdict.reason), False
            args = verdict.args if verdict.args is not None else args
            asked = verdict.action == "ask"
        # NG-502: a call that may act is written as started, on the disk, before it runs, and what it returned after. A
        # tool that changes something says so itself, once it is allowed and about to be called: while a person thinks
        # over their yes, nothing was done
        risk = self._risk(call, skill_tools, ctx)
        journal = ctx.transcript if ctx.transcript is not None and risk != "read" else None
        if journal is not None:
            if risk in REPEATED or own is not None or ctx.tools.get(call.name) is None:
                journal.started(written, risk, args)
            else:
                ctx = ctx.at(acting=lambda _tool: journal.started(written, risk, args))
        text, ok = self._dispatch(call, args, ctx, skill_tools, task, steps, asked, sub)
        if len(hooks):
            shown = pictures(text)
            seen = hooks.after_tool(Call(call.name, args, "loop", call.id), Result(str(text), ok), ctx)
            # a subscription that changes the text takes the pictures out with it: the model reads its text alone
            text, ok = (Pictured(seen.text, shown) if shown and ok and seen.ok and seen.text == text else seen.text,
                        seen.ok)
        if journal is not None:
            journal.finished(written, str(text), ok, risk, args)
        return text, ok

    def _risk(self, call: ToolCall, skill_tools: dict[str, str], ctx: "Ctx") -> str:
        """A call's risk for the journal: a registered tool's own; a sub-agent's or a skill's ``exec`` (they may
        act, and so does a skill this run no longer finds), but ``read`` for a sub-agent that may only read; a
        question to the person ``read`` (asking again changes nothing); a name no tool has ``read`` (it only
        fails)."""
        name = call.name
        if name == "ask_person" or (name == "delegate" and looks_only(call)):
            return "read"
        if name == "delegate" or name in skill_tools or name.startswith("skill__"):
            return "exec"
        tool = ctx.tools.get(name)
        return tool.risk_of(call.arguments) if tool is not None else "read"

    @staticmethod
    def _settle(ctx: "Ctx") -> None:
        """A continued run finished a whole turn (NG-504): a later crash is not its continuation's."""
        if ctx.transcript is not None:
            ctx.transcript.settle(ctx.engine.runs)

    def _close_tail(self, messages: list[Message], ctx: "Ctx", skill_tools: dict[str, str], task: str
                    ) -> list[Message]:
        """The conversation of a stopped run with every call of its last turn answered (NG-503), each in its place
        after the existing answers of that turn: the result written when the call finished; for a call that only
        reads, the call made again; for a sub-agent or a skill, what its own run made, which goes on when it had not
        ended (NG-1501); for one that started and did not finish, what a person says of it (``_cut_short``), else
        ``TOOL_OUTCOME_UNKNOWN``; ``TOOL_NOT_STARTED`` for one the run never began. Each is told of as the step of the
        graph it is. A conversation that ends with the model's own words gets a word to go on. ``loop.resumed`` says
        what was done."""
        seq, missing = tail_calls(messages)
        done = {"restored": 0, "sub_runs": 0, "again": 0, "confirmed": 0, "unknown": 0, "not_started": 0}
        if missing:
            t = ctx.transcript
            written = t.calls_at(seq) if t is not None else {}
            if t is not None:
                t.acting(seq, messages[seq].tool_calls)
            answers: list[Message] = []
            places, called, subs = self._places(messages, seq, ctx, skill_tools)
            for n, call in missing:
                row, at = written.get(n), ctx.with_node(places[n]) if n in places else ctx
                own = by_hand.own_of(call.name, ctx)
                own = own if own is not None and own.opens else None  # (another is a tool like any)
                if self._lists(call, ctx):
                    text, kind = self._note(call, ctx, messages[seq].content), "again"
                elif row and row.get("status") == "finished":
                    text, kind = str(row.get("result") or ""), "restored"
                elif (sub := self._sub_of(call, row, skill_tools, subs) if own is None else
                      self.agent.engine.runs.sub(ctx.run_id, places.get(n))) is not None:
                    subs = [s for s in subs if s["id"] != sub["id"]]
                    text, kind = self._step(call, places.get(n), ctx, skill_tools, task, sub=sub)[0], "sub_runs"
                elif own is not None or self._risk(call, skill_tools, ctx) in REPEATED:  # (it had begun nothing)
                    text, kind = self._step(call, places.get(n), ctx, skill_tools, task)[0], "again"
                elif row and ctx.tools.get(call.name) is not None:  # (a sub-agent with no run of its own did nothing yet)
                    kind = self._cut_short(call, row, at, task)
                    text = (prompts.done_before(call.name) if kind == "confirmed" else prompts.tool_outcome_unknown(call.name)
                            if kind == "unknown" else self._step(call, places.get(n), ctx, skill_tools, task)[0])
                    if kind == "confirmed" and t is not None:  # (a second stop does not ask it again)
                        t.finished(call, text, True)
                else:
                    text, kind = prompts.tool_not_started(call.name), "not_started"
                if kind == "confirmed" or kind not in ("again", "sub_runs") and places.get(n) not in called:  # (told now)
                    self._called(call, at, text, kind == "confirmed" or kind == "restored" and bool((row or {}).get("ok")))
                done[kind] += 1
                answers.append(Message("tool", text, tool_call_id=call.id, name=call.name))
            end = seq + 1
            while end < len(messages) and messages[end].role == "tool":
                end += 1
            messages = messages[:end] + answers + messages[end:]
        elif messages and messages[-1].role == "assistant":
            messages.append(Message("user", prompts.resume_go_on()))
        ctx.emit("loop.resumed", messages=len(messages), **done)
        return messages

    def _cut_short(self, call: ToolCall, row: dict[str, Any], ctx: "Ctx", task: str) -> str:
        """What becomes of a call that acts, under way when the run stopped: ``confirmed`` (a person says it was done),
        ``again`` (it was not, and is made now), ``unknown`` (nobody says). What it may have changed on this computer the
        model can look at itself, and nobody is asked (NG-1501; ``row``: the call as it was written)."""
        own = by_hand.own_of(call.name, ctx)
        tool = ctx.tools.get(own.op.tool if own is not None else call.name)
        if tool.name in LOOKED_AT or tool.source == "agent" or ctx.tools.sensitive(call.name):
            return "unknown"
        try:
            return "confirmed" if self.agent.was_done(call.name, "", loads(row.get("args"), {}), task, ctx) else "again"
        except Unsettled:
            return "unknown"

    def _places(self, messages: list[Message], seq: int, ctx: "Ctx", skill_tools: dict[str, str]
                ) -> tuple[dict[int, str], set[str], list[dict[str, Any]]]:
        """The steps of the graph the calls of the last turn are (``seq``: its message), by their index in it, the ones
        told to have ended, and the sub-runs the turn opened. A turn that was written and not told of (the process died
        between the two) is told of now."""
        ops, called, subs = self.agent.engine.runs.last_turn(ctx.run_id)
        calls = [(n, c) for n, c in enumerate(messages[seq].tool_calls) if not self._lists(c, ctx)]
        made = [_op("", c, skill_tools, ctx) for _, c in calls]
        if [(o.get("kind"), o.get("name")) for o in ops] != [(op.kind, op.name) for op in made]:
            before = sum(not self._lists(c, ctx) for m in messages[:seq] for c in m.tool_calls)
            ops, called, subs = [{**op.brief(), "id": f"t{before + n}"} for n, op in enumerate(made, 1)], set(), []
            if ops:
                ctx.emit("loop.turn", n=sum(m.role == "assistant" for m in messages[:seq + 1]), ops=ops, after=[])
        return {n: str(o.get("id")) for (n, _), o in zip(calls, ops)}, called, subs

    @staticmethod
    def _sub_of(call: ToolCall, row: dict[str, Any] | None, skill_tools: dict[str, str], subs: list[dict[str, Any]]
                ) -> dict[str, Any] | None:
        """The sub-run a call of the last turn is in, among those the turn opened: a sub-agent's by its task, a skill's
        by its name and its task. ``row``: the call as it was written, with what a subscription changed in it."""
        args = loads(row.get("args"), {}) if row else call.arguments
        args = args if isinstance(args, dict) else {}
        task, skill = str(args.get("task") or ""), skill_tools.get(call.name)
        if call.name != "delegate" and skill is None:
            return None
        return next((s for s in subs if s["kind"] == ("skill" if skill else "agent") and (s.get("skill") or None) == skill
                     and str(s.get("task") or "") == (task or skill or "")), None)

    def _replay(self, messages: list[Message], graph: SkillGraph, states: dict[str, OpState],
                skill_tools: dict[str, str], ctx: "Ctx") -> tuple[list[str], int]:
        """The realized graph of the turns a continued run had already made, from its conversation (a result that
        begins with ``ERROR`` or one of the markers of ``_close_tail`` counts as failed); returns the steps of the
        last turn and the turns made."""
        last: list[str] = []
        turns = 0
        sensitive = ctx.tools.sensitive
        for i, m in enumerate(messages):
            if m.role != "assistant":
                continue
            turns += 1
            replies: dict[str | None, str] = {}
            for x in messages[i + 1:]:  # the answers of this turn: the tool messages right after it
                if x.role != "tool":
                    break
                replies.setdefault(x.tool_call_id, x.content)
            calls = [c for c in m.tool_calls if not ToolLoop._lists(c, ctx)]
            made = [_op(f"t{len(graph.ops) + n}", call, skill_tools, ctx) for n, call in enumerate(calls, 1)]
            for call, op in zip(calls, made):
                text = replies.get(call.id, "")
                ok = not text.startswith(("ERROR", OUTCOME_UNKNOWN, NOT_STARTED))
                if sensitive(call.name):
                    text = kept(text)
                states[op.id] = OpState("done" if ok else "failed", text if ok else None, "" if ok else text,
                                        attempts=1)
            last = _after(graph, last, made)
        return last, turns

    def _dispatch(self, call: ToolCall, args: dict[str, Any], ctx: "Ctx", skill_tools: dict[str, str], task: str,
                  steps: "Callable[[], str] | None", asked: bool, sub: dict[str, Any] | None = None
                  ) -> tuple[str, bool]:
        """The call itself, once the grant, the budget and the subscriptions let it go ahead (``asked``: a
        subscription wants a person's yes for it; ``sub``: the sub-run it goes on in)."""
        e, own = self.agent.engine, by_hand.own_of(call.name, ctx)
        try:
            if asked and (call.name == "delegate" or call.name in skill_tools or own is not None) \
                    and not self._yes(call.name, args, ctx):
                ctx.emit("tool.denied", tool=call.name, reason="a person did not allow it")
                ctx.budget.refused.append(f"{call.name}: a person did not allow it")
                return f"ERROR: {call.name} was not allowed: a person was asked and did not say yes", False
            if call.name == "ask_person":
                return self._ask_person(args, ctx)
            if call.name == "delegate":
                if ctx.depth >= int(ctx.h("max_depth", 1)):
                    return "ERROR: delegation is not available at this depth; do the work yourself", False
                result = self.agent.run_child(str(args.get("task") or ""), ctx, context=str(args.get("context") or ""),
                                              read_only=args.get("read_only") is True, sub=sub)
                return (result.text(), True) if result.ok else (f"ERROR: sub-agent failed: {result.error}", False)
            if call.name in skill_tools:
                out = self.agent.call_skill(skill_tools[call.name], {"task": str(args.get("task") or "")}, ctx, sub=sub)
                return as_text(out), True
            if own is not None:
                return own.made(self.agent, args, ctx, again="running" if sub is not None else ""), True
            if self.agent.guarded(call.name, ctx):
                refused = "" if ctx.harness.get("_shadow") else ctx.tools.precheck(call.name, args, ctx)
                if refused:  # a call that cannot go ahead is not worth the check's model call
                    ctx.emit("tool.refused", tool=call.name, error=refused)
                    return f"ERROR: {refused}", False
                held, instead = self.agent.guard(call.name, args, task, ctx, steps() if steps else "")
                if held:
                    return prompts.guard_blocked(call.name, held, instead), False
            # ``ask`` only when a subscription asked: code that wraps the registry's call keeps working
            res = ctx.tools.call(call.name, args, ctx=ctx, approver=e.approver, **({"ask": True} if asked else {}))
            return (Pictured(res.text(), res.images) if res.ok and res.images else res.text()), res.ok
        except BudgetExceeded:
            raise
        except (StepError, OpError) as exc:  # why a step could not be done, in words
            ctx.emit("tool.error", tool=call.name, error=clip(str(exc), 300))
            return f"ERROR: {exc}", False
        except Exception as exc:  # a failing tool is an answer the model can react to; recorded for a reader
            ctx.emit("tool.error", tool=call.name, error=clip(f"{type(exc).__name__}: {exc}", 300))
            return f"ERROR: {type(exc).__name__}: {exc}", False

    @staticmethod
    def _can_ask(ctx: "Ctx", allowed: "set[str] | None") -> bool:
        """``ask_person`` is offered to the top loop of a run (a sub-agent reports what it needs instead, unless it is a
        step of a process that names it) when the workspace has a person to ask: an approver, and not one that says it
        answers no questions (the terminal's prompt with no terminal); ``harness.ask_person`` false turns it off, and a
        caller's exact grant must name it."""
        approver = ctx.engine.approver
        return (approver is not None and getattr(approver, "answers_questions", True) is not False
                and (ctx.depth == 0 or ctx.harness.get("_step") is not None) and bool(ctx.h("ask_person", True))
                and (allowed is None or "ask_person" in allowed))

    # -- its list of steps (NG-704) ----------------------------------------------------------------------------
    @staticmethod
    def _keeps_steps(ctx: "Ctx", allowed: "set[str] | None") -> bool:
        """Whether this loop's model is offered ``steps``: ``harness.steps`` false turns it off, a caller's exact grant
        must name it, and a tool of the workspace or of the caller called so is that tool."""
        return (bool(ctx.h("steps", True)) and (allowed is None or STEPS.name in allowed)
                and ctx.tools.get(STEPS.name) is None)

    @staticmethod
    def _lists(call: ToolCall, ctx: "Ctx") -> bool:
        """Whether a call sends the list of steps."""
        return ctx.steps is not None and call.name == STEPS.name

    @staticmethod
    def _note(call: ToolCall, ctx: "Ctx", words: str, *, alone: bool = False) -> str:
        """Takes the list a call sends, says what changed (``loop.steps``) and answers it. ``words``: what the model said
        beside the call, the reason of a changed list that names none."""
        steps = ctx.steps
        try:
            news = steps.take(call.arguments, words)
        except ValueError as exc:
            ctx.emit("tool.error", tool=call.name, error=str(exc))
            return f"ERROR: {exc}"
        if news:
            ctx.emit("loop.steps", **news)
        now, (n, of) = steps.now, steps.place()
        return prompts.steps_noted(n, of, now.what if now else "", alone=alone)

    @staticmethod
    def _with_steps(text: str, ctx: "Ctx") -> str:
        """A message that may change the work, for a model that keeps a list of it."""
        return f"{text}\n\n{prompts.steps_may_change()}" if ctx.steps else text

    @staticmethod
    def _steps_end(ctx: "Ctx", *, over: bool = False) -> None:
        """The model answered, and with that did the step it was at; ``over``: the run ends here, and what is left of
        the list was not done (or not marked)."""
        news = (ctx.steps.over() if over else ctx.steps.answered()) if ctx.steps else None
        if news:
            ctx.emit("loop.steps", **news)

    @staticmethod
    def _steps_back(ctx: "Ctx") -> None:
        """The list of a run that goes on, as it last stood."""
        if ctx.steps is not None and (told := ctx.engine.events.of_run(ctx.run_id, ("loop.steps",))):
            ctx.steps.load(told[-1]["data"])
            if ctx.steps:
                ctx.emit("loop.steps", **ctx.steps.data(resumed=True))

    def _ask_person(self, args: dict[str, Any], ctx: "Ctx") -> tuple[str, bool]:
        """The model's question to the person (NG-803): their answer within the wait, or the word to go on with an
        assumption while the question stays open for a later answer."""
        question = str(args.get("question") or "").strip()
        if not question:
            return "ERROR: ask_person needs the question to ask", False
        options = args.get("options")
        options = [str(o) for o in options] if isinstance(options, list) else []
        wait = args.get("wait_seconds")
        try:
            wait = None if wait is None or isinstance(wait, bool) else float(wait)
        except (TypeError, ValueError):
            wait = None
        asked = self.agent.engine.ask_person(question, ctx, options=options, wait=wait, keep=ctx.questions)
        if asked.state == "shadow":
            return str(asked.answer), True
        if asked.state == "answered":
            return prompts.person_answer(str(asked.answer)), True
        if asked.state == "waiting":
            return prompts.person_waiting(asked.id, asked.waited), True
        if asked.state == "nobody":
            return prompts.person_unanswered("no person can be asked in this run"), True
        return prompts.person_unanswered("the person did not answer", asked.id), True

    @staticmethod
    def _clock(messages: list[Message], ctx: "Ctx", told: float) -> float:
        """In a long run, the date and time as a message at the end, once ``TIME_EVERY`` has passed since the run was
        last told (NG-408): the first turn says only the date, and a run may outlast an hour, or a day. Returns when
        it was last told."""
        if monotonic() - told < TIME_EVERY or not ctx.h("environment", True):
            return told
        facts = project.environment(ctx.engine.tools.root, "")
        messages.append(Message("user", prompts.time_now(facts)))
        ctx.emit("context.time", date=facts["date"], time=facts["time"], zone=facts["zone"])
        return monotonic()

    @staticmethod
    def _heard(messages: list[Message], graph: SkillGraph, states: dict[str, OpState], last: list[str],
               ctx: "Ctx", task: str, since: int, base: int = 0) -> tuple[int, list[str]]:
        """What the person said while the task ran, since this loop last read it (``Engine.steer``): one message
        before the next request, with the whole task as it now stands for the top run, and a ``human`` node in the
        run's graph after the last steps, which the steps after it follow. Returns where to read on, and the node."""
        news, nxt = ctx.budget.news(since)
        if not news:
            return nxt, last
        ctx.budget.hear(n for n, _ in news)
        sub = ctx.depth > 0
        whole = "" if sub else prompts.task_with(task, ctx.budget.additions(base))
        if whole and ctx.record:  # the run's task as it now stands: a stopped run continued (▶️) goes on with it
            ctx.engine.runs.set(ctx.run_id, task=whole)
        messages.append(Message("user", ToolLoop._with_steps(prompts.person_added([e for _, e in news], whole, sub=sub),
                                                             ctx)))
        said = "\n".join(("(taken back) " if "takes" in e else "") + str(e.get("text") or "") for _, e in news)
        oid = f"t{len(graph.ops) + 1}"
        last = _after(graph, last, [Op(oid, "human", name="the person added", prompt=clip(said, 2000))])
        states[oid] = OpState("done", said, "", attempts=0)
        ctx.with_node(oid).emit("person.heard", n=[n for n, _ in news], text=clip(said, 300), depth=ctx.depth)
        return nxt, last

    @staticmethod
    def _late(messages: list[Message], ctx: "Ctx") -> bool:
        """Adds each answer that came after its question's wait, as the person's message, before the next request.
        True when it added one."""
        due = ctx.questions.due() if ctx.questions is not None else []
        for q in due:
            messages.append(Message("user", prompts.person_late(q.id, q.text, str(q.answer))))
            ctx.emit("question.delivered", id=q.id)
        return bool(due)

    def _yes(self, name: str, args: dict[str, Any], ctx: "Ctx") -> bool:
        """A person's yes to a sub-agent or a skill a subscription wants asked about; no one to ask is a no."""
        approver = self.agent.engine.approver
        if approver is None:
            return False
        ctx.emit("approval.asked", tool=name, risk="exec")
        answer = approver({"kind": "tool", "tool": name, "risk": "exec", "args": args, "run_id": ctx.run_id,
                           "node": ctx.node})
        yes = answer is True or (isinstance(answer, str) and answer.lower() in ("y", "yes", "allow", "approve",
                                                                                "always"))
        ctx.emit("approval.answered", tool=name, allowed=yes)
        return yes

    @staticmethod
    def _context_limit(ctx: "Ctx") -> tuple[int, str]:
        """The transcript's limit in tokens, and where it comes from: ``harness.context_tokens`` when set; else the
        loop's model's window (``context_window`` in its model or role section) through ``context_threshold``;
        else ``DEFAULT_CONTEXT``."""
        explicit = ctx.h("context_tokens", 0)
        if explicit:
            return int(explicit), "context_tokens"
        window = ctx.window("loop")
        if window > 0:
            return context_threshold(window, ctx.max_tokens_for("loop")), "context_window"
        return DEFAULT_CONTEXT, "default"

    def _ask(self, messages: list[Message], specs: list[ToolSpec] | None, ctx: "Ctx", limit: tuple[int, str],
             meter: TokenMeter) -> ModelResponse:
        """The loop's model call, asked again when it fails in a way a later attempt may fix (NG-505): the request's
        own retries spent on the network, a rate limit or a server's error (``ModelError.transient``), the step is
        asked again up to ``harness.step_retries`` times (5), after ``min(0.5·2ⁿ⁻¹, 10)`` seconds ±10%, a wait a
        cancel ends at once; each is a ``step.retry`` event. A refused key, request or model is not asked again."""
        retries, attempt = max(0, int(ctx.h("step_retries", STEP_RETRIES) or 0)), 0
        while True:
            try:
                return self._ask_once(messages, specs, ctx, limit, meter)
            except ContextOverflow:
                raise
            except ModelError as exc:
                if not exc.transient or attempt >= retries:
                    raise
                attempt += 1
                wait = min(0.5 * 2 ** (attempt - 1), 10.0) * random.uniform(0.9, 1.1)
                ctx.emit("step.retry", attempt=attempt, of=retries, seconds=round(wait, 2),
                         status=exc.status, error=clip(str(exc), 300))
                if ctx.budget.stopped.wait(wait):
                    raise BudgetExceeded(ctx.budget.cancelled or "cancelled") from None

    def _ask_once(self, messages: list[Message], specs: list[ToolSpec] | None, ctx: "Ctx", limit: tuple[int, str],
                  meter: TokenMeter) -> ModelResponse:
        """One model call of the loop. A request the provider refuses as over its window (``ContextOverflow``) is
        compacted hard once, every tool output shortened and the middle summarized from a short transcript, and
        asked again; refused again, the run stops with ``context_overflow`` (NG-404)."""
        hooks = ctx.engine.loop_hooks

        def sent() -> list[Message]:  # a subscription's reminder goes with this request only, after the transcript
            note = hooks.before_request(messages, specs, ctx) if len(hooks) else ""
            return messages + [Message("user", note)] if note else messages

        try:
            if ctx.transcript is not None:  # NG-501/502: the conversation is on the disk before the model sees it
                ctx.transcript.sync(messages)
            resp = ctx.call("loop", messages=sent(), tools=specs or None)
        except ContextOverflow as exc:
            before = meter.count(messages)
            self._elide(messages, limit, meter, hard=True)
            self._compact(messages, specs or [], ctx, limit, meter, hard=True)
            meter.reset()
            ctx.emit("loop.overflow", error=clip(str(exc), 300), tokens_before=before,
                     tokens_after=meter.count(messages), limit=limit[0], limit_from=limit[1])
            try:
                if ctx.transcript is not None:
                    ctx.transcript.sync(messages)
                resp = ctx.call("loop", messages=sent(), tools=specs or None)
            except ContextOverflow as again:
                raise ContextOverflow(f"context_overflow: the conversation is over the model's context window even "
                                      f"after compacting it hard ({clip(str(again), 200)}); set context_window "
                                      "for the model, or give it a larger window") from None
        meter.anchor(messages, resp.usage.input_tokens)
        return resp

    def _elide(self, messages: list[Message], limit: "tuple[int, str] | int", meter: TokenMeter | None = None, *,
               hard: bool = False) -> bool:
        """Rule-based elision first: old, long tool outputs keep only their head and tail, once the transcript nears
        its limit (NG-1212). Shortening one rewrites earlier text, and a provider's prompt cache serves a prefix
        only up to the first change, so they are shortened in batches (or at once when the transcript is over the
        limit). ``hard`` (after the provider refused the request as too long): every long output, the recent ones
        too, to ``ELIDE_LEAST``. True when it changed anything.
        Regression: old outputs were cut to 600 characters four at a time however much room was left, so an agent
        that had read a document could not see it six calls later, and answered without it or read it again."""
        most = limit[0] if isinstance(limit, tuple) else int(limit)
        size = 0 if hard else (meter or TokenMeter()).count(messages)
        if not hard and size <= min(most * ELIDE_FROM, ELIDE_FROM_TOKENS):
            return False
        room = ELIDE_LEAST if hard else max(ELIDE_LEAST, min(ELIDE_KEEP, most // 6))
        tool_idx = [i for i, m in enumerate(messages) if m.role == "tool"]
        old = tool_idx if hard else tool_idx[:-KEEP_RECENT_TOOL_RESULTS]
        due = [i for i in old if len(messages[i].content) > room + ELIDE_SPARE and (
            hard or not messages[i].content.endswith("[elided]"))]
        # NG-905: the pictures of old turns go the same way, each for a line that names it (the task's stay)
        recent = len(messages) if hard else tool_idx[len(old)] if old else 0
        shown = [i for i in range(2, recent) if messages[i].images]
        if not (due or shown) or (not hard and len(due) + len(shown) < ELIDE_BATCH and size <= most):
            return False
        for i in due:
            messages[i].content = head_tail(messages[i].content, room) + "\n[elided]"
        for i in shown:
            m = messages[i]
            m.content = "\n".join([m.content, *(prompts.picture_left_out(p.name) for p in m.images)]).strip()
            m.images = []
        return True

    def _compact(self, messages: list[Message], specs: list[ToolSpec], ctx: "Ctx", limit: tuple[int, str],
                 meter: TokenMeter, *, hard: bool = False) -> bool:
        """Summarize the middle of the transcript when it is still over the limit, keeping the task and about a
        fifth of the limit of recent turns word for word. The summary is asked of the loop's own model with the
        transcript up to the cut and the same tools, plus a request to summarize: the provider's prompt cache
        serves all of it (NG-402). An answer with no text (a tool call instead), a refusal as too long, and a
        ``hard`` compaction use a short transcript sent on its own instead. True when it compacted."""
        before = meter.count(messages)
        if not hard and (before <= limit[0] or len(messages) < 8):
            return False
        keep = int(limit[0] * COMPACT_TAIL / (2 if hard else 1))
        starts = [i for i in range(3, len(messages)) if messages[i].role == "assistant"]
        if not starts:
            return False
        cut = next((i for i in starts if sum(message_tokens(m) for m in messages[i:]) <= keep), starts[-1])
        if len(ctx.engine.loop_hooks):
            ctx.engine.loop_hooks.on_compact(messages, ctx)
        middle = messages[2:cut]
        summary, how = ("", "transcript") if hard else (self._summary(messages[:cut], specs, ctx), "cache")
        if not summary:
            how = "transcript"
            hidden = ctx.tools.sensitive  # a summary is a record too: of the screen, the status only
            transcript = "\n".join(
                f"{m.role}: {kept(m.content) if m.role == 'tool' and hidden(m.name) else clip(m.content, 2000)}"
                + (f" [calls: {', '.join(c.name for c in m.tool_calls)}]" if m.tool_calls else "")
                + (f" [pictures: {', '.join(i.name for i in m.images)}]" if m.images else "") for m in middle)
            summary = ctx.text("compact", None, prompts.compact(transcript))
        steps = f"\n\n{prompts.steps_kept(ctx.steps.text())}" if ctx.steps else ""  # the calls that held it are gone
        messages[2:cut] = [Message("user", SUMMARY + summary.strip() + steps)]
        ctx.emit("loop.compacted", removed=len(middle), how=how, tokens_before=before,
                 tokens_after=sum(message_tokens(m) for m in messages), limit=limit[0], limit_from=limit[1])
        return True

    @staticmethod
    def _summary(head: list[Message], specs: list[ToolSpec], ctx: "Ctx") -> str:
        role = ctx.role_for("loop")
        seen = any(m.images for m in head[2:])  # the model describes the pictures that go with the summary
        ask = head + [Message("user", prompts.COMPACT_IN_PLACE + (prompts.COMPACT_PICTURES if seen else ""))]
        try:
            resp = ctx.call("compact", messages=ask, tools=specs or None, role=role)
        except ContextOverflow:
            return ""
        if resp.tool_calls or not (resp.text or "").strip():
            return ""
        return ctx.continued("compact", ask, resp, role=role).strip()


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
        if spec is STEPS:  # read as it was meant, whatever its form (agent/steps.py): no reason for a dearer model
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


def _after(graph: SkillGraph, last: list[str], made: list[Op]) -> list[str]:
    """Add a turn's steps to the realized graph, each after every step of the turn before it: the model had read them
    all, and the calls of one turn do not read each other. Returns their ids, or the turn before's when there are
    none."""
    graph.ops += made
    graph.edges += [Edge(src, op.id) for op in made for src in last]
    return [op.id for op in made] or last


def _op(oid: str, call: ToolCall, skill_tools: dict[str, str], ctx: "Ctx") -> Op:
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if (own := by_hand.own_of(call.name, ctx)) is not None:  # a step of the process, as its person laid it out
        return own.as_made(oid, args)
    if call.name == "delegate":
        return Op(oid, "agent", name="delegate", task=str(args.get("task") or ""),
                  meta={"context": args.get("context", "")} if args.get("context") else {})
    if call.name in skill_tools:
        return Op(oid, "skill", name=call.name, skill=skill_tools[call.name], inputs=dict(args))
    if call.name == "ask_person":  # a skill made from the run asks its person the way a plan does
        return Op(oid, "human", name="ask_person", prompt=prompts.person_question(
            str(args.get("question") or ""), [str(o) for o in args.get("options") or []]
            if isinstance(args.get("options"), list) else None))
    return Op(oid, "tool", name=call.name, tool=call.name, args=dict(args))

