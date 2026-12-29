"""The recursive agent: select a skill, or plan a graph, run it, verify it, learn from it.

    solve(task):
        context  ← playbook lessons, similar past cases, matching skills, memory from the data graph
        if a skill matches well enough → run its graph            (selection before generation)
        else, when the task needs no tools, answer it in one call  (the fast path; the responder may hand it on)
        else plan a graph of operations (llm · tool · code · skill · agent · human), or work in a tool loop
        run the graph; failed steps are repaired, replaced or re-planned on the fly; a task longer than one plan
        is planned in parts, each from what the parts before it produced
        accept the result by its checklist, item by item (or, with none, by the verifier); refine it once
        against what failed
        record: case memory, skill statistics, the harness arm's reward
        crystallize: a verified new graph becomes a provisional skill — or, when it solved a task a skill had just
                     failed, that skill's next version

An ``agent`` operation calls ``solve`` again for a sub-task, one level deeper, with its own run, curated
context, tool grant and postcondition — sub-agents are created recursively, bounded by depth and by the
budget the whole tree shares. At the depth limit an ``agent`` operation becomes one reasoning step.
"""
from __future__ import annotations

import dataclasses
import difflib
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

from .. import prompts
from ..checklist import Checklist, better, issues_of, meets, regressed
from ..checklist import render as render_check
from ..events import BudgetExceeded, Unsettled
from ..models.base import Truncated
from ..models.router import role_of
from ..progress import REPEATED, Progress, made_of
from ..reason.thoughts import answer_of
from ..skills.expr import FORMULA, MISSING, REF, lookup, refs, render
from ..skills.flow import Exits, Flow, Rows, part, reply_of
from ..skills.form import answered, schema_of
from ..skills.ir import OP_KINDS, WAITS, Op, SkillGraph, needs_inputs
from ..skills.library import Skill
from ..skills.remembered import place
from ..skills.runtime import DoneError, OpError, OpState, Outcome, Runtime, UnsureError, join_part
from ..tools.base import LOOK, LOOKS
from ..transcript import Transcript
from ..util import as_text, canonical_json, clip, head_tail, kept, share, short_hash, tokenize
from . import by_hand, project, rulecode
from .hooks import Call
from .hooks import Result as HookResult
from .loop import WHY, ToolLoop

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..runctx import Ctx
    from ..tools.base import Tool


PASS_SCORE = 0.5  # a finished run scored below this counts as failed: in case memory, processes and the CLI
# what a plan's reasoning step reads of the context given with the task, in characters: a conversation so far, a policy
STEP_CONTEXT = 12_000
# what the responder reads in memory as facts: documents and notes, not the agent's own earlier answers (episodes)
FACT_TYPES = ("chunk", "note")


@dataclass
class Result:
    run_id: str
    status: str
    output: Any = None
    score: float | None = None
    task_type: str = "general"
    skill: str | None = None
    mode: str = ""
    error: str = ""
    issues: list[str] = field(default_factory=list)
    created_skill: str | None = None
    checklist: dict[str, Any] | None = None  # the checklist verdict: status, score, "6 of 8", failed, coverage
    # what a person should know that the status does not say: a plan that fell back to one step, an answer cut
    # off at the output limit, an input shortened, a plan made in parts
    notes: list[str] = field(default_factory=list)
    # what the run changed in the working folder (NG-306): files added, modified and deleted, with the lines the
    # file tools changed; None when it made no call that could change a file, or the summary is off
    changes: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def passed(self) -> bool:
        """Finished, and its check (verifier or checklist) did not score it below the bar."""
        return self.ok and (self.score is None or self.score >= PASS_SCORE)

    def text(self) -> str:
        return as_text(self.output)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["output"] = self.text()
        return d


@dataclass
class Judged:
    """What the check a run makes of its own answer said (``Agent.sent_back``): the tool loop's, or a finished
    plan's."""

    output: Any
    score: float | None = None
    issues: list[str] = field(default_factory=list)
    checklist: dict[str, Any] | None = None
    settled: bool = True  # False: a failed answer nothing more is done for (a plan with no step to add); it is reworded


class Agent:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self.runtime = Runtime(self.execute, self.repair, self.extend, self.revise, self.unfinished)
        self.loop = ToolLoop(self)
        self._checklists: dict[str, dict[str, Any] | None] = {}  # the rules' checklists read or made, by key
        self._checklist_lock = threading.Lock()
        self._codes: dict[str, list[dict[str, Any]] | None] = {}  # their conditions' tests, by key (guard_code)

    # == solving ================================================================================================
    def solve(self, task: str, ctx: "Ctx", *, inputs: dict[str, Any] | None = None, skill: str | None = None,
              mode: str | None = None, going: Progress | None = None) -> Result:
        """Solve ``task``. ``going``: what the run's graph had come to when it stopped (NG-1501): how the task is done
        was chosen then, and the graph goes on; what comes after it is as for any run."""
        e = self.engine
        about = going.about if going is not None else {}
        inputs = dict(about.get("inputs") or {"task": task, **(inputs or {})})
        run = e.runs.get(ctx.run_id) or {}
        task_type = run.get("task_type") or "general"
        ctx.asked = task if ctx.depth == 0 else ""
        context, used = self.context(task, ctx, told=going is None)

        chosen: Skill | None = None
        why: dict[str, Any] = {}
        named = bool(skill)
        # a skill that failed on this task: a plan that succeeds becomes its next version
        replaced: str | None = about.get("replaced")
        if going is not None:
            mode, named = str(about.get("mode")), bool(about.get("named"))
            chosen = e.skills.get(str(about.get("skill")), about.get("version")) if mode == "skill" else None
            if mode == "skill" and chosen is None:
                return Result(ctx.run_id, "failed", task_type=task_type, mode="skill",
                              error=f"the skill {about.get('skill')!r} it ran is no longer there")
        elif skill:
            pinned = ctx.harness.get("_skill_version")  # a process runs the version it is pinned to, whatever is current
            chosen = e.skills.get(skill, int(pinned) if pinned else None)
            if chosen is None or (chosen.status == "retired" and not pinned):
                return Result(ctx.run_id, "failed", task_type=task_type, mode="skill",
                              error=f"no usable skill named {skill!r}")
            missing = chosen.skill_graph().missing(inputs)
            if missing:  # it would run on its own placeholders ("{{notes}}"): say so before any model is asked
                return Result(ctx.run_id, "failed", task_type=task_type, mode="skill",
                              error=needs_inputs(f"skill {skill!r}", missing))
            why = {"named": True}
        elif mode in (None, "auto", "skill"):
            # relevance decides whether a skill applies; among those that do, the best-ranked one runs — if this
            # task gives it what it reads (a skill that needs notes cannot summarise a task that has none)
            threshold = e.skill_rag.threshold(ctx)
            matches = []
            for s, rank, relevance in used["matches"]:
                missing = s.skill_graph().missing(inputs)
                if not missing:
                    matches.append((s, rank, relevance))
                elif relevance >= threshold:
                    ctx.emit("skill.skipped", skill=s.name, version=s.version, missing=missing,
                             relevance=round(relevance, 4))
            fits = [(s, relevance) for s, _, relevance in matches if relevance >= threshold]
            if fits:
                chosen, relevance = fits[0]
                why = {"relevance": relevance, "threshold": threshold}
            elif matches and ctx.h("skill_judge", False):  # the uncertain band: ask whether it fits
                best, _, relevance = max(matches, key=lambda m: m[2])
                if relevance >= threshold - float(ctx.h("skill_judge_band", 0.15)):
                    fits_it = e.skill_rag.judge(task, best, ctx)
                    ctx.emit("skill.judged", skill=best.name, relevance=relevance, threshold=threshold, fits=fits_it)
                    if fits_it:
                        chosen = best
                        why = {"relevance": relevance, "threshold": threshold, "judged": True}

        outcome: Outcome | None = None
        if chosen is not None:
            mode = "skill"
            if going is None:
                ctx.emit("solve.mode", mode=mode)
                ctx.emit("skill.selected", skill=chosen.name, version=chosen.version, status=chosen.status,
                         **{k: round(v, 4) if isinstance(v, float) else v for k, v in why.items()})
                e.runs.set(ctx.run_id, skill=chosen.name)
            sctx = dataclasses.replace(ctx, skills=ctx.skills + (chosen.name,),
                                       harness={**ctx.harness, "_skill_doc": chosen.doc})
            outcome = self.runtime.run(chosen.skill_graph(), sctx, inputs=inputs, progress=going or self.writes(
                ctx, mode="skill", skill=chosen.name, version=chosen.version, named=named, inputs=inputs))
            going = None
            if outcome.status != "ok" and not named:  # the method failed: record it and plan from scratch
                if not e.events.of_run(ctx.run_id, ("skill.fallback",)):  # (the run may have stopped right after)
                    if ctx.record:
                        e.skills.record(chosen.name, chosen.version, ok=False, model=e.model_name())
                    ctx.emit("skill.fallback", skill=chosen.name, error=clip(outcome.error, 300))
                replaced = chosen.name
                chosen, outcome, mode = None, None, None
        if going is not None:
            mode, outcome = self.planned(task, context, ctx, inputs, replaced=replaced, going=going)
        elif outcome is None:
            # an engine the bandit tries is no one's request for a plan: the fast path stays open
            asked = (mode or ("auto" if "engine" in (ctx.harness.get("_bandit") or ()) else
                              str(ctx.h("engine", "auto")))).lower()
            mode = self.pick_mode(mode, task_type, ctx)
            # the fast path: only where the planner would have been asked anyway, and never to replace a skill
            # that just failed (a plan that succeeds becomes its next version; one answer is no method)
            fast = self.fast(task, inputs, used, ctx) if mode == "plan" and asked not in ("plan", "loop") \
                and replaced is None else None
            if fast is not None and ctx.depth == 0 and ctx.budget.news(ctx.budget.planned)[0]:
                # the person added something while the one call answered: it never read it, so a plan or the
                # loop does the task, with it
                ctx.emit("fast.escalated", reason="person_added")
                fast = None
            if fast is not None:
                mode, outcome = "direct", fast
                ctx.emit("solve.mode", mode=mode)
            else:
                ctx.emit("solve.mode", mode=mode)
                if mode == "loop":
                    outcome = self.loop.run(task, context, ctx)
                else:
                    mode, outcome = self.planned(task, context, ctx, inputs, replaced=replaced)
        e.runs.save_graph(ctx.run_id, outcome.realized(ctx.tools.sensitive))
        asked, task = task, self.as_it_stands(task, ctx)

        output, score, issues, verdict = outcome.output, None, [], None
        if outcome.status == "ok":
            score, issues, output, verdict = self.accept(task, output, ctx, chosen, self.evidence(outcome, ctx),
                                                         outcome)
            if mode == "direct" and score is not None and score < PASS_SCORE:
                # the one call was not good enough, even refined: the planner does the task after all
                ctx.emit("fast.escalated", reason="failed_check", score=score)
                ctx.emit("solve.mode", mode="plan")
                mode, outcome = self.planned(asked, context, ctx, inputs)
                e.runs.save_graph(ctx.run_id, outcome.realized(ctx.tools.sensitive))
                task = self.as_it_stands(asked, ctx)
                output, score, issues, verdict = outcome.output, None, [], None
                if outcome.status == "ok":
                    score, issues, output, verdict = self.accept(task, output, ctx, chosen,
                                                                 self.evidence(outcome, ctx), outcome)
        if outcome.status == "ok" and ctx.depth == 0:
            output = self.linked(output, outcome, ctx)
        result = Result(ctx.run_id, outcome.status, output, score, task_type, chosen.name if chosen else None,
                        mode or "", outcome.error, issues, checklist=verdict, notes=self.notes(ctx))
        if ctx.record:
            self.record(task, ctx, result, outcome, chosen, replaced=replaced)
        return result

    def writes(self, ctx: "Ctx", **about: Any) -> Progress:
        """Where what the graph of this run comes to is written as it goes (NG-1501), with what it is (``about``): for a
        run that records (not an evaluation's, not a shadow run's) while ``harness.transcript`` is on."""
        if not ctx.record or ctx.harness.get("_shadow") or not ctx.h("transcript", True):
            return Progress()
        return Progress(self.engine.store, ctx.run_id, hide=ctx.tools.sensitive, about=about)

    def planned(self, task: str, context: str, ctx: "Ctx", inputs: dict[str, Any], *, replaced: str | None = None,
                going: Progress | None = None) -> tuple[str, Outcome]:
        """A plan for the task, run; ``going``: one that stopped, gone on with. One whose answer is that nothing was
        found, where the web could have been searched and was not, goes on in the tool loop, which searches, reads what
        it found and searches again; the loop is told what the plan ended with.
        Regression: "find everything about" a company was planned as a look in memory, which held nothing, and the
        answer was that there was no information: the web search the agent has was never tried."""
        graph: SkillGraph | None = SkillGraph()
        if going is None:
            task = self.take_news(task, ctx)  # what the person added so far is part of the task the plan is for
            graph = self.plan(task, self.told(context, ctx, planner=True), ctx, inputs)
        else:  # its later parts are planned with the context of a plan
            ctx.harness["_plan_context"] = self.told(context, ctx, planner=True)
        if graph is None:  # no usable plan: the tool loop plans as it goes
            ctx.emit("solve.mode", mode="loop")
            return "loop", self.loop.run(task, context, ctx)
        outcome = self.runtime.run(graph, ctx, inputs=inputs, review=self.reviewer(task, ctx), progress=going or
                                   self.writes(ctx, mode="plan", replaced=replaced, inputs=inputs))
        if not self.found_nothing(outcome, ctx):
            return "plan", outcome
        ctx.emit("solve.retried", reason="found_nothing", said=clip(as_text(outcome.output), 300))
        ctx.emit("solve.mode", mode="loop")
        note = prompts.search_after_all(as_text(outcome.output))
        return "loop", self.loop.run(task, f"{context}\n\n{note}" if context.strip() else note, ctx)

    def take_news(self, task: str, ctx: Ctx) -> str:
        """Before the top plan is made: what the person has added so far (``Engine.steer``) is read, and the
        plan is made for the task with it; the plan's steps then read only what comes after."""
        if ctx.depth:
            return task
        news, ctx.budget.planned = ctx.budget.news(ctx.budget.planned)
        if news:
            ctx.budget.hear(n for n, _ in news)
            ctx.emit("person.heard", n=[n for n, _ in news], depth=0, plan=True,
                     text=clip(" / ".join(str(e.get("text") or "") for _, e in news), 300))
            ctx.amended()
        added = ctx.budget.additions(heard=True)
        return prompts.task_with(task, added) if added else task

    def as_it_stands(self, task: str, ctx: Ctx) -> str:
        """The top run's task with what the person added while it ran (``Engine.steer``): the answer is checked
        against it, the run recorded with it, and a skill made of the run is for it. InterventionBench: an added
        requirement is the change agents lose most often; an answer that forgot it fails the check."""
        if ctx.depth:
            return task
        added = ctx.budget.additions(heard=True)  # one that came after the last reading is a task of its own
        if not added:
            return task
        whole = prompts.task_with(task, added)
        if ctx.record:
            self.engine.runs.set(ctx.run_id, task=whole)
        ctx.emit("task.amended", additions=len(added))
        return whole

    def linked(self, output: Any, outcome: Outcome, ctx: "Ctx") -> Any:
        """An answer drawn from the web, with its facts linked to their pages: one that links too few of them
        (``links_facts``) is given its links in one call, from the pages the run read or found; the new text is
        kept only if every address in it is one of those pages and it lost none of the answer. ``harness.
        link_sources`` false: off.
        Regression: an answer about a company listed eight facts taken from its site and its LinkedIn page and named
        the two only at the end; the owner expects each fact's link where the fact is."""
        if not isinstance(output, str) or not ctx.h("link_sources", True) or ctx.offline("refine"):
            return output
        reads = self.web_reads(outcome, ctx)
        if not reads or links_facts(output):
            return output
        known = {_page(u) for tool, args, said in reads for u in URL.findall(f"{canonical_json(args)}\n{said}")}
        pages = "\n\n".join(f"- {tool} {clip(canonical_json(args), 300)} →\n{head_tail(said, 2000)}"
                             for tool, args, said in reads)
        text = ctx.text("refine", self.system(ctx), prompts.link_sources(output, pages)).strip()
        made = {_page(u) for u in URL.findall(text)}
        why = ("no links" if not made else "an address the run never saw" if made - known else
               "text lost" if len(text) < 0.8 * len(output) else "")
        ctx.emit("answer.linked", kept=not why, links=len(made), **({"why": why} if why else {}))
        return output if why else text

    def web_reads(self, outcome: Outcome, ctx: Ctx, most: int = 40) -> list[tuple[str, Any, str]]:
        """(tool, arguments, what it returned) of each web call the run made, and its sub-agents' and skills' (a
        skill learned from the tool loop searches in a sub-run): the pages an answer may link to. Regression: an
        answer of prices from three shops, found by such a skill, came with no link at all."""
        reads = [(str(op.tool), op.args, as_text(outcome.states[op.id].output)) for op in outcome.graph.ops
                 if op.kind == "tool" and op.tool in WEB_TOOLS and outcome.states.get(op.id) is not None
                 and outcome.states[op.id].status == "done"]
        runs, stack, seen = self.engine.runs, [ctx.run_id], {ctx.run_id}
        while stack and len(reads) < most:
            for child in runs.children(stack.pop()):
                if child["id"] in seen:
                    continue
                seen.add(child["id"])
                stack.append(child["id"])
                realized = runs.graph(child["id"]) or {}
                states = realized.get("states") or {}
                for op in (realized.get("graph") or {}).get("ops") or []:
                    state = states.get(op.get("id")) or {}
                    if op.get("kind") == "tool" and op.get("tool") in WEB_TOOLS and state.get("status") == "done":
                        reads.append((str(op["tool"]), op.get("args") or {}, as_text(state.get("output"))))
        return reads[:most]

    def found_nothing(self, outcome: Outcome, ctx: "Ctx") -> bool:
        """Whether a plan answered that nothing was found (or that it has no access) without searching the web,
        where this run may: none of its steps called a web tool, and none was a sub-agent (which may have)."""
        if outcome.status != "ok" or not ctx.h("search_after_all", True):
            return False
        said = as_text(outcome.output)
        if not (NO_INFO.search(said) or NO_ACCESS.search(said)):
            return False
        web = WEB_TOOLS & set(self.tool_names(ctx))
        return bool(web) and not any(op.kind == "agent" or (op.kind == "tool" and op.tool in web)
                                     for op in outcome.graph.ops)

    def resume(self, task: str, ctx: "Ctx", transcript: Any, messages: list[Any]) -> Result:
        """A run of the tool loop that goes on from its transcript (``Engine.resume``): the loop continues the
        conversation it had, and its result is checked and recorded as ``solve`` does it."""
        e = self.engine
        run = e.runs.get(ctx.run_id) or {}
        task_type = run.get("task_type") or "general"
        ctx.emit("solve.mode", mode="loop", resumed=True)
        outcome = self.loop.run(task, "", ctx, resume=(transcript, messages))
        e.runs.save_graph(ctx.run_id, outcome.realized(ctx.tools.sensitive))
        task = self.as_it_stands(task, ctx)  # with what the person added since it went on
        output, score, issues, verdict = outcome.output, None, [], None
        if outcome.status == "ok":
            score, issues, output, verdict = self.accept(task, output, ctx, None, self.evidence(outcome, ctx),
                                                         outcome)
        result = Result(ctx.run_id, outcome.status, output, score, task_type, None, "loop", outcome.error, issues,
                        checklist=verdict, notes=self.notes(ctx))
        if ctx.record:
            self.record(task, ctx, result, outcome, None)
        return result

    def go_on(self, task: str, ctx: "Ctx", going: Progress | None, asked: dict[str, Any]) -> Result:
        """A run that stopped and had no conversation of the tool loop (``Engine.resume``, NG-1501): its graph goes on;
        one that had not come to a graph yet, so that nothing was done, is begun again as it was asked for
        (``asked``: its inputs, the skill or the graph it was to run, its mode)."""
        inputs = asked.get("inputs") if isinstance(asked.get("inputs"), dict) else {}
        if going is not None and going.about.get("mode") == "graph":
            return self.run_graph(task, SkillGraph(), ctx, inputs=going.about.get("inputs"), going=going)
        if going is None and isinstance(asked.get("graph"), dict):
            return self.run_graph(task, SkillGraph.from_dict(asked["graph"]), ctx, inputs=inputs)
        return self.solve(task, ctx, inputs=inputs, skill=asked.get("skill"), mode=asked.get("mode"), going=going)

    def run_graph(self, task: str, graph: SkillGraph, ctx: "Ctx", *, inputs: dict[str, Any] | None = None,
                  going: Progress | None = None) -> Result:
        """Run a given graph as it is (a candidate skill version under evaluation, a flow file); ``going``: one that
        stopped, gone on with."""
        given = {"task": task, **(inputs or {})}
        ctx.asked = task if ctx.depth == 0 else ""
        missing = graph.missing(given)
        if missing:
            run = self.engine.runs.get(ctx.run_id) or {}
            return Result(ctx.run_id, "failed", None, None, run.get("task_type") or "general", None, "graph",
                          needs_inputs("the graph", missing))
        outcome = self.runtime.run(graph, ctx, inputs=given, progress=going or self.writes(ctx, mode="graph", inputs=given))
        self.engine.runs.save_graph(ctx.run_id, outcome.realized(ctx.tools.sensitive))
        run = self.engine.runs.get(ctx.run_id) or {}
        return Result(ctx.run_id, outcome.status, outcome.output, None, run.get("task_type") or "general", None,
                      "graph", outcome.error, notes=self.notes(ctx))

    def notes(self, ctx: "Ctx") -> list[str]:
        """What this run's trace says a person should know and its status does not: a plan that fell back to one
        step or was made in parts, answers cut off at the output limit, inputs shortened before a step read them.
        Cut-off answers and shortened inputs count anywhere in the run's tree; plan notes count for this run."""
        e = self.engine
        run = e.runs.get(ctx.run_id) or {}
        kinds = {"plan.invalid", "plan.extended", "plan.extend_failed", "output.truncated", "input.clipped",
                 "loop.turn_limit", "context.clipped", "plan.sent_back", "loop.sent_back"}
        events = e.events.of_tree(ctx.run_id) if run.get("root_id") == ctx.run_id else e.events.of_run(ctx.run_id)
        events = [ev for ev in events if ev["type"] in kinds]
        out: list[str] = []
        parts = 1
        cut: dict[str, int] = {}
        clipped: list[str] = []
        invalid: set[Any] = set()  # parts already explained by the planner's problems
        back: list[str] = []  # what the check sent the work back for
        for ev in events:
            data, own = ev.get("data") or {}, ev.get("run_id") == ctx.run_id
            if ev["type"] == "plan.invalid" and own:
                invalid.add(data.get("part"))
                first = clip(str((data.get("problems") or ["no plan came back"])[0]), 200)
                if data.get("why") == "check":  # the answer stands, and its verdict says what it lacks
                    continue
                out.append(f"part {data['part']} of the plan could not be planned ({first}); the run stopped there"
                           if data.get("part") else
                           f"the planner's plan was not usable twice ({first}); the task ran "
                           + ("in the tool loop instead" if data.get("fallback") == "loop" else "as one step instead"))
            elif ev["type"] == "plan.extended" and own and data.get("ops") and data.get("why") != "check":
                parts += 1
            elif ev["type"] in ("plan.sent_back", "loop.sent_back") and own:
                back.append(clip(str((data.get("issues") or ["it was not done"])[0]), 160))
            elif ev["type"] == "plan.extend_failed" and own and data.get("part") not in invalid and \
                    data.get("why") != "check":
                out.append(f"the next part of the plan could not be planned: {clip(str(data.get('error')), 200)}")
            elif ev["type"] == "output.truncated":
                purpose = str(data.get("purpose") or "answer")
                cut[purpose] = cut.get(purpose, 0) + 1
            elif ev["type"] == "loop.turn_limit" and own:
                n = int(data.get("turns") or 0)
                out.append(f"the tool loop stopped after {n} turn{'s' if n != 1 else ''}: "
                           f"{WHY.get(str(data.get('reason')), 'it reached a limit')}; its answer says what is "
                           f"unfinished")
            elif ev["type"] == "context.clipped" and own:
                out.append(f"the context given with the task had {data.get('chars')} characters; its middle was cut "
                           f"to fit {data.get('limit')} (the start and the most recent end kept)")
            elif ev["type"] == "input.clipped":
                for ref, size in (data.get("refs") or {}).items():
                    clipped.append(f"{data.get('op') or ev.get('node') or 'a step'} read {{{{{ref}}}}} "
                                   f"({size} characters)")
        if parts > 1:
            out.append(f"the task was planned in {parts} parts as it ran")
        if back:
            out.append(f"the check sent the work back {'once' if len(back) == 1 else f'{len(back)} times'}: "
                       + "; ".join(back[:3]))
        for purpose, n in cut.items():
            out.append(f"{n} answer{'s' if n > 1 else ''} for {purpose} stopped at the output limit even after "
                       f"asking for more; raise max_tokens for the {role_of(purpose)} role")
        if clipped:
            limit = int(ctx.h("input_chars", 48000))
            out.append(f"inputs were shortened to {limit} characters (head and tail kept): " + "; ".join(
                clipped[:3]) + (f"; and {len(clipped) - 3} more" if len(clipped) > 3 else ""))
        return out

    def crystallize_run(self, run_id: str, ctx: "Ctx | None" = None, *, task: str | None = None) -> str | None:
        """Turn a past run a person rated highly into a provisional skill; ``task`` says what it is for when the
        run's own task does not (the last message of a conversation)."""
        from ..learn.learner import outcome_from

        e = self.engine
        run = e.runs.get(run_id)
        realized = e.runs.graph(run_id)
        if not run or not realized:
            return None
        outcome = outcome_from(realized)
        modes = [ev["data"].get("mode") for ev in e.events.of_run(run_id, ("solve.mode",))]
        mode = modes[-1] if modes else "plan"
        result = Result(run_id, "ok", run.get("output"), run.get("score"), run.get("task_type") or "general", None, mode)
        cctx = ctx or e.open_run(f"crystallize {run_id}", kind="learn", record=False)
        name = self.crystallize(task or run.get("task") or "", cctx, result, outcome)
        if ctx is None:
            e.close_run(cctx, "ok", output=name or "nothing to crystallize")
        return name

    def pick_mode(self, mode: str | None, task_type: str, ctx: "Ctx") -> str:
        mode = (mode or str(ctx.h("engine", "auto"))).lower()
        if mode in ("plan", "loop"):
            return mode
        if ctx.offline("plan"):
            return "plan"
        if getattr(self.engine, "desktop", None) is not None:
            return "loop"  # a desktop step acts on the observation the step before it returned: one at a time
        return "loop" if task_type in ("code", "ops") else "plan"

    # == the fast path ============================================================================================
    def fast(self, task: str, inputs: dict[str, Any], used: dict[str, Any], ctx: "Ctx") -> Outcome | None:
        """Answer in one call a task that needs no tools and no plan. The responder answers, or says NEEDS_PLAN
        and the planner takes over (None). It sees the context without the skill listing: it can call nothing."""
        why = self.fast_skip(task, inputs, ctx)
        if why:
            if why not in ("off", "offline"):  # the trace says why a task that could have been fast was not
                ctx.emit("fast.skipped", reason=why)
            return None
        # the responder answers from facts: the earlier answers (similar past tasks, the agent's own episodes) stay
        # the planner's experience. Regression: asked what it can do, it gave the same general answer each time,
        # copied from its first one in memory, and never named the tools it has.
        blocks = dict(used.get("blocks") or {}, memory=self.engine.memory_snippets(
            task, k=4, types=FACT_TYPES, within=self.within(ctx),
            person=str(ctx.harness.get("_person") or "")) if self.recalls(ctx) else "")
        context = self.told(self.context_text(blocks, ctx, without=("skills", "cases")), ctx)
        text = ctx.text("direct", *prompts.direct(task, context, self.tool_names(ctx), self.abilities(ctx)))
        if escalates(text):
            ctx.emit("fast.escalated", reason="needs_plan")
            return None
        answer = answer_of(text)
        if not answer:
            ctx.emit("fast.escalated", reason="empty")
            return None
        refused = "no_access" if NO_ACCESS.search(answer) else "no_info" if NO_INFO.search(answer) else ""
        if refused:  # "I have no access to today's weather", "there is no information about this company; look it up
            # on LinkedIn": the planner has tools that look
            ctx.emit("fast.escalated", reason=refused)
            return None
        ctx.emit("fast.answered", chars=len(answer))
        graph = SkillGraph([Op("s1", "llm", name="direct answer", prompt="{{task}}")], [], "s1")
        return Outcome("ok", answer, graph, {"s1": OpState("done", answer, attempts=1)})

    def fast_skip(self, task: str, inputs: dict[str, Any], ctx: "Ctx") -> str:
        """Why the fast path does not apply to this task ("" when it does): it is off, a heavier reasoning
        strategy was chosen, tools are granted, the task has inputs a plan reads, the responder's model is
        offline, the task names typed records, a file or a link (reading them takes a tool), or it asks to find or
        search something (Regression: "find everything about" a company was answered "there is no information in
        the data given; search LinkedIn", with a web search among the agent's tools)."""
        e = self.engine
        if not ctx.h("fast_path", True):
            return "off"
        if str(ctx.h("strategy", "cot")).lower() != "cot" and "strategy" not in (ctx.harness.get("_bandit") or ()):
            return "strategy"  # one the person chose; one the bandit tries applies to a plan's steps
        if ctx.harness.get("_tools") is not None:
            return "tools granted"
        if set(inputs) - {"task"}:
            return "inputs"
        if ctx.offline("direct"):
            return "offline"
        if e.has_records() and e.records.schema.mentioned(task):
            return "records"
        if WORLD.search(task):
            return "files or links"
        if LOOKUP.search(task):
            return "lookup"
        return ""

    # == context ================================================================================================
    def context(self, task: str, ctx: "Ctx", *, told: bool = True) -> tuple[str, dict[str, Any]]:
        """What the task is done with: lessons, similar cases, skills, memory. ``told`` False: not said in the trace (a
        run that goes on read it before)."""
        if ctx.harness.get("_exact"):  # in a process laid out by hand: it is told what it was given (``agent.by_hand``)
            return self.context_text({}, ctx), {"playbook": [], "cases": [], "skills": [], "matches": [], "listed": [],
                                                "blocks": {}}
        e = self.engine
        pb = e.playbook.select(task, k=6, min_relevance=float(e.workspace.config["learn"].get(
            "lesson_min_relevance", 0.15))) if ctx.h("use_playbook", True) else []
        again = [str(r) for r in ctx.harness.get("_again") or ()]  # doing their task afresh: not told how they ended
        person = str(ctx.harness.get("_person") or "")
        unseen = str(ctx.harness.get("_unseen") or "")  # an evaluation's case: its own past answers are not shown
        cases = e.cases.similar(task, k=3, exclude=(ctx.run_id, *again), person=person, unseen=unseen) \
            if ctx.h("use_cases", True) else []
        matches = e.skills.match(task, k=5, exclude=self.skipped_skills(ctx), model=e.model_name())
        # the planner sees a bundle from the skill graph: fused seeds, what they need, what goes with them
        listed, listing = e.skill_rag.bundle(task, budget=int(ctx.h("skill_tokens", 1200)), exclude=self.skipped_skills(ctx),
                                             model=e.model_name())
        memory = e.memory_snippets(task, k=4, within=self.within(ctx), person=person, unseen=unseen, without=again) \
            if self.recalls(ctx) else ""
        records = self.records_note(task) if e.has_records() else ""
        # a try of another way (``learn/ways.py``) reads what it does differently where a lesson is read
        playbook_text = "\n".join(t for t in (e.playbook.render(pb), str(ctx.harness.get("_way") or "")) if t)
        ctx.harness["_playbook"] = playbook_text
        # the person's own criteria go to the planner with the task: it can aim at them, not learn of them after
        criteria = "\n".join(f"- {'must' if i.get('must', True) else 'want'}: {i.get('text')}"
                              for i in ctx.harness.get("_checklist") or [] if isinstance(i, dict) and i.get("text"))
        blocks = {"playbook": playbook_text, "cases": e.cases.render(cases), "skills": listing, "memory": memory,
                  "skill_doc": str(ctx.harness.get("_skill_doc") or ""), "records": records, "criteria": criteria}
        used = {"playbook": [p["id"] for p in pb], "cases": [c["id"] for c in cases],
                "skills": [(s.name, rank) for s, rank, _ in matches], "matches": matches,
                "listed": [h.skill.name for h in listed], "blocks": blocks}
        if told:
            ctx.emit("context", playbook=used["playbook"], cases=used["cases"], skills=used["skills"],
                     listed=used["listed"], memory=bool(memory))
        return self.context_text(blocks, ctx), used

    def context_text(self, blocks: dict[str, str], ctx: "Ctx", *, without: tuple[str, ...] = ()) -> str:
        """The context as the prompt shows it: the parent's context first, then the blocks that are not empty."""
        text = prompts.context_blocks(**{k: v for k, v in blocks.items() if k not in without})
        if ctx.harness.get("_context"):
            title = str(ctx.harness.get("_context_title") or "Context from the parent agent")
            text = f"## {title}\n{ctx.harness['_context']}\n" + text
        return clip(text, ctx.context_tokens() * 3) + self.today(ctx)

    @staticmethod
    def told(context: str, ctx: "Ctx", *, planner: bool = False) -> str:
        """The context with what the run's caller instructs (NG-1203) before it, for a call whose system message is
        the engine's own: the responder's, the planner's and the check's. The loop has them in its system message."""
        text = "\n\n".join(p for p in (prompts.caller_instructions(str(ctx.harness.get("_instructions") or "")),
                                      prompts.person_preferences(ctx.wishes, planner=planner)) if p)
        return f"{text}\n\n{context}" if text else context

    @staticmethod
    def today(ctx: "Ctx") -> str:
        """Today's date for the planner, the responder and a plan's steps, as the tool loop has it (NG-408): a
        question about today's weather found summer's in the search results. "" with ``harness.environment``
        false."""
        if not ctx.h("environment", True):
            return ""
        return "\n" + prompts.today(project.environment(ctx.engine.tools.root, ""))

    def records_note(self, task: str) -> str:
        """What the planner learns of the typed records: the schema of the types the task names, or, when it
        names none, one line saying which types there are (the records tools know the rest)."""
        schema = self.engine.records.schema
        named = schema.mentioned(task)
        if named:
            return schema.describe(named, width=1600)
        return (f"Schema {schema.id}: record types {', '.join(sorted(schema.entities))}. The task names none of "
                "them; if it needs them, read them with records_ask or records_find.")

    def system(self, ctx: "Ctx", task: str = "", *, given: bool = False) -> str:
        """The system prompt of a reasoning step: what changes least comes first (a provider caches prefixes).
        ``task``: the person's own request, whose language a step writes in (a step's instructions are the
        planner's, often in English). ``given``: the context given with the task follows (a plan's step; a
        refinement reads it in its evidence already).
        Regression: "search the web, then" after a question about a company: the plan's step that was to write the
        search query saw only those words, not the conversation, and asked the person what to search for."""
        parts = [prompts.BASE]
        instructions = prompts.caller_instructions(str(ctx.harness.get("_instructions") or ""))
        if instructions:
            parts.append(instructions)
        if ctx.harness.get("_skill_doc"):
            parts.append(f"## {prompts.SKILL_DOC}\n" + str(ctx.harness["_skill_doc"]))
        if ctx.harness.get("_playbook"):
            parts.append("## Lessons learned (follow them where they apply)\n" + str(ctx.harness["_playbook"]))
        request = str(ctx.harness.get("_request") or task)  # a channel gives the person's own words
        if request.strip():
            parts.append(prompts.person_language(request, ctx.harness.get("_earlier") or ()) + self.today(ctx))
        if given:  # the same for every step of a run: a provider's cache serves it from the second step on
            can = self.abilities(ctx)
            if can:  # a step calls no tools itself, but may be the one asked what the agent can do
                parts.append(prompts.can_line(can))
            context = str(ctx.harness.get("_context") or "").strip()
            if context:
                title = str(ctx.harness.get("_context_title") or "Context from the parent agent")
                parts.append(f"## {title}\n" + head_tail(context, STEP_CONTEXT))
        # last: a wish for one language wins over the rule on language, and what comes before is the same for the steps
        # on the way, which are not shown it (``Ctx.wishes``)
        parts += [p for p in (prompts.person_preferences(ctx.wishes),) if p]
        return "\n\n".join(parts)

    def abilities(self, ctx: "Ctx") -> str:
        """What this run's agent can do with the tools it may use, in plain words (``prompts.abilities``)."""
        named = [ctx.tools.get(n) for n in self.tool_names(ctx)]  # (a grant also names the loop's own calls)
        return prompts.abilities((t.name, str(t.source or "")) for t in named if t is not None)

    def memory_tools(self) -> list[str]:
        """The tools that read the engine's own memory and records, shown with any set of tools."""
        e = self.engine
        return (["memory_search", "memory_ask"] if e.has_memory() else []) + \
            (["records_ask", "records_find", "records_get"] if e.has_records() else [])

    def granted(self, ctx: "Ctx") -> set[str] | None:
        """The tools a run may call when its caller granted an exact set (``_tools``): the set, and the memory
        tools shown with it; None when nothing was granted. ``delegate`` is a tool here like any other: offered
        under a grant only when named. A sub-agent's grant is never wider than its parent's (``run_child``).
        Tools the person switched off (``_tools_off``) are never in it."""
        grant = ctx.harness.get("_tools")
        own = set() if ctx.harness.get("_exact") else set(self.memory_tools())
        return None if grant is None else ({str(n) for n in grant} | own) - self.off(ctx)

    def off(self, ctx: "Ctx", what: str = "tools") -> set[str]:
        """What the person switched off for this run (``_tools_off``, ``_skills_off``: a chat's choice): no plan,
        loop or sub-agent of it offers or calls them. Unlike a grant (``_tools``) it only takes away: the fast path
        and the skills stay. A run that only looks (``LOOK``) has every tool that acts off as well."""
        chosen = {str(n) for n in ctx.harness.get(f"_{what}_off") or ()}
        if what == "tools" and ctx.harness.get("_shadow") == LOOK:
            chosen |= {t.name for t in ctx.tools.list() if t.risk not in LOOKS}
        return chosen

    def recalls(self, ctx: "Ctx") -> bool:
        """Whether this run reads memory unasked (the snippets the responder and the planner see): not when the
        harness says so, nor when the person switched memory's tools off."""
        return bool(ctx.h("use_memory", True)) and not {"memory_search", "memory_ask"} & self.off(ctx)

    @staticmethod
    def within(ctx: "Ctx") -> str | None:
        """The folder a person chose for this run (``_within``, a chat's /folder): memory's documents are that
        folder's files only."""
        return str(ctx.harness.get("_within") or "") or None

    def blocked(self, name: str, ctx: "Ctx") -> str:
        """Why this run may not call a tool ("" when it may): not granted, switched off by the person, or a tool
        that acts in a run that only looks."""
        if name in self.off(ctx):
            return "switched off" if name in (ctx.harness.get("_tools_off") or ()) else "only looks"
        allowed = self.granted(ctx)
        return "not granted" if allowed is not None and name not in allowed else ""

    def tool_names(self, ctx: "Ctx") -> list[str]:
        """The tool names a plan of this run may use."""
        allowed = self.granted(ctx)
        off = self.off(ctx)
        return [t.name for t in ctx.tools.offered() if t.name not in off] if allowed is None else sorted(allowed)

    def skill_names(self, ctx: "Ctx") -> list[str]:
        """The skills a plan of this run may call: all but those the person switched off."""
        off = self.off(ctx, "skills")
        return [n for n in self.engine.skills.names() if n not in off]

    def skipped_skills(self, ctx: "Ctx") -> list[str]:
        """The skills this run does not match or list: those it is already inside, and those switched off."""
        return list(ctx.skills) + sorted(self.off(ctx, "skills"))

    def tools_for(self, task: str, ctx: "Ctx") -> list["Tool"]:
        """The tools a task may use, in name order: the same set gives the same bytes, so a prompt cache can
        serve them."""
        tools, memory = ctx.tools, [] if ctx.harness.get("_exact") else self.memory_tools()
        grant = ctx.harness.get("_tools")
        if grant is not None:
            named = [t for t in (tools.get(str(n)) for n in grant) if t is not None]
            chosen = named + [t for t in (tools.get(n) for n in memory) if t is not None and t not in named]
        else:
            # a set of up to tool_show_all tools is shown whole: a short message ("yes, go ahead") shares no word
            # with the tool it needs, so ranking it could only drop that tool; larger sets keep the top tool_top_k
            k = int(ctx.h("tool_top_k", 12))
            total = len(tools.offered())
            chosen = tools.select(task, total if total <= int(ctx.h("tool_show_all", 24)) else k, include=memory)
        off = self.off(ctx)
        return sorted((t for t in chosen if t.name not in off), key=lambda t: t.name)

    # == planning ===============================================================================================
    def plan(self, task: str, context: str, ctx: "Ctx", given: Iterable[str] = ()) -> SkillGraph | None:
        """The planner's graph for the task; None when it gave no usable plan twice and the run may use tools (the
        tool loop takes the task). ``given``: the names of the run's inputs, which its steps may read."""
        e = self.engine
        max_depth = int(ctx.h("max_depth", 1))
        if ctx.offline("plan"):
            graph = self.offline_plan(task, str(ctx.harness.get("_person") or ""))
            ctx.emit("plan", source="offline", ops=len(graph.ops), graph=graph.to_dict())
            return graph
        tools = self.tools_for(task, ctx)
        max_ops = int(ctx.h("max_ops", 12))
        system, user = prompts.plan(task, context=context, tools="\n".join(t.line() for t in tools),
                                    code_ops=e.ops.lines(), depth=ctx.depth, max_depth=max_depth, max_ops=max_ops)
        ctx.harness["_plan_context"] = context  # the later parts of a plan made in parts are planned with it
        graph: SkillGraph | None = None
        problems: list[str] = []
        previous = ""
        for attempt in range(2):
            ask = user if attempt == 0 else user + "\n\n" + prompts.plan_fix(problems, previous)
            try:
                data = ctx.ask_json("plan", system, ask)
            except Truncated:  # half a plan is no plan: ask for a shorter first part, the rest planned later
                graph, previous = None, ""
                problems = [prompts.plan_in_parts("the plan was cut off at the output limit", max(2, max_ops // 2))]
                continue
            except ValueError as exc:
                graph, problems, previous = None, [f"the answer was not JSON: {exc}"], ""
                continue
            previous = clip(prompts.as_json(data), 3000)
            graph = SkillGraph.from_plan(data)
            self.mend(graph, ctx)
            problems = graph.validate(tools=self.tool_names(ctx), skills=self.skill_names(ctx), code=e.ops.names(),
                                      can_delegate=ctx.depth < max_depth)
            if len(graph.ops) > max_ops:  # not an error of the task: a long task is planned in parts
                problems.insert(0, prompts.plan_in_parts(f"{len(graph.ops)} steps in one answer; the limit is "
                                                         f"{max_ops}", max_ops))
            problems += e.skill_rag.composition(graph)  # a skill call must pass the inputs the skill needs
            problems += doubts(graph, attempt, given=given)
            if not problems:
                break
        if graph is None or problems:
            # the tool loop, where the run may use tools: it plans as it goes; else one step that answers the task,
            # which is still an answer. Either way the run says it was not the plan.
            # Regression: a planner that wrote its tools as kinds of step twice had the task "find everything
            # about" a company answered by one step with no tools, which made the company up.
            loop = bool(self.tool_names(ctx))
            ctx.emit("plan.invalid", problems=problems[:6], fallback="loop" if loop else "one step")
            if loop:
                return None
            graph = SkillGraph.single("{{task}}")
        ctx.emit("plan", source="model", ops=len(graph.ops), graph=graph.to_dict())
        return graph

    def mend(self, graph: SkillGraph, ctx: "Ctx") -> list[str]:
        """Mend the steps whose kind is the name of a tool or a skill (``{"kind": "web_search", "args": …}``) into
        a tool or a skill step, as the planner meant them; the ids mended are returned and said in the trace.
        Regression: a planner wrote "kind": "memory_search" and "kind": "web_search" in its plan and again in the
        corrected one, so both were refused and the task ran without the tools."""
        tools, skills = set(self.tool_names(ctx)), set(self.skill_names(ctx))
        mended = []
        for op in graph.ops:
            if op.kind in OP_KINDS:
                continue
            if op.kind in tools:
                op.tool, op.kind = op.tool or op.kind, "tool"
            elif op.kind in skills:
                op.skill, op.kind = op.skill or op.kind, "skill"
            else:
                continue
            mended.append(op.id)
        if mended:
            ctx.emit("plan.mended", steps=mended)
        return mended

    def extend(self, graph: SkillGraph, states: dict[str, OpState], ctx: "Ctx", part: int) -> SkillGraph | None:
        """The next part of a plan made in parts. The planner gets its own system prompt again (a provider's
        cache serves it), the task and its context, a line for every step so far with a preview of its result
        (a step of the new part reads any of them whole as ``{{id}}``) and what it said was left."""
        return self.further(graph, states, ctx, "plan.extend", prompts.plan_extend, f"w{part}_", {"part": part},
                            remaining=graph.remaining or "(not said)", part=part)

    def revise(self, graph: SkillGraph, states: dict[str, OpState], ctx: Ctx, said: list[str],
               n: int) -> SkillGraph | None:
        """The rest of a plan after what the person added while it ran (``Runtime._revised``): ``graph`` holds the
        steps that ran, the ones not started already taken out. The planner gets its own system prompt again, the
        task, what was added and every step so far with its result, and plans the rest (purpose ``plan.revise``)."""
        window = self.further(graph, states, ctx, "plan.revise", prompts.plan_revise, f"r{n}_", {"revision": n},
                              said=said)
        ctx.amended()
        return window

    def amend(self, graph: SkillGraph, states: dict[str, OpState], ctx: "Ctx", issues: list[str],
              n: int) -> SkillGraph | None:
        """The steps a plan still needs after its answer failed its check (``reviewer``): the planner sees every step
        with its result and what the check found, and plans what gets or does the missing (purpose ``plan.amend``)."""
        return self.further(graph, states, ctx, "plan.amend", prompts.plan_amend, f"c{n}_", {"part": n, "why": "check"},
                            issues=issues, answer=graph.output)

    def further(self, graph: SkillGraph, states: dict[str, OpState], ctx: "Ctx", purpose: str, ask_with: Any,
                prefix: str, where: dict[str, Any], **more: Any) -> SkillGraph | None:
        """More steps for a plan that has run some of its own. They are checked as they will run, joined to the steps
        they read (``prefix``: for an id already taken); a plan that is not usable is asked for once more with its
        problems, and None when it is not usable twice (``plan.invalid``, which says ``where``)."""
        if ctx.offline("plan"):
            return None
        e = self.engine
        task = (e.runs.get(ctx.run_id) or {}).get("task") or ""
        max_depth, max_ops = int(ctx.h("max_depth", 1)), int(ctx.h("max_ops", 12))
        listed = "\n".join(t.line() for t in self.tools_for(task, ctx))
        system, _ = prompts.plan(task, context="", tools=listed, code_ops=e.ops.lines(), depth=ctx.depth,
                                 max_depth=max_depth, max_ops=max_ops)
        user = ask_with(task, tools=listed, context=str(ctx.harness.get("_plan_context") or ""),
                        done=self.progress(graph, states, ctx), next_id=next_step(graph), max_ops=max_ops, **more)
        known = {"tools": self.tool_names(ctx), "skills": self.skill_names(ctx), "code": e.ops.names(),
                 "can_delegate": ctx.depth < max_depth}
        problems: list[str] = []
        previous = ""
        for attempt in range(2):
            ask = user if attempt == 0 else user + "\n\n" + prompts.plan_fix(problems, previous)
            try:
                data = ctx.ask_json(purpose, system, ask)
            except Truncated:
                problems, previous = [prompts.plan_in_parts("the part was cut off at the output limit",
                                                            max(2, max_ops // 2))], ""
                continue
            except ValueError as exc:
                problems, previous = [f"the answer was not JSON: {exc}"], ""
                continue
            previous = clip(prompts.as_json(data), 3000)
            nxt = SkillGraph.from_plan(data, known=graph.ids())
            self.mend(nxt, ctx)
            if not nxt.ops:
                return nxt  # nothing left to do (or, with "more", a part the runtime refuses)
            problems = [prompts.plan_in_parts(f"{len(nxt.ops)} steps in one part; the limit is {max_ops}", max_ops)] \
                if len(nxt.ops) > max_ops else []
            trial = graph.copy()  # checked as it will run: joined to the steps it reads
            join_part(trial, nxt.copy(), {}, prefix=prefix)
            problems += trial.validate(**known) + e.skill_rag.composition(nxt) + doubts(nxt, attempt, graph.ids())
            if not problems:
                return nxt
        ctx.emit("plan.invalid", **where, problems=problems[:6])
        return None

    def reviewer(self, task: str, ctx: "Ctx") -> Any:
        """What the runtime asks once a plan has reached its answer (``Runtime.run``, ``review``): does the answer
        pass the check the run is judged by? One that does not goes back to work, ``harness.check_rounds`` times at
        most: the planner plans the steps that are still needed (``amend``), with the tools, and the plan goes on.
        None with no rounds. An answer that nothing was found is left to the tool loop (``planned``).
        Regression: a plan of a small model read one of the two files it was asked to compare and wrote no result;
        the check said so, and the answer was only rewritten as text, with the missing figure made up and the file
        still not written."""
        rounds = int(ctx.h("check_rounds", 0) or 0)
        if rounds <= 0:
            return None

        def review(graph: SkillGraph, states: dict[str, OpState], rctx: "Ctx", n: int) -> SkillGraph | None:
            if n > rounds or self.loop._stop_reason(rctx, 0, 0):
                return None
            outcome = Outcome("ok", states[graph.output].output, graph, states)
            if self.found_nothing(outcome, rctx):
                return None
            issues = self.sent_back(task, outcome.output, outcome, rctx, n - 1)
            if not issues:
                return None
            rctx.emit("plan.sent_back", n=n, of=rounds, issues=issues[:4])
            window = self.amend(graph, states, rctx, issues, n)
            if window is None or not window.ops:
                rctx.judged.settled = False  # its words are all that can still be mended (``accept``)
            else:  # a verdict holds for the work it was given on: the same words may be right once the file is written
                rctx.judged = None
            return window
        return review

    def progress(self, graph: SkillGraph, states: dict[str, OpState], ctx: "Ctx") -> str:
        """The steps so far in run order, one line each, with their results in a third of the context
        (``context_tokens`` characters): short results whole, long ones sharing what is left, at least 80
        characters each, so a long task's listing stays inside it.
        Regression: every preview was cut at 600 characters, so the planner saw a 1,151-character email cut off
        mid-sentence and could not plan from it; it had to hand the data to a step that wrote code it could not
        run (Business Bench pilot)."""
        shown = [i for i in graph.topo() if states.get(i) and states[i].status in ("done", "failed", "skipped")]
        results = {i: " ".join(as_text(states[i].output).split()) for i in shown if states[i].status == "done"}
        each = max(80, share([len(r) for r in results.values()], ctx.context_tokens() // 3))
        lines = []
        for i in shown:
            op, st = graph.op(i), states[i]
            what = op.name or clip(" ".join(str(op.prompt or op.task or op.tool or op.skill or op.code).split()), 80)
            head = f"- {i} ({op.kind}) {what}"
            if st.status == "done":
                lines.append(f"{head}: {clip(results[i], each)}")
            elif st.status == "failed":
                lines.append(f"{head} [failed: {clip(st.error, 200)}]")
            else:
                lines.append(f"{head} [skipped: {st.note}]")
        return "\n".join(lines) or "(nothing yet)"

    def offline_plan(self, task: str, person: str = "") -> SkillGraph:
        """Without a model: answer from memory when memory knows something, else one honest offline step."""
        e = self.engine
        if e.has_memory() and e.search.bm25(task, k=1, types=tuple(e.rag.types), person=person):  # what memory_ask finds
            return SkillGraph([Op("s1", "tool", name="recall from memory", tool="memory_ask",
                                  args={"question": "{{task}}"})], [], "s1")
        return SkillGraph.single("{{task}}")

    # == executing one operation ===================================================================================
    def execute(self, op: Op, env: dict[str, Any], ctx: "Ctx", *, counted: bool = False) -> Any:
        """One operation. ``counted``: its place in the run's budget is taken already (a step an agent uses as a tool)."""
        e = self.engine
        if op.kind != "code" and not op.graph and not counted:  # (what costs nothing is not counted: a process has as
            ctx.budget.charge_op()                               # many as it needs)
        if op.form is not None and op.kind in ("llm", "agent"):  # (a form may be counted)
            op = dataclasses.replace(op, form=render(op.form, env))
        if op.kind in ("llm", "agent") and by_hand.laid_out(env):  # it is told what its person wrote, and no more
            return by_hand.asked(self, op, env, ctx)
        if op.kind == "llm":
            prompt = self.bounded(op.prompt, env, op, ctx)
            system = self.system(ctx, as_text(env.get("task", "")), given=True)

            def ask(text: str, strategy: str = op.strategy or str(ctx.h("strategy", "cot"))) -> str:
                return e.reasoner.solve(text, ctx, strategy, int(ctx.h("k", 3)), system=system)[0]
            return ask(prompt) if op.form is None else self.formed(op, prompt, ctx, ask, ask)
        if op.kind == "tool":
            why = self.blocked(op.tool, ctx)
            if why:
                ctx.emit("tool.denied", tool=op.tool, reason=why)
                raise OpError(f"{op.tool} is not one of the tools this run may use{prompts.switched_off(why)}")
            args = render(op.args, env)
            args = args if isinstance(args, dict) else {}
            if (own := by_hand.own_of(op.tool, ctx)) is not None:  # a step of a process, which its agent uses as a tool
                return own.made(self, args, ctx)
            hooks, asked = e.loop_hooks, False
            if len(hooks):  # the workspace's subscriptions see a plan's tool steps as they see the loop's calls
                verdict = hooks.before_tool(Call(op.tool, args, "plan", op.id), ctx)
                if verdict.action == "deny":
                    raise OpError(prompts.hook_denied(op.tool, verdict.by, verdict.reason).removeprefix("ERROR: "))
                args = verdict.args if verdict.args is not None else args
                asked = verdict.action == "ask"
            if self.guarded(op.tool, ctx):
                held, instead = self.guard(op.tool, args, str(env.get("task") or ""), ctx,
                                           self.plan_evidence(env, ctx))
                if held:
                    raise OpError(f"{op.tool} was not run: the check before actions stopped it: {held}"
                                  + (f" Instead: {instead}" if instead else ""))
            res = ctx.tools.call(op.tool, args, ctx=ctx, approver=e.approver, **({"ask": True} if asked else {}))
            if len(hooks):
                seen = hooks.after_tool(Call(op.tool, args, "plan", op.id),
                                        HookResult(res.content if res.ok else res.error or "", res.ok), ctx)
                if not seen.ok:
                    raise OpError(seen.text or f"{op.tool} failed")
                if seen.text != res.content:
                    return seen.text
            if not res.ok:
                raise {"unsure": UnsureError, "done": DoneError}.get(res.once, OpError)(res.error or f"{op.tool} failed")
            # a step whose result is read as rows gets what the tool gave: as text, a long one is cut for a model
            return res.data if op.gives and res.data is not None else res.content
        if op.kind == "code":
            if e.ops.here(op.code):  # it works on the rows that came, and fills its arguments in for each itself
                return e.ops.run(op.code, op.args, env, ctx)
            args = render(op.args, env)
            return e.ops.run(op.code, args if isinstance(args, dict) else {})
        if op.graph:
            return self.group(op, env, ctx)
        if op.kind == "skill":
            inputs = render(op.inputs, env)
            inputs = dict(inputs) if isinstance(inputs, dict) else {}
            inputs.setdefault("task", env.get("task", ""))
            return self.call_skill(op.skill, inputs, ctx, sub=self.sub_of(ctx))
        if op.kind == "agent" and op.form is not None:  # one that answered in another form is not sent to work again
            def again(text: str) -> str:
                return e.reasoner.solve(text, ctx, "direct", system=self.system(ctx, given=True))[0]
            return self.formed(op, self.bounded(op.task, env, op, ctx), ctx, lambda _: self.delegate(op, env, ctx), again)
        if op.kind == "agent":
            return self.delegate(op, env, ctx)
        if op.kind == "human":  # the loop's way of asking (NG-803); a plan's later steps may use the answer as
            # data, so with none within harness.ask_wait the step fails, the question is withdrawn, and the
            # plan's repair decides whether to go on without it
            asked = e.ask_person(as_text(render(op.prompt, env)), ctx)
            if asked.answer is None:
                raise OpError("nobody can be asked in this run" if asked.state == "nobody" else
                              f"nobody answered the question within {asked.waited:.0f}s")
            return asked.answer
        raise OpError(f"unknown operation kind {op.kind!r}")

    def formed(self, op: Op, problem: str, ctx: "Ctx", ask: Callable[[str], Any], again: Callable[[str], Any]) -> Any:
        """The answer of a step that says what form it is to have (``Op.form``), read and checked by code. One in another
        form is asked for once more, with what is wrong with it; a second one fails the step: what comes after reads
        fields, and must not read half of them."""
        form = schema_of(op.form)
        said = ask(prompts.in_form(problem, form))
        value, wrong = answered(said, form)
        if wrong:
            ctx.emit("output.reformed", op=op.id, faults=[clip(w, 200) for w in wrong[:8]])
            value, wrong = answered(again(prompts.in_form_again(problem, form, as_text(said), wrong[:8])), form)
        if wrong:
            raise OpError("the answer is not in the form asked for: " + "; ".join(wrong[:3]))
        return value

    def sub_of(self, ctx: "Ctx") -> dict[str, Any] | None:
        """The sub-run that a step which goes on was in when the run stopped (NG-1501): it goes on too. None when it had
        opened none, or when the one it had answered and the step failed all the same: it needs a new one."""
        sub = self.engine.runs.sub(ctx.run_id, ctx.node, ctx.item) if ctx.again else None
        return None if sub is None or (sub["status"] == "ok" and ctx.again == "failed") else sub

    def unfinished(self, op: Op, env: dict[str, Any], ctx: "Ctx", why: str = "") -> tuple[bool, Any]:
        """A step whose call that acts was made and never answered (``was_done``): True, with what the steps after it
        read, when it was done; False when it was not and is to be made now. ``why``: what is known of it, when the run
        did not stop and the service did not answer."""
        done = self.was_done(op.tool, op.name, render(op.args, env), as_text(env.get("task", "")), ctx, why)
        return done, prompts.done_before(op.tool, bool(why)) if done else None

    def was_done(self, tool: str, name: str, args: Any, task: str, ctx: "Ctx", why: str = "") -> bool:
        """Whether a call that acts, made and never answered, was done: nothing here says it, so a person does (NG-1501).
        With nobody to say (``Unsettled``), or a person who stops here (a cancel), the call stays as it is written:
        whoever goes on with the run is asked again."""
        shown = {k: clip(as_text(v), 300) for k, v in args.items()} if isinstance(args, dict) else {}
        question, options = prompts.unfinished(tool, name, canonical_json(shown) if shown else "", task, why)
        for again in (False, True):
            asked = self.engine.ask_person(question if not again else prompts.unfinished_again(question, task), ctx,
                                           options=options)
            said = prompts.unfinished_said(asked.answer) if asked.state == "answered" else ""
            ctx.emit("op.unfinished", tool=tool, said=said or asked.state)
            if said in ("done", "again"):
                return said == "done"
            if said == "stop":
                ctx.budget.cancel(prompts.unfinished_stop(tool))
                raise BudgetExceeded(ctx.budget.cancelled)
            if asked.state != "answered":
                break
        raise Unsettled(prompts.unsettled(tool, why))

    def bounded(self, template: Any, env: dict[str, Any], op: Op, ctx: "Ctx") -> str:
        """A prompt rendered with each value it reads whole at most ``input_chars`` long (head and tail kept,
        the cut marked; 0 turns it off): one step's huge result never pushes the next step's instructions out of
        its context. Tool and code arguments are never shortened — they are data, not a prompt."""
        limit = int(ctx.h("input_chars", 48000))
        if limit <= 0 or not isinstance(template, str):
            return as_text(render(template, env))
        short, sizes = dict(env), {}

        def shorten(formula: str, said: str) -> str:
            if len(said) <= limit:
                return said
            sizes["= " + clip(" ".join(formula.split()), 60)] = len(said)
            return head_tail(said, limit)
        for m in REF.finditer(template):
            name = m.group(1)
            if m.group(2) or name in sizes or (value := lookup(env, name)) is MISSING:
                continue  # a field read ({{s1.title}}) takes a part of a value, not the whole of it
            text = value if isinstance(value, str) else as_text(value)
            if len(text) > limit:
                short[name], sizes[name] = head_tail(text, limit), len(text)
        said = render(template, short, shorten)
        if not isinstance(said, str):
            said = shorten(template, as_text(said)) if FORMULA in template else as_text(said)
        if sizes:
            ctx.emit("input.clipped", op=op.id, refs=sizes, limit=limit)
        return said

    def delegate(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> Any:
        sub = self.bounded(op.task, env, op, ctx).strip()
        sub = prompts.in_form(sub, schema_of(op.form)) if op.form is not None else sub
        parent_task = as_text(env.get("task", ""))
        if ctx.depth >= int(ctx.h("max_depth", 1)) or (restates(sub, parent_task) and op.meta.get("mode") != "loop"):
            why = ("the depth limit is reached" if ctx.depth >= int(ctx.h("max_depth", 1))
                   else "a sub-agent may not receive its parent's task unchanged")
            ctx.emit("agent.inline", reason=why)
            answer, _ = self.engine.reasoner.solve(sub, ctx, op.strategy or str(ctx.h("strategy", "cot")),
                                                   int(ctx.h("k", 3)),
                                                   system=self.system(ctx, parent_task, given=True))
            return answer
        result = self.run_child(sub, ctx, context=self.bounded(op.meta.get("context", ""), env, op, ctx),
                                tools=op.meta.get("tools"), role=op.meta.get("role"),
                                check=as_text(render(op.meta.get("check", ""), env)), mode=op.meta.get("mode"),
                                skill_doc=str(op.meta.get("doc") or ctx.harness.get("_skill_doc") or ""),
                                sub=self.sub_of(ctx))
        if not result.ok:
            raise OpError(f"sub-agent failed: {result.error or 'no result'}")
        if op.meta.get("check") and result.score is not None and result.score < 0.5:
            raise OpError("sub-agent result failed its check: " + "; ".join(result.issues[:3]))
        return result.output

    def run_child(self, task: str, ctx: "Ctx", *, context: str = "", tools: Any = None, role: str | None = None,
                  check: str = "", mode: str | None = None, skill_doc: str = "", read_only: bool = False,
                  sub: dict[str, Any] | None = None, own: dict[str, Any] | None = None) -> Result:
        """Spawn a sub-agent one level deeper: its own run, context, tool grant and postcondition. ``read_only``
        (NG-1208): it is granted the tools of its parent that only read, and nothing else. ``sub``: the run it had when
        its parent stopped (NG-1501): one that had finished gives its result, another goes on. ``own``: settings of this
        sub-agent alone (``agent.by_hand``)."""
        e = self.engine
        if sub is not None and sub["status"] == "ok":
            return Result(sub["id"], "ok", made_of(e.store, sub["id"], sub["output"]), sub["score"],
                          sub.get("task_type") or "general")
        harness = inherited(ctx.harness)  # the parent's grant of tools, if it has one
        harness.update({"_context": context, "_check": check, "_skill_doc": skill_doc})
        if read_only:
            tools = [n for n in self.tool_names(ctx) if (t := ctx.tools.get(n)) is not None and t.risk == "read"]
            harness.update({"_tools": tools, "_read_only": True})
        if isinstance(tools, list) and tools:  # a step may narrow its parent's grant, never widen it
            parent = harness.get("_tools")
            harness["_tools"] = [str(t) for t in tools if parent is None or str(t) in {str(p) for p in parent}]
        if role:
            harness["_role"] = str(role)
        harness.update(own or {})
        child = e.open_run(task, kind="agent", parent=ctx, depth=ctx.depth + 1, harness=harness, again=sub)
        child = dataclasses.replace(child, skills=ctx.skills)
        try:
            transcript, messages, going = self.left(sub, child) if sub is not None else (None, [], None)
            result = self.resume(task, child, transcript, messages) if messages else \
                self.solve(task, child, mode=mode, going=going)
        except BudgetExceeded as exc:
            e.close_run(child, "failed", error=str(exc))
            raise
        except Exception as exc:
            e.close_run(child, "failed", error=f"{type(exc).__name__}: {exc}")
            raise OpError(f"sub-agent crashed: {exc}") from exc
        e.close_run(child, result.status, output=result.output, error=result.error or None, score=result.score)
        return result

    def left(self, run: dict[str, Any], ctx: "Ctx") -> tuple[Any, list[Any], Progress | None]:
        """What a run that stopped left to go on from: its tool loop's transcript and conversation, or what its graph had
        come to; nothing when it had begun neither."""
        store, tools = self.engine.store, ctx.tools
        transcript, messages = Transcript.load(store, run["id"], hide=tools.sensitive)
        if messages:
            return transcript, messages, None

        def repeats(name: str) -> bool:
            tool = tools.get(name)
            return tool is not None and tool.risk_for is None and tool.risk in REPEATED
        return transcript, [], Progress.load(store, run["id"], hide=tools.sensitive, repeats=repeats,
                                             afresh=run["status"] in ("failed", "cancelled"))

    def call_skill(self, name: str, inputs: dict[str, Any], ctx: "Ctx", *, sub: dict[str, Any] | None = None) -> Any:
        """Run a skill's graph as a child run (skills compose; a skill never calls itself). ``sub``: the run it had when
        its parent stopped (NG-1501): one that had finished gives its result, another goes on."""
        e = self.engine
        if sub is not None and sub["status"] == "ok":
            return made_of(e.store, sub["id"], sub["output"])
        if name in ctx.skills:
            raise OpError(f"skill {name!r} would call itself")
        sk = e.skills.get(name)
        if sk is None or sk.status == "retired":
            raise OpError(f"no usable skill named {name!r}")
        missing = sk.skill_graph().missing(inputs)
        if missing:  # the step forgot what the skill reads: a repair can add it
            raise OpError(needs_inputs(f"skill {name!r}", missing) + " (pass it in the step's \"inputs\")")
        task = as_text(inputs.get("task", ""))
        harness = {**inner(ctx), "_skill_doc": sk.doc}
        child = e.open_run(task or name, kind="skill", parent=ctx, depth=ctx.depth, skill=name, harness=harness,
                           again=sub)
        child = dataclasses.replace(child, skills=ctx.skills + (name,))
        going = self.left(sub, child)[2] if sub is not None else None
        given = {**inputs, "task": task}
        if going is None:
            child.emit("skill.selected", skill=name, version=sk.version, status=sk.status)
            going = self.writes(child, mode="skill", skill=name, version=sk.version, inputs=given)
        else:  # it goes on as the version it began with
            sk = e.skills.get(name, going.about.get("version")) or sk
        try:
            outcome = self.runtime.run(sk.skill_graph(), child, inputs=given, progress=going)
        except BudgetExceeded as exc:
            e.close_run(child, "failed", error=str(exc))
            raise
        e.runs.save_graph(child.run_id, outcome.realized(ctx.tools.sensitive))
        e.close_run(child, outcome.status, output=outcome.output, error=outcome.error or None)
        if ctx.record:
            change = e.skills.record(name, sk.version, ok=outcome.status == "ok", model=e.model_name(),
                                     task=task or None)
            if change:
                ctx.emit(f"skill.{change}", skill=name)
        if outcome.status != "ok":
            raise OpError(f"skill {name} failed: {outcome.error}")
        return outcome.output

    def group(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> Any:
        """The steps of a group (``Op.graph``) on the rows it takes, once: a run of its own, whose steps read the ones
        around it too. Of a group whose rows go round (``Op.again``) it is one time round, on the rows still to go; what
        left it before is given with what leaves it now."""
        e, flow, graph = self.engine, env["$"], op.inside()
        graph.by_hand = flow.graph.by_hand
        prev = env.get("prev") if op.again and env.get("iter") else None
        taken = part(prev, op.again) if prev is not None else None
        if taken is None:
            came = flow.came()
            taken = Rows(came, of=[[i] for i in range(len(came))])
        of = getattr(taken, "of", None) or [[] for _ in taken]
        sub, base = self.sub_of(ctx), {"task": env.get("task", ""), **flow.inside(graph, env, taken)}
        if sub is not None and sub["status"] == "ok" and (had := Progress.load(e.store, sub["id"])) is not None:
            graph, states = self.runtime.ended(had)  # it had ended, and this step had not said so
        else:
            child = e.open_run(op.label(), kind="skill", parent=ctx, depth=ctx.depth, harness=inner(ctx), again=sub)
            child = dataclasses.replace(child, skills=ctx.skills)
            going = self.left(sub, child)[2] if sub is not None else None
            try:
                outcome = self.runtime.run(graph, child, inputs=base, progress=going or self.writes(child, mode="group"))
            except BudgetExceeded as exc:
                e.close_run(child, "failed", error=str(exc))
                raise
            e.runs.save_graph(child.run_id, outcome.realized(ctx.tools.sensitive))
            e.close_run(child, outcome.status, output=outcome.output, error=outcome.error or None)
            if outcome.status != "ok":
                raise OpError(outcome.error)
            graph, states = outcome.graph, outcome.states
        made = Flow(graph, states, graph.output, {"inputs": base}).left()
        answer = getattr(prev, "answer", None) or reply_of(graph, states)  # (the first one that was given is the one)

        def known(rows: Any, before: Any = ()) -> Rows:  # by the numbers of the rows that came to the group
            back = [[n for k in o for n in (of[k] if k < len(of) else [])] for o in rows.of]
            return Rows([*before, *rows], of=[*(getattr(before, "of", None) or [[] for _ in before]), *back], answer=answer)
        if not isinstance(made, Exits):
            return known(made)
        return Exits({k: known(v, (part(prev, k) or []) if k != op.again else []) for k, v in made.items()}, answer=answer)

    # == repair =================================================================================================
    def repair(self, graph: SkillGraph, op: Op, error: str, states: dict[str, OpState], ctx: "Ctx",
               edits_left: int, replans_left: int) -> dict[str, Any] | None:
        if ctx.offline("repair"):
            return None
        e = self.engine
        task = (e.runs.get(ctx.run_id) or {}).get("task") or ""
        system, user = prompts.repair(task, graph.summary(states), op.describe(), clip(error, 1500), edits_left)
        data = ctx.ask_json("repair", system, user)
        action = str(data.get("action") or "").lower()
        why = str(data.get("why") or "")
        known = dict(tools=self.tool_names(ctx), skills=self.skill_names(ctx), code=e.ops.names(),
                     can_delegate=ctx.depth < int(ctx.h("max_depth", 1)))
        if action == "retry":
            return {"action": "retry", "why": why}
        if action == "replace" and isinstance(data.get("step"), dict):
            step = {**data["step"], "id": op.id}
            sub = SkillGraph.from_plan({"steps": [{k: v for k, v in step.items() if k != "after"}]})
            if not sub.ops or sub.validate(**known):
                return None
            return {"action": "replace", "op": sub.ops[0], "why": why}
        if action == "replan" and replans_left > 0:
            done = "\n".join(f"- {i}: {clip(as_text(s.output), 500)}" for i, s in states.items() if s.status == "done")
            tools = self.tools_for(task, ctx)
            sys2, _ = prompts.plan(task, context="", tools="\n".join(t.line() for t in tools), code_ops=e.ops.lines(),
                                   depth=ctx.depth, max_depth=int(ctx.h("max_depth", 1)),
                                   max_ops=int(ctx.h("max_ops", 12)))
            data2 = ctx.ask_json("replan", sys2, prompts.replan(task, done or "(nothing yet)", f"{op.id}: {error}"))
            sub = SkillGraph.from_plan(data2)
            if not sub.ops or sub.validate(**known, max_ops=int(ctx.h("max_ops", 12))):
                return None
            return {"action": "replan", "graph": sub, "why": why}
        return None

    # == verification ===========================================================================================
    def accept(self, task: str, output: Any, ctx: "Ctx", chosen: Skill | None, evidence: str = "",
               outcome: Outcome | None = None) -> tuple[float | None, list[str], Any, dict[str, Any] | None]:
        """Judge a finished result: by its checklist, item by item, or, with none, by the verifier; either one
        refines it once against what failed (score, issues, output, checklist verdict). ``evidence``: what the
        result rests on (``evidence``), which the verifier judges it by and a refinement is written from.
        ``outcome``: the run's steps, by which ``harness.verify_after`` may leave the result unchecked (``unchecked``);
        a checklist the person gave is always judged."""
        given = bool(ctx.harness.get("_checklist"))
        skip = self.unchecked(outcome, ctx) if outcome is not None and not given else ""
        if not given and self.spent(ctx):  # NG-1311: written with the last of the day's tokens
            skip = "the limit of tokens is used up"  # an answer nobody checked is worth more than none
        if skip:
            ctx.emit("verify.skipped", reason=skip)
            return None, [], output, None
        said = ctx.judged if ctx.judged is not None and ctx.judged.output == output else None
        if said is not None and said.settled:  # the run's own check judged this very answer (NG-1207)
            return said.score, said.issues, output, said.checklist
        cl = self.engine.checker.gather(task, ctx, skill=chosen) if given or ctx.h("verify", True) else None
        if cl is not None and cl.items:  # a checklist decides, item by item, instead of one holistic grade
            return self.accept_check(task, output, cl, ctx, evidence)
        if chosen is not None and chosen.by_hand:  # a person laid out its steps: what they want checked is a checklist
            ctx.emit("verify.skipped", reason="its steps were laid out by hand, and it has no checklist")
            return None, [], output, None
        if ctx.h("verify", True) and not ctx.offline("verify"):
            score, issues, output = self.verify(task, output, ctx, checks=str(ctx.harness.get("_check") or ""),
                                                evidence=evidence, said=said)
            return score, issues, output, None
        return None, [], output, None

    @staticmethod
    def spent(ctx: "Ctx") -> bool:
        """Whether the run has used the last of its tokens: a check it starts would only end it, answer and all.
        Regression: with ``check_rounds`` on, an answer written with the last of the day's tokens was lost to the check
        that came after it."""
        return bool(ctx.budget.max_tokens and ctx.budget.tokens >= ctx.budget.max_tokens and not ctx.budget.cancelled)

    def sent_back(self, task: str, answer: Any, outcome: Outcome, ctx: "Ctx", n: int) -> list[str]:
        """What the answer number ``n`` (0 the first) of the tool loop, or of a plan, still lacks, by the check the run
        is judged by: its checklist, or the verifier. [] when it stands, or when nothing checks it. The loop then goes
        on with its tools (``harness.check_rounds``, NG-1207), a plan with the steps still needed (``reviewer``), and
        the verdict on the answer the run ends with is the run's own.
        Regression: an answer that failed its check was only rewritten as text, with no tool to call, so a figure
        nobody had looked up, a file not written or a step not taken stayed missing, however well it was worded.
        Nothing is sent back once a person has not allowed a call of the run: their no is final (NG-1209).
        Regression: an answer that said the person had refused the letter failed its check («the letter is not
        sent»), went back to work, and the person was asked about the same letter again."""
        ctx.judged = None
        added = ctx.budget.additions(heard=True) if ctx.depth == 0 else []
        task = prompts.task_with(task, added) if added else task  # as ``as_it_stands``: with what the person added
        given = bool(ctx.harness.get("_checklist"))
        if not given and (self.unchecked(outcome, ctx) or self.spent(ctx)):
            return []
        evidence = self.evidence(outcome, ctx)
        cl = self.engine.checker.gather(task, ctx) if given or ctx.h("verify", True) else None
        if cl is not None and cl.items:
            score, issues, _, verdict = self.accept_check(task, answer, cl, ctx, evidence, refine=False, iteration=n)
            ctx.judged = Judged(answer, score, issues, verdict)
            return [] if meets(verdict, 1.0) or ctx.budget.refused else issues
        if not ctx.h("verify", True) or ctx.offline("verify"):
            return []
        passed, score, issues = self.grade(task, answer, ctx, checks=str(ctx.harness.get("_check") or ""),
                                           evidence=evidence)
        ctx.judged = Judged(answer, score, issues)
        return issues if passed is False and not ctx.budget.refused else []

    def unopened(self, ctx: "Ctx") -> list[str]:
        """The files a listing showed the run and nothing in its tree opened, by its events (NG-1404); [] when something
        ran that may have read them unseen: a command, or a tool of another program that names no file.
        Regression: a small model listed three notes, read two and made up what the third says (who answers for what);
        the check saw only the steps that were taken, and passed the answer with 1.00."""
        run = self.engine.runs.get(ctx.run_id) or {}
        listed: dict[str, None] = {}
        opened: set[str] = set()
        for ev in self.engine.events.of_tree(run.get("root_id") or ctx.run_id):
            data = ev["data"]
            if ev["type"] != "tool.result" or not data.get("ok", True):
                continue
            files, tool = [f["path"] for f in data.get("files") or [] if f.get("path")], ctx.tools.get(str(data.get("tool")))
            if tool is None or tool.risk == "exec" or (tool.source in UNSEEN and not files):
                return []
            if tool.name == "fs_list":
                listed.update(dict.fromkeys(files))
            else:
                opened.update(files)
        return [path for path in listed if path not in opened]

    def evidence(self, outcome: Outcome, ctx: "Ctx", *, check: bool = True) -> str:
        """What a run's answer rests on, for its check: the context given with the task, as the run read it, and
        each step the run took with its arguments and what it returned, in as much room as the context has
        (twice ``context_tokens`` characters): short results whole, long ones sharing what is left. When there
        are too many steps for each to keep ``EVIDENCE_STEP`` characters, the steps at both ends are shown, the
        first (the reads a run starts from) and the most recent (the steps that made its answer), each result
        shortened past a quarter of ``context_tokens``.
        Regression: the verifier saw only the task and the answer, so it could not tell a figure a tool returned
        from an invented one, and it failed answers that rightly asked the person to confirm first.
        Regression: the check then cut the context to 16,000 characters, a result to 1,500 and a call's arguments
        to 300, so it missed the date of birth an answer quoted from an earlier turn, the price a search returned
        in its middle and the payment a booking named (τ²-bench pilot).
        Regression: it kept only the most recent steps, so after a long run it never saw the files the answer was
        drawn from: "(13 earlier steps not shown)" hid the policy and five reports; and it cut every result past
        6,000 characters, so a dump of the input files lost the notes that held the task's rules, though the
        room left beside the short steps would have held them whole (Business Bench pilot)."""
        budget = ctx.context_tokens()
        told = prompts.caller_instructions(str(ctx.harness.get("_instructions") or ""))  # NG-1203: what the answer
        parts = [head_tail(told, budget * 2)] if told else []                            # was told to be is no issue
        wishes = prompts.person_preferences(ctx.wishes)  # nor is the form they like
        if wishes:
            parts.append(wishes)
        given = str(ctx.harness.get("_context") or "").strip()
        if given:  # bounded as the run's own context is (engine.run): the check reads what the run read
            parts.append("## Context given with the task\n" + head_tail(given, budget * 2))
        heads, bodies = [], []
        for op in outcome.graph.ops:
            st = outcome.states.get(op.id)
            if op.id == outcome.graph.output or st is None or st.status not in ("done", "failed"):
                continue  # the answer itself is shown as the result
            heads.append(f"- {step_line(op)} → ")
            body = as_text(st.output) if st.status == "done" else f"FAILED: {st.error}"
            if op.kind == "tool" and ctx.tools.sensitive(op.tool):  # the check reads the status, not the
                body = kept(body)                                            # screen (untrusted, and not kept)
            bodies.append(body.strip())
        room = 2 * budget  # the bound the context given with the task has (engine.run)
        each = share([len(b) for b in bodies], room - sum(len(h) + 40 for h in heads))  # 40: a cut's marker
        if each < EVIDENCE_STEP:
            each, room = max(EVIDENCE_STEP, budget // 4), budget
        lines = [h + head_tail(b, each) for h, b in zip(heads, bodies)]
        budget = room
        first: list[str] = []
        last: list[str] = []  # most recent first
        used, i, j = 0, 0, len(lines) - 1
        while i <= j:  # the last step, the first, the one before the last, the second, …, while they fit
            latest = len(last) <= len(first)
            line = lines[j] if latest else lines[i]
            if (first or last) and used + len(line) > budget:
                break
            if latest:
                last.append(line)
                j -= 1
            else:
                first.append(line)
                i += 1
            used += len(line) + 1
        if lines:
            skipped = len(lines) - len(first) - len(last)
            shown = first + ([f"({skipped} steps in between not shown)"] if skipped else []) + last[::-1]
            parts.append("## Steps the run took, with what they returned (oldest first)\n" + "\n".join(shown))
        missed = self.unopened(ctx) if check else []  # nothing for the check before an action (``guard``)
        if missed:
            parts.append(prompts.not_opened(missed))
        return "\n\n".join(parts)

    def verify(self, task: str, output: Any, ctx: "Ctx", *, checks: str = "", evidence: str = "",
               said: Judged | None = None) -> tuple[float | None, list[str], Any]:
        """The verifier's verdict on a result, which is reworded once against what is wrong with it (score, issues,
        output). ``said``: the verdict it already has, from a plan that found no step to add for it."""
        passed, score, issues = (False, said.score, said.issues) if said is not None else \
            self.grade(task, output, ctx, checks=checks, evidence=evidence)
        if passed is None or score is None:
            return None, [], output
        if not passed and issues and ctx.h("refine", True):
            improved = ctx.text("refine", self.system(ctx),
                                prompts.refine(task, as_text(output), "\n".join(f"- {i}" for i in issues), evidence))
            try:
                v2 = self._judge(task, improved, ctx, checks, evidence)
            except ValueError:
                v2 = {}
            passed2, score2, issues2 = _verdict(v2)
            ctx.emit("verify", passed=passed2, score=score2, issues=issues2[:4], refined=True)
            if score2 >= score:
                output, score, issues = improved, score2, issues2
        return score, issues, output

    def grade(self, task: str, output: Any, ctx: "Ctx", *, checks: str = "", evidence: str = ""
              ) -> tuple[bool | None, float | None, list[str]]:
        """The verifier's verdict on a result: whether it passes (None when it did not answer in JSON), its score,
        what is wrong with it."""
        try:
            v = self._judge(task, output, ctx, checks, evidence)
        except ValueError:
            ctx.emit("verify", passed=None, error="the verifier did not answer in JSON")
            return None, None, []
        passed, score, issues = _verdict(v)
        ctx.emit("verify", passed=passed, score=score, issues=issues[:4])
        return passed, score, issues

    @staticmethod
    def _judge(task: str, output: Any, ctx: "Ctx", checks: str, evidence: str) -> Any:
        """The verifier's answer about a result, shown whole where its model has room for it (``Ctx.result_chars``);
        a longer one loses its middle at a mark, and the verifier is told what it does not see (NG-1210)."""
        text = as_text(output)
        limit = ctx.result_chars("verify")
        return ctx.ask_json("verify", *prompts.verify(task, head_tail(text, limit), checks, evidence,
                                                      refused=list(ctx.budget.refused),
                                                      unseen=max(0, len(text) - limit)))

    # == the check before an action ==============================================================================
    def guarded(self, tool: str, ctx: "Ctx") -> bool:
        """Whether a call of ``tool`` is checked before it runs (``harness.guard``): ``true`` checks every tool whose
        risk is not "read", a list the tools it names. Never offline, where no model can judge."""
        want = ctx.h("guard", False)
        if not want or ctx.offline("guard"):
            return False
        return self.acts(tool, ctx)

    def acts(self, tool: str, ctx: "Ctx") -> bool:
        """Whether a call of ``tool`` changes something or hands the work over: one ``harness.guard`` names, when it
        is a list, else one whose risk is not "read"."""
        want = ctx.h("guard", False)
        if isinstance(want, (list, tuple, set)):
            return tool in want
        found = ctx.tools.get(tool)
        return found is not None and found.risk != "read"

    def does(self, op: Op, ctx: "Ctx") -> bool:
        """Whether a step of a plan may have changed something: a tool whose risk is not "read", a skill or a group with
        such a step, a sub-agent that was not granted only tools that read."""
        def reads(name: Any) -> bool:
            tool = ctx.tools.get(str(name))
            return tool is not None and tool.risk == "read"
        if op.kind == "tool":
            return not reads(op.tool)
        if op.kind == "agent":
            granted = op.meta.get("tools")
            return not (isinstance(granted, list) and granted and all(reads(t) for t in granted if not isinstance(t, dict))
                        and not any(self.does(t, ctx) for t in op.held()))
        if (inside := op.inside()) is not None:
            return any(self.does(o, ctx) for o in inside.ops)
        if op.kind == "skill" and op.skill not in ctx.skills:
            sk = self.engine.skills.get(op.skill)
            inner = dataclasses.replace(ctx, skills=ctx.skills + (op.skill,))
            return sk is not None and any(self.does(o, inner) for o in sk.skill_graph().ops)
        return False

    def unchecked(self, outcome: Outcome, ctx: "Ctx") -> str:
        """Why a finished result is not checked, "" when it is (``harness.verify_after``): "any", the default, checks
        every result; "tools" one whose run called a tool; "writes" one whose run called a tool that acts
        (``acts``), tried or held back. A sub-agent's or a skill's step counts as both: what it called is not
        seen here. The check before actions still judges each call that acts, before it runs.
        Regression: every turn of a conversation was checked after it, one model call each, where the checks
        that held back wrong actions were the ones before a write; in the first τ²-bench pilot the checks after
        turns were 45 of its 167 model calls."""
        when = str(ctx.h("verify_after", "any") or "any").strip().lower()
        if when not in ("tools", "writes"):
            return ""
        steps = [op for op in outcome.graph.ops if op.id != outcome.graph.output and op.kind in ("tool", "agent",
                                                                                               "skill")]
        if when == "tools":
            return "" if steps else "no tool was called"
        acted = any(op.kind != "tool" or self.acts(str(op.tool or op.name or ""), ctx) for op in steps)
        return "" if acted else "no tool that acts was called"

    def rules_checklist(self, ctx: "Ctx") -> tuple[str, dict[str, Any] | None]:
        """The conditions the rules given with a run (``harness.rules``) set before each tool the check before
        actions covers, as (key, checklist): made by a model once (``prompts.rules_checklist``, on the check's own
        model) and kept as a file (``harness.checklist_dir``, else the workspace's ``checklists/``), so every check
        under the same rules, in every run and conversation, judges by the same list. ("", None) without rules or
        with ``guard_checklist`` off; (key, None) when no list could be made: the check then judges by the rules
        in the context alone. The key covers the rules, the tools, the check's model and the reader's prompt.
        Regression: a judge given only the rules allowed a certificate and a cancellation the rules forbid, each
        under a condition with more than one part (τ²-bench tasks 5 and 0)."""
        rules = str(ctx.h("rules", "") or "").strip()
        if not rules or not ctx.h("guard_checklist", True):
            return "", None
        grant = self.granted(ctx)
        names = sorted(n for n in (grant if grant is not None else (t.name for t in ctx.tools.offered()))
                       if self.guarded(n, ctx))
        if not names:
            return "", None
        tools = [(n, getattr(ctx.tools.get(n), "description", "") or "") for n in names]
        role = ctx.role_for("guard")
        model = self.engine.router.for_role(role, ctx.preset)
        key = short_hash(canonical_json({"rules": rules, "tools": tools, "role": role,
                                         "model": str(getattr(model, "name", "") or type(model).__name__),
                                         "prompt": prompts.rules_checklist("", [])[0]}))
        with self._checklist_lock:
            if key in self._checklists:
                return key, self._checklists[key]
            where = self._checklist_dir(ctx)
            path = where / f"{key}.json"
            made = None
            if path.exists():
                try:
                    made = _checklist(json.loads(path.read_text(encoding="utf-8")), names)
                except (OSError, ValueError):
                    made = None
                if made:
                    ctx.emit("guard.checklist", key=key, made=False, items=_count(made))
            if not made:
                error = "no checklist could be read"
                try:
                    made = _checklist(ctx.ask_json("guard.checklist", *prompts.rules_checklist(rules, tools),
                                                   role=role, max_tokens=4096), names)
                except ValueError:  # unreadable or cut off (Truncated is one): judge by the rules alone
                    made = None
                except BudgetExceeded:
                    raise
                except Exception as exc:  # the call itself failed: judge by the rules alone, and say why
                    made, error = None, clip(f"{type(exc).__name__}: {exc}", 300)
                if made:
                    try:
                        where.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps({"key": key, "tools": names, **made}, ensure_ascii=False,
                                                   indent=1) + "\n", encoding="utf-8")
                    except OSError as exc:  # not kept: this agent still uses it
                        ctx.emit("guard.checklist", key=key, kept=False, error=clip(str(exc), 200))
                    ctx.emit("guard.checklist", key=key, made=True, items=_count(made))
                else:
                    ctx.emit("guard.checklist", key=key, made=False, error=error)
            self._checklists[key] = made
            return key, made

    def _checklist_dir(self, ctx: "Ctx") -> Path:
        return Path(str(ctx.h("checklist_dir", "") or "")).expanduser() if ctx.h("checklist_dir") \
            else self.engine.workspace.home / "checklists"

    @staticmethod
    def records(ctx: "Ctx") -> list[dict[str, Any]]:
        """What the run's tools returned, oldest first: the records an integration gives with the task
        (``harness._records``: earlier turns of a conversation), then the calls this run made that worked
        (``Ctx.reads``, kept while ``harness.guard_code`` is on)."""
        given = ctx.harness.get("_records")
        return [r for r in (given if isinstance(given, list) else []) if isinstance(r, dict)] + list(ctx.reads)

    def rule_tests(self, tool: str, action: str, key: str, conditions: list[str], ctx: "Ctx"
                   ) -> list[dict[str, Any]] | None:
        """The tests of ``conditions`` for ``tool`` (``prompts.rules_code``): written by a model in the check's role
        at the first check of the tool, from the records the run has then, and kept beside the rules' checklist
        (``checklist_dir``), so every later check under the same rules reads the same tests. Each item is
        ``{"condition", "test"}``, the test ``None`` where the records cannot decide the condition or the test
        written is refused (``rulecode.check``). None when none could be written: the model's check then judges
        alone, and the next check asks again."""
        found = ctx.tools.get(tool)
        role = ctx.role_for("guard")
        model = self.engine.router.for_role(role, ctx.preset)
        code_key = short_hash(canonical_json({
            "checklist": key, "tool": tool, "conditions": conditions, "role": role,
            "model": str(getattr(model, "name", "") or type(model).__name__),
            "prompt": prompts.rules_code("", "", {}, "", "", [])[0]}))
        with self._checklist_lock:
            if code_key in self._codes and self._codes[code_key] is not None:
                return self._codes[code_key]
            path = self._checklist_dir(ctx) / f"{key}.code.{code_key}.json"
            if path.exists():
                try:
                    kept = _tests(json.loads(path.read_text(encoding="utf-8")).get("tests"), conditions)
                except (OSError, ValueError, AttributeError):
                    kept = None
                if kept is not None:
                    ctx.emit("guard.code", tool=tool, key=code_key, made=False, tests=_decided(kept))
                    self._codes[code_key] = kept
                    return kept
            lines = [f"- {r.get('tool')} {canonical_json(r.get('args') or {})} → "
                     f"{head_tail(as_text(r.get('result')), 1500)}" for r in self.records(ctx)[-30:]]
            try:
                made = _tests(ctx.ask_json("guard.code", *prompts.rules_code(
                    tool, getattr(found, "description", "") or "", getattr(found, "parameters", {}) or {}, action,
                    head_tail("\n".join(lines), 24000), conditions), role=role, max_tokens=4096).get("tests"),
                    conditions)
                error = "" if made is not None else "no tests could be read"
            except BudgetExceeded:
                raise
            except (ValueError, AttributeError):
                made, error = None, "no tests could be read"
            except Exception as exc:  # the call itself failed: the model's check judges alone, and says why
                made, error = None, clip(f"{type(exc).__name__}: {exc}", 300)
            if made is None:
                ctx.emit("guard.code", tool=tool, key=code_key, made=False, error=error)
                return None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"key": code_key, "checklist": key, "tool": tool, "tests": made},
                                           ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            except OSError as exc:  # not kept: this agent still uses them
                ctx.emit("guard.code", tool=tool, key=code_key, kept=False, error=clip(str(exc), 200))
            ctx.emit("guard.code", tool=tool, key=code_key, made=True, tests=_decided(made),
                     refused=[t["refused"] for t in made if t.get("refused")][:5])
            self._codes[code_key] = made
            return made

    def code_check(self, tool: str, args: dict[str, Any], action: str, key: str, conditions: list[str], ctx: "Ctx"
                   ) -> tuple[str, str] | None:
        """(condition, test) of the first condition whose test the records show false, else None
        (``harness.guard_code``). A test that is true or undecided stops nothing: only the model's check may let a
        call through. Each evaluation is a ``guard.tests`` event: what held, what did not, what stayed open."""
        tests = self.rule_tests(tool, action, key, conditions, ctx)
        if not tests:
            return None
        records = self.records(ctx)
        verdicts: list[dict[str, Any]] = []
        broken = None
        for item in tests:
            if not item.get("test"):
                continue
            value, why = rulecode.evaluate(item["test"], args, records)
            verdicts.append({"condition": clip(item["condition"], 160), "holds": value,
                             **({"why": clip(why, 160)} if why else {})})
            if value is False and broken is None:
                broken = (item["condition"], item["test"])
        ctx.emit("guard.tests", tool=tool, results=verdicts, held=bool(broken))
        return broken

    def guard(self, tool: str, args: dict[str, Any], task: str, ctx: "Ctx", evidence: str = "") -> tuple[str, str]:
        """The check of one call before it runs: ("", "") when it may run, else why not and what to do instead.
        ``evidence``: what the run knows (the context given with the task and the steps so far). With rules given
        (``harness.rules``), the conditions their checklist sets for this tool are checked one by one
        (``rules_checklist``). A check whose answer cannot be read holds the call back: an action that should
        not have run cannot be taken back.
        Regression: the only check came after the run's answer, when the tool had already run: in τ²-bench both
        agents sent a $50 certificate the airline's rules did not allow, and the check could only judge the
        reply that followed.
        A verdict may list the conditions it checked (``{"conditions": [{"condition", "holds", "evidence"}]}``);
        one it shows not to hold holds the call back even if the verdict says allow."""
        found = ctx.tools.get(tool)
        action = f"{tool} {canonical_json(args)}"
        key, made = self.rules_checklist(ctx)
        conditions = (made["general"] + made["tools"].get(tool, [])) if made else []
        if conditions and ctx.h("guard_code", False):  # a condition the records decide is decided with no model
            broken = self.code_check(tool, args, action, key, conditions, ctx)
            if broken:
                reason = f"what the tools returned shows a condition of the rules does not hold: {broken[0]}"
                ctx.emit("guard", tool=tool, action=clip(action, 600), allowed=False, reason=clip(reason, 300),
                         by="code", test=clip(broken[1], 300), checklist=key)
                return reason, ""
        try:
            v = ctx.ask_json("guard", *prompts.guard(task, action, found.description if found else "", evidence,
                                                     conditions=conditions))
        except ValueError:
            ctx.emit("guard", tool=tool, action=clip(action, 600), allowed=False, reason="no readable answer",
                     **({"checklist": key} if made else {}))
            return "the check gave no readable answer, so the call was held back.", ""
        except BudgetExceeded:
            raise
        except Exception as exc:  # the check's model could not be reached: held back, said so, and recorded
            error = clip(f"{type(exc).__name__}: {exc}", 300)
            ctx.emit("guard", tool=tool, action=clip(action, 600), allowed=False, reason="the check could not run",
                     error=error, **({"checklist": key} if made else {}))
            return (f"the check before this action could not run ({error}), so the call was not made",
                    "tell the person this step cannot be done right now")
        allow = v.get("allow") if isinstance(v, dict) else None
        allowed = allow is True or str(allow).strip().lower() in ("true", "yes")
        reason = " ".join(str(v.get("reason") or "").split()) if isinstance(v, dict) else ""
        instead = " ".join(str(v.get("instead") or "").split()) if isinstance(v, dict) else ""
        listed = v.get("conditions") if isinstance(v, dict) else None
        unmet = [c for c in listed if isinstance(c, dict) and str(c.get("holds")).strip().lower() in ("false", "no")] \
            if isinstance(listed, list) else []
        if allowed and unmet:  # the verdict's own conditions decide: one it shows unmet holds the call back
            allowed = False
            reason = " ".join(f"{unmet[0].get('condition') or 'a condition'} does not hold: "
                              f"{unmet[0].get('evidence') or 'nothing shows it'}".split())
        ctx.emit("guard", tool=tool, action=clip(action, 600), allowed=allowed, reason=clip(reason, 300),
                 **({"instead": clip(instead, 300)} if instead and not allowed else {}),
                 **({"checklist": key} if made else {}))
        if allowed:
            return "", ""
        return reason or "it does not follow the rules given with the task.", instead

    def plan_evidence(self, env: dict[str, Any], ctx: "Ctx") -> str:
        """What a plan's step rests on, for the check before its action: the context given with the task and what
        the plan holds so far (its inputs and the results of its earlier steps), each shortened past
        ``EVIDENCE_STEP`` characters."""
        parts = []
        given = str(ctx.harness.get("_context") or "").strip()
        if given:
            parts.append("## Context given with the task\n" + head_tail(given, ctx.context_tokens() * 2))
        held = [f"- {k}: {head_tail(as_text(v).strip(), EVIDENCE_STEP)}" for k, v in env.items()
                if k not in ("task", "nodes") and v not in (None, "")]
        if held:
            parts.append("## What the plan has so far (inputs and earlier steps' results)\n" + "\n".join(held))
        return "\n\n".join(parts)

    def accept_check(self, task: str, output: Any, cl: Checklist, ctx: "Ctx", evidence: str = "", *,
                     refine: bool = True, iteration: int = 0) -> tuple[float | None, list[str], Any, dict[str, Any]]:
        """Judge a result by its checklist; when items fail, refine it once against exactly those items and keep
        the refined result only if it is better and loses no must that passed (score, issues, output, verdict).
        ``refine`` False: only judge it (the tool loop works on it itself: ``sent_back``)."""
        checker = self.engine.checker
        summary = checker.evaluate(cl, task, output, ctx)
        if refine and not meets(summary, 1.0) and ctx.h("refine", True) and not ctx.offline("refine"):
            issues = issues_of(summary)
            if issues:
                improved = ctx.text("refine", self.system(ctx),
                                    prompts.refine(task, as_text(output), "\n".join(f"- {i}" for i in issues),
                                                   evidence))
                second = checker.evaluate(cl, task, improved, ctx)
                kept = better(second, summary)
                ctx.emit("checklist.refined", kept=kept, before=render_check(summary, texts=False),
                         after=render_check(second, texts=False), regressed=regressed(second, summary))
                if kept:
                    output, summary, iteration = improved, second, 1
        checker.save(ctx.run_id, cl, summary, iteration=iteration)
        verdict = {"id": cl.id, "version": cl.version, "key": cl.key,
                   **{k: summary[k] for k in ("status", "score", "passed", "of", "musts", "wants", "failed",
                                              "unknown", "coverage")}}
        return summary["score"], issues_of(summary), output, verdict

    # == recording and crystallization ==============================================================================
    def record(self, task: str, ctx: "Ctx", result: Result, outcome: Outcome, chosen: Skill | None, *,
               replaced: str | None = None) -> None:
        if ctx.harness.get("_exact"):  # what a step of a process did is no experience for other tasks: its next run is
            return                     # told what it was given, and what one customer said must not reach another
        e = self.engine
        ok = result.passed
        person = str(ctx.harness.get("_person") or "")  # whose words the case and the episode hold
        e.cases.add(ctx.run_id, task, result.task_type, summary=summarize(outcome),
                    outcome="ok" if ok else "failed", score=result.score, person=person)
        # a must nobody could decide is no evidence either way: the skill and the harness arm are not credited
        # (a person's later verdict counts afresh)
        undecided = bool(result.checklist and result.checklist.get("status") == "blocked")
        if undecided:
            ctx.emit("checklist.undecided", unknown=result.checklist.get("unknown"))
            chosen_counted = None
        else:
            chosen_counted = chosen
        if chosen_counted is not None:
            change = e.skills.record(chosen.name, chosen.version, ok=ok, score=result.score, model=e.model_name(),
                                     task=None if person else task)  # a skill's examples are shown to everybody
            if change:
                ctx.emit(f"skill.{change}", skill=chosen.name)
        run = e.runs.get(ctx.run_id) or {}
        reward = None
        if run.get("arm") and not undecided and (result.score is not None or not result.ok):
            reward = result.score if result.score is not None else 0.0
            e.harness.reward(run["arm"], reward, run_id=ctx.run_id, tokens=int(run.get("tokens") or 0))
        # what this run added to the statistics: a person's later verdict replaces it instead of adding to it
        ctx.emit("counted", by="agent", ok=ok, score=result.score,
                 skill=chosen_counted.name if chosen_counted else None,
                 version=chosen_counted.version if chosen_counted else None,
                 arm=run.get("arm") if reward is not None else None,
                 reward=reward, playbook=None)
        learn = e.workspace.config["learn"]
        teaches = ctx.harness.get("_learns", True)  # False: whoever asked may not teach an employee for everybody
        if (chosen is None and ok and learn.get("auto_skills", True) and teaches and result.score is not None
                and result.score >= float(learn.get("crystallize_min_score", 0.7))):
            result.created_skill = self.crystallize(task, ctx, result, outcome, replaces=replaced)
        if ctx.depth == 0 and e.workspace.config.get("memory", {}).get("episodes", True):
            e.remember_episode(task, result, person)

    def crystallize(self, task: str, ctx: "Ctx", result: Result, outcome: Outcome, *,
                    replaces: str | None = None) -> str | None:
        """A verified new graph becomes a provisional skill (promoted after it succeeds again).

        When the graph solved a task that the skill ``replaces`` had just failed, it becomes that skill's next
        version instead of a second skill: the method evolves under its name, and the old version stays one
        rollback away. A graph for a task an existing skill already covers (relevance ≥ 0.8) adds nothing."""
        e = self.engine
        if result.mode == "direct":  # one call with the task as its prompt: no method to keep
            return None
        template = _template(outcome, lambda op: self.does(op, ctx)) if result.mode == "plan" else _loop_template(outcome)
        if template is None:
            return None
        old = e.skills.get(replaces) if replaces else None
        if old is not None and old.status != "retired":
            examples = [t for t in old.stats.get("examples") or [] if t != task][-9:] + [clip(task, 300)]
            doc = (f"Refined after version {old.version} failed on: {clip(task, 200)}\n\n"  # not the failed method's doc
                   f"```\n{template.summary()}\n```")
            new = e.skills.add(old.name, template, description=old.description, doc=doc, status="provisional",
                               source=ctx.run_id, refines=True,
                               meta={"model": e.model_name(), "task_type": result.task_type, "examples": examples})
            ctx.emit("skill.refined", skill=old.name, version=new.version, ops=len(template.ops))
            return old.name
        near = [s for s, _, relevance in e.skills.match(task, k=3) if relevance >= 0.8]
        if near:
            ctx.emit("skill.exists", skill=near[0].name)
            return None
        info: dict[str, Any] = {}
        if not ctx.offline("distill"):
            try:
                info = ctx.ask_json("distill", *prompts.distill(task, template.summary(), clip(result.text(), 3000)))
            except ValueError:
                info = {}
            except BudgetExceeded:
                if ctx.budget.cancelled:
                    raise
                ctx.emit("learn.skipped", reason="the budget is spent")  # a checked answer is not lost over a skill
                return None
        name = e.skills.unique_name(str(info.get("name") or task))
        description = str(info.get("description") or clip(task, 200))
        doc = str(info.get("doc") or f"Learned from run {ctx.run_id}.\n\n```\n{template.summary()}\n```")
        e.skills.add(name, template, description=description, doc=doc, status="provisional", source=ctx.run_id,
                     derived_from=None, meta={"model": e.model_name(), "task_type": result.task_type,
                                              "examples": [clip(task, 300)]})
        ctx.emit("skill.created", skill=name, ops=len(template.ops))
        return name


# what a task needs a tool for: a link, a path, a file name (the responder cannot open them)
WORLD = re.compile(
    r"https?://|\bwww\.\w"
    r"|(?<![\w/])(?:~|\.{1,2})?/[\w.-]+/[\w./-]*"
    r"|\b[\w-]+\.(?:py|ipynb|js|ts|tsx|md|txt|csv|tsv|json|jsonl|ya?ml|toml|html?|xml|pdf|docx?|xlsx?|pptx?|sql"
    r"|log|ini|cfg|sh|png|jpe?g)\b", re.I)


# a responder's answer that it cannot look something up, in English or Russian: the planner can, with its tools
NO_ACCESS = re.compile(
    r"\b(?:do not|don't|cannot|can't|unable to)\s+(?:have\s+)?(?:access|browse|look up|check)"
    r"|\breal[- ]time (?:data|information|access)|\bup-to-date information|\bas of my (?:knowledge|training)"
    r"|\bknowledge cut-?off"
    r"|нет\s+(?:прямого\s+)?доступа|не\s+имею\s+(?:прямого\s+)?доступа|не\s+могу\s+(?:получить\s+доступ|"
    r"просматривать|проверить|посмотреть|искать)|в\s+реальном\s+времени|актуальн\w*\s+(?:информаци|данн)",
    re.I)


# a task that asks to find something out, or to search the web: a lookup, which the responder cannot do
LOOKUP = re.compile(
    r"\b(?:find|search\w*|look\s+(?:up|for|into)|google)\b|\b(?:on\s+the\s+)?(?:internet|web)\b"
    r"|\b(?:найд\w*|найти|поищ\w*|поиск\w*|погугл\w*|загугл\w*|разузна\w*|выясн\w*)"
    r"|\bв\s+(?:интернете|инете|сети)\b", re.I)

# the tools that reach the web: a plan that used none of them has not searched it
WEB_TOOLS = frozenset({"web_search", "http_get"})
URL = re.compile(r"https?://[^\s<>()\[\]\"'«»`]+")


def _page(url: str) -> str:
    """An address as pages are compared: no trailing punctuation or slash, no fragment."""
    return url.split("#")[0].rstrip(".,;:!?/").lower()


def links_facts(text: str) -> bool:
    """Whether an answer links its facts: a link on at least three of its lines of text, or on half of them when
    there are fewer than six (a line of text: four words or more)."""
    lines = [line for line in text.splitlines() if len(line.split()) >= 4 or URL.search(line)]
    linked = sum(1 for line in lines if URL.search(line))
    return linked >= min(3, max(1, (len(lines) + 1) // 2))

# an answer that there is nothing on the matter (memory's own "no answer was found" too), or that the person should
# look it up elsewhere
NO_INFO = re.compile(
    r"\bno answer (?:to this question )?was found|\bno (?:information|data|details) (?:about|on|regarding)|\b(?:could not|couldn't|cannot|can't) find"
    r"|\b(?:do not|don't) have (?:any )?(?:information|data|details)|\bnot (?:found|mentioned) in the"
    r"|\b(?:I )?(?:recommend|suggest) (?:searching|checking|looking)"
    r"|(?:отсутству\w*|нет|не\s+найден\w*)\s+(?:\w+\s+){0,2}(?:информаци|данны|сведени)"
    r"|не\s+найден\w*\s+(?:\w+\s+){0,2}ответ|не\s+(?:располагаю|нашёл|нашел|удалось\s+найти)|рекоменду\w*\s+(?:\w+\s+){0,2}(?:поиск|найти|поискать|проверить)",
    re.I)


def escalates(text: str) -> bool:
    """Whether the responder handed the task on: its reply starts with NEEDS_PLAN, or says it and gives no
    answer after an ``ANSWER:`` line."""
    head = (text or "").strip().lstrip("*`#> ").upper()
    if head.startswith(prompts.NEEDS_PLAN):
        return True
    return prompts.NEEDS_PLAN in (text or "").upper() and not re.search(r"ANSWER\s*:", text or "", re.I)


# what a check of an answer reads of what the answer rests on, in characters: the context given with the task, the
# run's steps with their results (the most recent kept), and one step's result
# the least a step's result and the most a step's arguments get in the evidence of a check, in characters
EVIDENCE_STEP, EVIDENCE_ARGS = 1500, 2000
UNSEEN = {"mcp", "api", "desktop", "agent"}  # tools of other programs: what they read is known only when a call names it

# private settings a sub-run keeps: a gate's trial covers the whole tree, and so does a caller's grant of tools, a
# shadow run's promise not to act (Regression: a shadow run's sub-agent wrote a file), and what a try does differently
# from the runs it is to do better than (``learn/ways.py``)
# (``_exact``: a step of a process laid out by hand, told what it was given and shown nothing the engine remembers;
# ``_person``: whose run it is, NG-1307; how they like answers is for the answer, so it stays with the top run;
# ``_unseen``: the task of an evaluation's case, whose own past answers no part of the run is shown;
# ``_process``, ``_inside``, ``_beside``: whose memory from run to run it is, NG-1703)
INHERITED = ("_artifacts", "_tools", "_tools_off", "_skills_off", "_sites", "_within", "_model", "_instructions",
             "_person", "_learns", "_unseen", "_shadow", "_way", "_again", "_process", "_inside", "_beside", "_exact")


def step_line(op: Op) -> str:
    """A step as a check of the answer reads it: what ran, and its arguments when they hold no template (a
    template is not what the step was given, and the step's result follows anyway)."""
    what = {"tool": op.tool, "skill": f"skill {op.skill}", "code": f"code {op.code}", "agent": "sub-agent"}.get(
        op.kind) or op.kind
    named = f" ({op.name})" if op.name and op.name != op.tool else ""
    args = op.args if op.kind in ("tool", "code") else op.inputs if op.kind == "skill" else None
    shown = canonical_json(args) if args else ""
    return f"{op.id} {what}{named}" + (f" {clip(shown, EVIDENCE_ARGS)}" if shown and not REF.search(shown) else "")


def inherited(harness: dict[str, Any]) -> dict[str, Any]:
    """The settings a child run inherits: the public knobs, and the private ones in ``INHERITED``."""
    return {k: v for k, v in harness.items() if not k.startswith("_") or k in INHERITED}


def inner(ctx: "Ctx") -> dict[str, Any]:
    """The settings of the steps inside a step (a group, a skill): the inherited ones, and where in the process they stand:
    what a process remembers is kept by that (``skills/remembered.py``)."""
    return {**inherited(ctx.harness), "_inside": f"{ctx.harness.get('_inside') or ''}{place(ctx)}/"}


def doubts(graph: SkillGraph, attempt: int, given: Iterable[str] = ()) -> list[str]:
    """What in a plan does not add up, though it may run: the planner is asked about it once, and a plan that says it
    again is taken as it is. Beside what reading the plan found (``SkillGraph.doubts``): a result that no step makes
    and the run was not given (``{{s5_result}}``), which a step would read as those very words."""
    if attempt:
        return []
    unmade = [r for r in graph.free_refs() if r not in set(given)]
    return graph.doubts + [f"{{{{{r}}}}} is read, but no step makes it: a step's result is read as {{{{id}}}}, by the "
                           "step's own id" for r in unmade]


def next_step(graph: SkillGraph) -> int:
    """The number the next part of a plan starts its ids from: one past the highest ``sN`` so far."""
    nums = [int(m.group(1)) for m in (re.search(r"s(\d+)$", i) for i in graph.ids()) if m]
    return max(nums, default=0) + 1


def restates(sub: str, task: str) -> bool:
    """Whether a sub-task merely restates its parent's task: the same words in the same order, at most about
    one word in ten changed. Overlap of stemmed word sets is too coarse for this: "the founding year of X" is a
    narrower task than "the founder and the founding year of X", yet every stem of each is in the other."""
    a, b = re.findall(r"\w+", sub.lower()), re.findall(r"\w+", task.lower())
    return bool(a and b) and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.9


def _verdict(v: Any) -> tuple[bool, float, list[str]]:
    if not isinstance(v, dict):
        return False, 0.0, []
    passed = bool(v.get("pass"))
    try:
        score = float(v.get("score", 1.0 if passed else 0.0))
    except (TypeError, ValueError):
        score = 1.0 if passed else 0.0
    score = max(0.0, min(1.0, score / 10 if score > 1 else score))
    issues = [str(i) for i in (v.get("issues") or []) if str(i).strip()][:8]
    return passed, round(score, 3), issues


def summarize(outcome: Outcome) -> str:
    steps = []
    for op in outcome.graph.ops:
        st = outcome.states.get(op.id)
        if st and st.status in ("done", "failed"):
            what = op.tool or op.code or op.skill or op.name or op.kind
            steps.append(f"{op.kind}:{what}{'' if st.status == 'done' else ' ✗'}")
    head = " → ".join(steps[:12]) or "(no steps)"
    return f"{head} | result: {clip(as_text(outcome.output), 300)}"


def _template(outcome: Outcome, does: "Callable[[Op], bool] | None" = None) -> SkillGraph | None:
    """The part of a realized plan that did the task: the output, the steps that changed something (``does``: a file
    written, a message sent), and what they were made from.
    Regression: only what the answer reads was kept, so a skill made from "count them and save the count to a file"
    counted and answered, and never wrote the file."""
    g, states = outcome.graph, outcome.states
    keep: set[str] = set()
    acting: dict[Any, str] = {}  # a file written again (the work of a plan whose check sent it back): the last time
    for op in g.ops:
        if does is not None and states[op.id].status == "done" and does(op):
            acting[(op.tool, str(op.args["path"])) if op.kind == "tool" and op.args.get("path") else op.id] = op.id
    stack = [g.output, *acting.values()]
    while stack:
        node = stack.pop()
        if node in keep or node not in states or states[node].status != "done":
            continue
        keep.add(node)
        stack.extend(g.preds(node))
    if not keep or (len(keep) == 1 and not _one_step_method(g.op(g.output))):  # type: ignore[arg-type]
        return None
    order = [i for i in g.topo() if i in keep]
    ops = [dataclasses.replace(g.op(i)) for i in order]  # type: ignore[arg-type]
    edges = [dataclasses.replace(ed) for ed in g.edges if ed.src in keep and ed.dst in keep and ed.kind in WAITS]
    template = SkillGraph(ops, edges, g.output).normalize()
    return template if reads_input(template) else None


def _one_step_method(op: Op) -> bool:
    """A single model call is a method worth keeping when its instruction says more than the task does
    ("Summarize these notes in one line that starts with 'Summary:': {{task}}"), not when it is the task
    itself ("{{task}}", "Answer: {{task}}")."""
    return op.kind == "llm" and len(tokenize(REF.sub(" ", op.prompt or ""))) >= 3


def reads_input(graph: SkillGraph) -> bool:
    """Whether a graph reads its input: ``{{task}}``, ``{{inputs}}`` or an input by name. A plan that wrote this
    task's particulars into its steps ("Who founded Acme Corp?") would answer the same thing for every task,
    so it must not become a skill."""
    ids = {o.id for o in graph.ops}
    names: set[str] = set()
    for op in graph.ops:
        names |= refs(dataclasses.asdict(op))
    return any(n not in ids and n not in ("nodes", "error", "item", "index") for n in names)


def _loop_template(outcome: Outcome) -> SkillGraph | None:
    tool_steps = [o for o in outcome.graph.ops if o.kind in ("tool", "skill", "agent")
                  and outcome.states.get(o.id, OpState()).status == "done"]
    if len(tool_steps) < 2:
        return None
    return SkillGraph([Op("s1", "agent", name="procedure", task="{{task}}", meta={"mode": "loop"})], [], "s1")


def _checklist(data: Any, names: list[str]) -> dict[str, Any] | None:
    """A rules checklist as the check reads it, {"general": [...], "tools": {name: [...]}}, from a reader's answer
    or a kept file: items as one-line strings, only the tools asked about; None when nothing is in it."""
    if not isinstance(data, dict):
        return None

    def items(value: Any) -> list[str]:
        out: list[str] = []
        for item in value if isinstance(value, list) else []:
            text = " ".join(str(item.get("condition") if isinstance(item, dict) else item).split())
            if text and text not in out:
                out.append(text)
        return out[:40]
    tools = data.get("tools") if isinstance(data.get("tools"), dict) else {}
    made = {"general": items(data.get("general")),
            "tools": {n: items(tools.get(n)) for n in names if items(tools.get(n))}}
    return made if _count(made) else None


def _tests(data: Any, conditions: list[str]) -> list[dict[str, Any]] | None:
    """A coder's tests as the check reads them: one ``{"condition", "test"}`` for each condition asked about, in
    order, matched by position when the answer lists them all and by their text otherwise; a test this engine
    refuses (``rulecode.check``) is kept as ``None`` with why. None when the answer has no list."""
    if not isinstance(data, list):
        return None
    items = [d for d in data if isinstance(d, dict)]
    by_text = {" ".join(str(d.get("condition") or "").split()): d for d in items}
    out: list[dict[str, Any]] = []
    for i, condition in enumerate(conditions):
        d = items[i] if len(items) == len(conditions) else by_text.get(condition, {})
        test = d.get("test")
        test = " ".join(test.split()) if isinstance(test, str) and test.strip().lower() not in ("", "null", "none") \
            else None
        refused = rulecode.check(test) if test else ""
        out.append({"condition": condition, "test": None if refused else test,
                    **({"refused": clip(f"{test}: {refused}", 200)} if refused else {})})
    return out


def _decided(tests: list[dict[str, Any]]) -> int:
    return sum(1 for t in tests if t.get("test"))


def _count(made: dict[str, Any]) -> int:
    return len(made["general"]) + sum(len(v) for v in made["tools"].values())
