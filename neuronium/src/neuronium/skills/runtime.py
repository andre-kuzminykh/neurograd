"""Executes a skill graph: waves of ready operations run in parallel, with conditions, routes, loops, maps,
retries, fallbacks, error branches, live repair and plans made in parts.

Semantics, in order of precedence when an operation fails: its ``fallback`` op stands in for it; else its
``error`` handlers run (its normal dependents are skipped); else the repairer (the agent) may retry it,
replace it, or re-plan the remaining work — within the edit and re-plan budgets; else it fails and what
depends on it is skipped. An operation runs when every data/cond predecessor has finished, none failed, and
at least one of them completed (a join after an if/else runs on the branch that was taken).

A plan made in parts (``graph.more``) grows while it runs: once nothing is left to run and its last part reached
its output, the extender (the agent's planner) plans the next part from what the earlier ones produced, and the
next part's steps may read any earlier step. A run that stops while its plan is still open has failed, and says
what was left — a long task is never reported done after its first part. A plan that reached its output may be
reviewed (``review``): what the check of its answer finds missing is planned as more steps, and the plan goes on.

Every change of the graph is told with its whole new shape (``SkillGraph.shape``), every operation that did not run
with why (``op.skip``), and every item of a map as it ends (``op.item``): the picture of the run (``opgraph``) is
drawn from the trace alone.

A run that keeps a record of its steps (``Ctx.oplog``, ``oplog.py``, NG-1501) writes each result as it comes, the graph
whenever it changes, and the start of every act, so a run whose process died goes on from there (``saved``): what is
done is not done again, what was on its way starts again, and of an act that nobody saw the end of a person is asked.

The runtime only schedules. What an operation *does* is the executor's business (the agent supplies it), so
the same runtime runs plans, skills, sub-skills and replays.
"""
from __future__ import annotations

import ast
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..events import BudgetExceeded, OutcomeUnknown
from ..util import as_text, clip, extract_json, kept, key_of
from .expr import ExprError, render, route, truthy
from .ir import Op, SkillGraph

if TYPE_CHECKING:  # pragma: no cover
    from ..oplog import Saved
    from ..runctx import Ctx

FINISHED = ("done", "failed", "skipped")


class OpError(RuntimeError):
    """An operation failed; the message is what the repairer and the trace see."""


@dataclass
class OpState:
    status: str = "pending"  # pending | dormant | running | fallback | done | failed | skipped
    output: Any = None
    error: str = ""
    attempts: int = 0
    seconds: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "output": clip(as_text(self.output), 4000), "error": self.error,
                "attempts": self.attempts, "seconds": round(self.seconds, 3), "note": self.note}


@dataclass
class Outcome:
    status: str
    output: Any
    graph: SkillGraph
    states: dict[str, OpState]
    error: str = ""
    edits: list[dict[str, Any]] = field(default_factory=list)

    def realized(self, hide: Callable[[str | None], bool] | None = None) -> dict[str, Any]:
        """The realized graph: the template as it ran (after repairs), with every op's state. ``hide`` names the
        tools whose output is not kept (``ToolRegistry.sensitive``: what a screen shows): their steps keep the
        status line the tool wrote (``util.kept``)."""
        hidden = {op.id for op in self.graph.ops if hide is not None and op.kind == "tool" and hide(op.tool)}
        states = {k: v.to_dict() for k, v in self.states.items()}
        for k in hidden & set(states):
            states[k]["output"], states[k]["error"] = kept(states[k]["output"]), kept(states[k]["error"])
        output = clip(as_text(self.output), 4000)
        return {"graph": self.graph.to_dict(), "states": states, "edits": self.edits, "status": self.status,
                "error": self.error, "output": kept(output) if self.graph.output in hidden else output}


Executor = Callable[[Op, dict[str, Any], "Ctx"], Any]
Repairer = Callable[[SkillGraph, Op, str, dict[str, OpState], "Ctx", int, int], "dict[str, Any] | None"]
# (graph so far, states, ctx, number of the part to plan) -> the next part, or None when none could be planned
Extender = Callable[[SkillGraph, dict[str, OpState], "Ctx", int], "SkillGraph | None"]
# (graph of the steps done, states, ctx, what the person added, number of the revision) -> the rest, or None
Reviser = Callable[[SkillGraph, dict[str, OpState], "Ctx", list[str], int], "SkillGraph | None"]
# (graph that reached its output, states, ctx, number of the review) -> the steps still needed, or None when it is done
Reviewer = Callable[[SkillGraph, dict[str, OpState], "Ctx", int], "SkillGraph | None"]
# (the step, its item or -1, what it was given, ctx) -> whether an act nobody saw the end of was done; None: no one says
Unsure = Callable[[Op, int, str, "Ctx"], "bool | None"]
UNSTARTED = ("pending", "dormant", "fallback")
SUPERSEDED = "superseded by a re-plan"
SAID_DONE = "(this step was done before the run stopped, as a person confirmed; what it returned is not known)"


class Runtime:
    def __init__(self, execute: Executor, repair: Repairer | None = None, extend: Extender | None = None,
                 revise: Reviser | None = None, unsure: Unsure | None = None) -> None:
        self.execute = execute
        self.repair = repair
        self.extend = extend
        self.revise = revise
        self.unsure = unsure

    def run(self, graph: SkillGraph, ctx: "Ctx", *, inputs: dict[str, Any] | None = None,
            parallel: int | None = None, review: Reviewer | None = None, saved: "Saved | None" = None) -> Outcome:
        """``saved``: the graph and the states of a run that stopped, to go on from (``graph`` is then not read)."""
        g = graph.copy().normalize() if saved is None else saved.graph
        inputs = dict(inputs or {})
        states = {op.id: OpState("dormant" if g.dormant(op.id) else "pending") for op in g.ops}
        base = {"task": inputs.get("task", ""), "inputs": inputs, **{k: v for k, v in inputs.items()
                                                                     if k not in ("task", "inputs")}}
        edits: list[dict[str, Any]] = []
        budget = {"edits": int(ctx.h("max_edits", 3)), "replans": int(ctx.h("max_replans", 1)), "n": 0}
        workers = max(1, int(parallel or ctx.h("parallel", 4)))
        parts, reviews = 1, 0
        told: set[str] = set()  # the operations whose end without a run was said
        # where the top plan reads on in what the person said while it ran (a plan made from the task as it stands
        # already has what was said before)
        heard, revisions = ctx.budget.planned if ctx.depth == 0 else 0, 0
        if saved is None:
            ctx.emit("graph.start", ops=len(g.ops), output=g.output, shape=g.shape(), **({"more": True} if g.more else {}))
        else:
            local = saved.local
            edits, parts, reviews = list(local.get("edits") or []), int(local.get("parts") or 1), int(local.get("reviews") or 0)
            budget.update({k: int(v) for k, v in (local.get("budget") or {}).items() if k in budget})
            told, revisions = set(local.get("told") or []), int(local.get("revisions") or 0)
            heard = len(ctx.budget.said) if ctx.depth == 0 else 0
            states = self._restored(g, saved, ctx)
            told &= {i for i, s in states.items() if s.status in FINISHED}
            ctx.emit("graph.resumed", ops=len(g.ops), output=g.output, shape=g.shape(),
                     done=[i for i, s in states.items() if s.status == "done"],
                     left=[i for i, s in states.items() if s.status in UNSTARTED], **({"more": True} if g.more else {}))

        log = getattr(ctx, "oplog", None)

        def keep() -> None:
            if log is not None:
                log.save(g, states, {"edits": edits, "budget": budget, "parts": parts, "reviews": reviews,
                                           "told": sorted(told), "revisions": revisions,
                                           **({"stream": ctx.budget.stream()} if ctx.depth == 0 else {})})
        keep()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                if ctx.depth == 0:  # between steps, never during one: a step running finishes first
                    news, heard = ctx.budget.news(heard)
                    if news:
                        revisions += 1
                        try:
                            self._revised(g, states, ctx, news, edits, revisions)
                        except BudgetExceeded as exc:
                            ctx.emit("graph.end", status="failed", error=str(exc))
                            raise
                        keep()
                ready = self._ready(g, states, base)
                self._unrun(g, states, ctx, told)
                if not ready:
                    try:
                        extended = self._extend(g, states, ctx, parts + 1)
                        if not extended and review is not None:
                            reviews += 1
                            extended = self._reviewed(g, states, ctx, parts + 1, review, reviews)
                    except BudgetExceeded as exc:
                        ctx.emit("graph.end", status="failed", error=str(exc))
                        raise
                    if not extended:
                        break
                    parts += 1
                    keep()
                    continue
                for op in ready:
                    states[op.id].status = "running"
                futures = {op.id: pool.submit(self._run_op, op, self._env(g, base, states, op),
                                              ctx.with_node(op.id, final=self._answers(g, op)), workers)
                           for op in ready}
                fatal: BaseException | None = None
                for op in ready:  # results are applied in graph order: the outcome is deterministic
                    output, error, attempts, secs, exc = futures[op.id].result()
                    st = states[op.id]
                    st.attempts += attempts
                    st.seconds += secs
                    if exc is not None:
                        fatal = fatal or exc
                    if error is None:
                        st.status, st.output, st.error = "done", output, ""
                        self._settled(g, states, op.id)
                    else:
                        st.error = error
                        if exc is None:
                            self._on_failure(g, states, op, error, ctx, budget, edits)
                        else:
                            st.status = "failed"
                if fatal is not None:
                    ctx.emit("graph.end", status="failed", error=str(fatal))
                    raise fatal
                keep()
        for op in g.ops:  # whatever never became runnable
            st = states[op.id]
            if st.status in ("pending", "dormant", "fallback"):
                st.status, st.note = "skipped", st.note or ("not needed" if st.status == "dormant" else "not reached")
        self._unrun(g, states, ctx, told)
        out_id = g.output
        out_state = states.get(out_id)
        no_branch = False
        if out_state and out_state.status == "skipped" and not out_state.note.startswith("upstream"):
            # The output's branch was not taken: the result of the branch that WAS taken stands in. What the
            # output depends on (the router, its inputs) never does — when no branch matched, that is a failure,
            # not an answer.
            upstream = g.ancestors(out_id)
            done = [i for i in g.topo() if states[i].status == "done" and i not in upstream]
            if done:
                out_id = done[-1]
                out_state = states[out_id]
            else:
                no_branch = True
        if out_state and out_state.status == "done":
            status, output, error = "ok", out_state.output, ""
        else:
            status, output = "failed", None
            failed = [f"{i}: {s.error}" for i, s in states.items() if s.status == "failed" and s.error]
            routers = sorted({e.src for e in g.edges if e.kind == "cond" and states[e.src].status == "done"})
            routed = ", ".join(f"{r} routed to {route(states[r].output)!r}" if route(states[r].output)
                               else f"{r} gave no route label" for r in routers)
            error = "; ".join(failed[:3]) or (f"no branch matched ({routed})" if no_branch and routed else
                                               f"the output operation {g.output!r} did not complete")
        if g.more:  # the plan stopped before its last part: whatever the last part produced is not the answer
            left = clip(g.remaining, 300)
            ctx.emit("plan.unfinished", parts=parts, remaining=left)
            if status == "ok":
                status, output = "failed", None
                error = f"the plan was not finished after {parts} part{'s' if parts != 1 else ''}" + (
                    f"; still to do: {left}" if left else "")
        ctx.emit("graph.end", status=status, error=error or None, edits=len(edits),
                 **({"parts": parts} if parts > 1 else {}))
        return Outcome(status, output, g, states, error, edits)

    # -- a run that goes on --------------------------------------------------------------------------------------
    def _restored(self, g: SkillGraph, saved: "Saved", ctx: "Ctx") -> dict[str, OpState]:
        """The states a run that stopped goes on from. What was on its way starts again (its sub-run, its items and its
        rounds go on where they were: ``oplog.Step``); an act nobody saw the end of is asked about first; what a
        sensitive tool returned was not kept, so a step that reads the screen reads it again while something is still
        to read its result. Where a person goes on with a run that failed (``Budget.reopen``), what failed is tried
        again with all that waited for it."""
        for row in saved.unsure:
            op = g.op(str(row["op"]))
            if op is not None:
                self._asked(op, row, ctx.with_node(op.id), saved)
        states: dict[str, OpState] = {}
        for op in g.ops:
            fresh = OpState("dormant" if g.dormant(op.id) else "pending")
            st = states[op.id] = saved.states.get(op.id) or fresh
            if st.status == "running":
                st.status, st.output = "pending", None
        if ctx.budget.reopen:
            failed = [i for i, s in states.items() if s.status == "failed" and not g.succs(i, ("error", "fallback"))
                      and s.note != SUPERSEDED]
            for i in failed:
                states[i] = OpState(attempts=states[i].attempts, seconds=states[i].seconds)
            for i, s in states.items() if failed else ():
                if s.status == "skipped" and s.note.startswith(("upstream", "not reached")):
                    states[i] = OpState("dormant" if g.dormant(i) else "pending")
        for i in reversed(g.topo()):
            reads = i in saved.hidden and states[i].status == "done" and (tool := ctx.tools.get(g.op(i).tool)) and \
                tool.risk == "read"
            if reads and (i == g.output or any(states[n].status not in FINISHED for n in g.succs(i, ("data", "cond")))):
                states[i] = OpState()
        for i, s in list(states.items()):
            if s.status in ("done", "failed"):  # what its end woke or dismissed, if the process died in between
                self._settled(g, states, i, failed=s.status == "failed")
        return states

    def _asked(self, op: Op, row: dict[str, Any], ctx: "Ctx", saved: "Saved") -> None:
        """An act that began before the run stopped, and nothing says how it ended: a person says whether it was done.
        With no answer the run stops, for it is never made again unasked, and asks again when it is continued."""
        item = int(row["item"])
        done = self.unsure(op, item, str(row.get("args") or ""), ctx) if self.unsure is not None else None
        ctx.emit("op.unsure", tool=op.tool, said={True: "done", False: "not done"}.get(done, ""),
                 **({"item": item} if item >= 0 else {}))
        if done is None:
            error = f"{op.id} ({op.tool}) had started when the run stopped, and nobody said whether it was done; continue " \
                    "the run when you know"
            ctx.with_node(None).emit("graph.end", status="failed", error=error)
            raise OutcomeUnknown(error)
        ctx.oplog.settled(row, op, SAID_DONE if done else None)
        if done and item < 0:
            saved.states[op.id] = OpState("done", SAID_DONE, attempts=1)

    # -- what the person added while the plan ran -----------------------------------------------------------------
    def _revised(self, g: SkillGraph, states: dict[str, OpState], ctx: "Ctx", news: list[tuple[int, dict[str, Any]]],
                 edits: list[dict[str, Any]], n: int) -> None:
        """What the person added while the top plan ran, at the boundary between its steps (docs/TELEGRAM-UX.md,
        section 6): the plan is repaired, not made again. The steps done keep their results; the steps not
        started are dropped and the rest is planned with the addition, reading what is done (plan repair over
        replanning; roll back to the earliest conflict, not the start). Nothing left to start: nothing to plan,
        the check reads the task with the addition. A planner that fails keeps the plan as it was. ``edits``
        records it all."""
        ctx.budget.hear(i for i, _ in news)
        said = [("(taken back) " if "takes" in e else "") + str(e.get("text") or "") for _, e in news]
        done = [i for i in g.topo() if states[i].status == "done"]
        unstarted = [o.id for o in g.ops if states[o.id].status in UNSTARTED]
        edit: dict[str, Any] = {"kind": "person", "said": said, "after": done, "dropped": [], "added": []}
        ctx.emit("person.heard", n=[i for i, _ in news], text=clip(" / ".join(said), 300), depth=0,
                 plan=bool(unstarted))
        window = None
        if unstarted and self.revise is not None:
            kept = g.copy()
            drop_ops(kept, set(unstarted))
            kept_states = {i: st for i, st in states.items() if i in set(kept.ids())}
            try:
                window = self.revise(kept, kept_states, ctx, said, n)
            except BudgetExceeded:
                raise
            except Exception as exc:  # a planner that fails keeps the plan: the check still reads the addition
                ctx.emit("plan.revise_failed", error=clip(str(exc), 300))
            if window is not None and window.ops:
                names = {o.id: o.name or o.id for o in g.ops}
                added = join_part(g, window, states, prefix=f"r{n}_")  # an id of a dropped step is not reused
                drop_ops(g, set(unstarted))
                for i in unstarted:
                    states.pop(i, None)
                edit.update(dropped=unstarted, added=added)
                named = {o.id: o.name for o in g.ops}
                ctx.emit("plan.revised", dropped=[{"id": i, "name": names[i]} for i in unstarted], ops=added,
                         steps=[{"id": i, "name": named.get(i) or i} for i in added], output=g.output, shape=g.shape(),
                         **({"more": True} if g.more else {}))
            elif window is not None or self.revise is None:
                ctx.emit("plan.revise_failed", error="no new steps were planned: the plan goes on as it was")
        edits.append(edit)

    # -- plans made in parts --------------------------------------------------------------------------------
    def _extend(self, g: SkillGraph, states: dict[str, OpState], ctx: "Ctx", part: int) -> bool:
        """Nothing is left to run and the plan is open: plan its next part and join it to the graph.

        Only a part that reached its output goes on (one that failed ends the run, which then says what was
        left). The number of parts is capped by ``max_windows``; the shared budget caps the work as always."""
        if not g.more or self.extend is None:
            return False
        last = states.get(g.output)
        if last is None or last.status != "done":
            return False
        cap = int(ctx.h("max_windows", 10))
        if part > cap:
            ctx.emit("plan.extend_failed", part=part, error=f"the plan reached its limit of {cap} parts")
            return False
        try:
            window = self.extend(g, states, ctx, part)
        except BudgetExceeded:
            raise
        except Exception as exc:  # a planner that fails leaves the plan open: the run fails and says so
            ctx.emit("plan.extend_failed", part=part, error=clip(str(exc), 300))
            return False
        if window is None:
            ctx.emit("plan.extend_failed", part=part, error="no next part was planned")
            return False
        if not window.ops:
            if window.more:
                ctx.emit("plan.extend_failed", part=part, error="the next part had no steps but more was left")
                return False
            g.more, g.remaining = False, ""
            ctx.emit("plan.extended", part=part, ops=[], more=False, output=g.output, shape=g.shape())
            answer = g.op(g.output)
            if ctx.wishes and answer is not None and answer.kind == "llm":
                last.status = "pending"  # written as a step on the way, it is the answer: once more, for its reader
                return True
            return False
        self._joined(g, window, states, ctx, part, f"w{part}_")
        return True

    @staticmethod
    def _joined(g: SkillGraph, window: SkillGraph, states: dict[str, OpState], ctx: "Ctx", part: int, prefix: str,
                **why: Any) -> None:
        """Join a part to the plan and say so."""
        added = join_part(g, window, states, prefix=prefix)
        named = {o.id: o.name for o in g.ops}
        ctx.emit("plan.extended", part=part, ops=added, more=g.more, output=g.output,
                 steps=[{"id": i, "name": named.get(i) or i} for i in added], shape=g.shape(),
                 **({"remaining": clip(g.remaining, 300)} if g.more else {}), **why)

    def _reviewed(self, g: SkillGraph, states: dict[str, OpState], ctx: "Ctx", part: int, review: Reviewer,
                  n: int) -> bool:
        """The plan has run to its end and reached its output: the reviewer (the agent's check of the answer) says
        what is still needed, and those steps join the plan as one more part, which may read every step before it.
        A review that fails leaves the plan as it ended."""
        last = states.get(g.output)
        if g.more or last is None or last.status != "done":
            return False
        try:
            window = review(g, states, ctx, n)
        except BudgetExceeded:
            raise
        except Exception as exc:  # the answer stands, and the run's own check still judges it
            ctx.emit("plan.extend_failed", part=part, why="check", error=clip(str(exc), 300))
            return False
        if window is None or not window.ops:
            return False
        self._joined(g, window, states, ctx, part, f"c{n}_", why="check")
        return True

    # -- scheduling ---------------------------------------------------------------------------------------
    def _ready(self, g: SkillGraph, states: dict[str, OpState], base: dict[str, Any]) -> list[Op]:
        ready: list[Op] = []
        for op_id in g.topo():
            op = g.op(op_id)
            st = states[op_id]
            if op is None or st.status != "pending":
                continue
            preds = g.in_edges(op_id, ("data", "cond"))
            if any(states[e.src].status not in FINISHED for e in preds):
                continue
            if any(states[e.src].status == "failed" for e in preds):
                self._skip(g, states, op_id, "upstream failed")
                continue
            if preds and all(states[e.src].status == "skipped" for e in preds):
                self._skip(g, states, op_id, "upstream skipped")
                continue
            blocked = next((e for e in preds if e.kind == "cond" and (
                states[e.src].status != "done" or route(states[e.src].output) != e.label.lower())), None)
            if blocked is not None:
                self._skip(g, states, op_id, f"route of {blocked.src} is not {blocked.label!r}")
                continue
            if op.when:
                try:
                    if not truthy(op.when, self._env(g, base, states, op)):
                        self._skip(g, states, op_id, f"condition false: {op.when}")
                        continue
                except (ExprError, TypeError, ValueError) as exc:
                    st.status, st.error = "failed", f"condition {op.when!r}: {exc}"
                    self._settled(g, states, op_id, failed=True)
                    continue
            ready.append(op)
        return ready

    @staticmethod
    def _unrun(g: SkillGraph, states: dict[str, OpState], ctx: "Ctx", told: set[str]) -> None:
        """Say of every operation that ended without running why it did: skipped (a branch not taken, a condition
        that is false, a source that failed, a fallback nobody needed), or failed on its own condition."""
        for op in g.ops:
            st = states[op.id]
            if op.id in told or st.attempts or st.status not in ("skipped", "failed"):
                continue
            told.add(op.id)
            if st.status == "skipped":
                ctx.with_node(op.id).emit("op.skip", kind=op.kind, note=st.note)
            else:
                ctx.with_node(op.id).emit("op.end", kind=op.kind, status="failed", error=clip(st.error, 400), seconds=0)

    def _skip(self, g: SkillGraph, states: dict[str, OpState], op_id: str, note: str) -> None:
        states[op_id].status, states[op_id].note = "skipped", note
        self._settled(g, states, op_id)

    def _settled(self, g: SkillGraph, states: dict[str, OpState], op_id: str, *, failed: bool = False) -> None:
        """An op finished: wake or dismiss its handlers; complete a source waiting on this fallback."""
        for e in g.edges:
            if e.src == op_id and e.kind in ("error", "fallback") and states[e.dst].status == "dormant":
                if failed:
                    states[e.dst].status = "pending"
                elif all(states[x.src].status in FINISHED and states[x.src].status != "failed"
                         for x in g.in_edges(e.dst, ("error", "fallback"))):
                    states[e.dst].status, states[e.dst].note = "skipped", "not needed"
            if e.dst == op_id and e.kind == "fallback" and states[e.src].status == "fallback":
                src = states[e.src]
                if states[op_id].status == "done":
                    src.status, src.output, src.note = "done", states[op_id].output, f"via fallback {op_id}"
                    self._settled(g, states, e.src)
                elif states[op_id].status in ("failed", "skipped"):
                    src.status = "failed"
                    self._settled(g, states, e.src, failed=True)

    def _on_failure(self, g: SkillGraph, states: dict[str, OpState], op: Op, error: str, ctx: "Ctx",
                    budget: dict[str, int], edits: list[dict[str, Any]]) -> None:
        st = states[op.id]
        if g.succs(op.id, ("fallback",)):
            st.status = "fallback"
            for dst in g.succs(op.id, ("fallback",)):
                if states[dst].status == "dormant":
                    states[dst].status = "pending"
            ctx.with_node(op.id).emit("op.fallback", to=g.succs(op.id, ("fallback",)), error=clip(error, 300))
            return
        if g.succs(op.id, ("error",)):
            st.status = "failed"
            self._settled(g, states, op.id, failed=True)
            return
        if self.repair is not None and budget["edits"] > 0:
            try:
                patch = self.repair(g, op, error, states, ctx.with_node(op.id), budget["edits"], budget["replans"])
            except BudgetExceeded:
                raise
            except Exception as exc:  # a failed repair is reported, the op stays failed
                ctx.with_node(op.id).emit("repair.failed", error=clip(str(exc), 300))
                patch = None
            if patch and self._apply(g, states, op, patch, ctx, budget, edits):
                return
        st.status = "failed"
        self._settled(g, states, op.id, failed=True)

    def _apply(self, g: SkillGraph, states: dict[str, OpState], op: Op, patch: dict[str, Any], ctx: "Ctx",
               budget: dict[str, int], edits: list[dict[str, Any]]) -> bool:
        action = patch.get("action")
        why = str(patch.get("why") or "")
        if action == "retry":
            budget["edits"] -= 1
            states[op.id].status = "pending"
        elif action == "replace" and isinstance(patch.get("op"), Op):
            new = patch["op"]
            new.id = op.id
            trial = g.copy()
            trial.ops = [new if o.id == op.id else o for o in trial.ops]
            trial.normalize()
            if trial.validate(can_delegate=True) or len(trial.topo()) != len(trial.ops):
                return False
            budget["edits"] -= 1
            g.ops, g.edges = trial.ops, trial.edges
            states[op.id].status = "pending"
        elif action == "replan" and isinstance(patch.get("graph"), SkillGraph) and budget["replans"] > 0:
            sub: SkillGraph = patch["graph"]
            budget["replans"] -= 1
            budget["edits"] -= 1
            budget["n"] += 1
            prefix = f"r{budget['n']}_"
            done = {i for i, s in states.items() if s.status == "done"}
            rename = {o.id: prefix + o.id for o in sub.ops}
            rename_ops(sub, rename)
            states[op.id].status, states[op.id].note = "failed", SUPERSEDED
            for oid, s in states.items():  # the old remaining work is superseded
                if s.status in ("pending", "dormant") and oid not in done:
                    s.status, s.note = "skipped", SUPERSEDED
            g.ops.extend(sub.ops)
            g.edges.extend(e for e in sub.edges if e.src in rename.values() or e.src in done)
            for o in sub.ops:
                states[o.id] = OpState("dormant" if any(e.dst == o.id and e.kind in ("error", "fallback")
                                                        for e in sub.edges) else "pending")
            g.output = rename.get(sub.output, sub.output) if sub.output else sub.ops[-1].id
            g.more, g.remaining = sub.more, sub.remaining  # a re-plan may itself plan only the next part
            g.normalize()
        else:
            return False
        edit = {"action": action, "op": op.id, "why": clip(why, 300)}
        if action == "replace":
            edit["new"] = patch["op"].to_dict()
        if action == "replan":
            edit["ops"] = [o.id for o in patch["graph"].ops]
        edits.append(edit)
        ctx.with_node(op.id).emit("repair", **edit, shape=g.shape())
        return True

    # -- running one operation ---------------------------------------------------------------------------------
    @staticmethod
    def _answers(g: SkillGraph, op: Op) -> bool:
        """Whether what ``op`` makes is the graph's answer (its output, or the end of a branch, which stands in for
        it), as far as the plan is made."""
        return not g.more and (op.id == g.output or not any(e.src == op.id for e in g.edges))

    def _env(self, g: SkillGraph, base: dict[str, Any], states: dict[str, OpState], op: Op) -> dict[str, Any]:
        env = dict(base)
        nodes = {}
        for oid, s in states.items():
            if s.status == "done":
                env[oid] = s.output
            nodes[oid] = {"output": s.output, "status": s.status, "error": s.error}
        env["nodes"] = nodes
        errors = [states[e.src].error for e in g.in_edges(op.id, ("error", "fallback")) if states[e.src].error]
        if errors:
            env["error"] = "; ".join(errors)
        return env

    def _run_op(self, op: Op, env: dict[str, Any], octx: "Ctx", workers: int
                ) -> tuple[Any, str | None, int, float, BaseException | None]:
        """``octx``: the run's context at this step."""
        t0 = time.monotonic()
        octx.emit("op.start", kind=op.kind, name=op.label())
        attempts = 0
        log = getattr(octx, "oplog", None)
        step = log.step(op) if log is not None else None
        octx = octx.at_step(step) if log is not None else octx
        try:
            if op.foreach:
                items = _each(op.foreach, env)[: int(octx.h("max_foreach", 20))]
                outputs: list[Any] = [None] * len(items)
                errors: list[str] = []
                octx.emit("op.items", items=[clip(" ".join(as_text(it).split()), 80) for it in items])
                over = log.items(op, [key_of(it) for it in items]) if log is not None else {}
                for i, out in over.items():  # what was over before the run stopped
                    outputs[i] = out
                    octx.emit("op.item", index=i, ok=True, seconds=0, kept=True)
                if items:
                    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as pool:
                        futures = {i: pool.submit(self._item, op, {**env, "item": it, "index": i}, octx)
                                   for i, it in enumerate(items) if i not in over}
                        for i, f in futures.items():
                            try:
                                outputs[i], n = f.result()
                                attempts += n
                            except BudgetExceeded:
                                raise
                            except Exception as exc:
                                errors.append(f"item {i}: {exc}")
                                outputs[i] = f"ERROR: {exc}"
                if items and len(errors) == len(items):
                    raise OpError("every item failed: " + "; ".join(errors[:3]))
                output = outputs
            else:
                output, attempts = self._loop(op, env, octx)
            secs = time.monotonic() - t0
            if step is not None:  # on the disk before anything is told of it
                step.done(output, attempts, secs)
            octx.emit("op.end", kind=op.kind, status="done", seconds=round(secs, 3), attempts=attempts,
                      preview=clip(as_text(output), 240))
            return output, None, attempts, secs, None
        except BudgetExceeded as exc:
            secs = time.monotonic() - t0
            octx.emit("op.end", kind=op.kind, status="failed", error=str(exc), seconds=round(secs, 3))
            return None, str(exc), max(attempts, 1), secs, exc
        except Exception as exc:
            secs = time.monotonic() - t0
            msg = str(exc) if isinstance(exc, (OpError, ExprError)) else f"{type(exc).__name__}: {exc}"
            octx.emit("op.end", kind=op.kind, status="failed", error=clip(msg, 400), seconds=round(secs, 3))
            return None, msg, max(attempts, 1), secs, None

    def _item(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> tuple[Any, int]:
        """One item of a map, its end said when it ends (they run side by side)."""
        t0, ok = time.monotonic(), False
        log = getattr(ctx, "oplog", None)
        step = log.step(op, env["index"], key_of(env["item"])) if log is not None else None
        try:
            out = self._loop(op, env, ctx.at_step(step) if log is not None else ctx)
            if step is not None:
                step.done(out[0], out[1], time.monotonic() - t0)
            ok = True
            return out
        finally:
            ctx.emit("op.item", index=env["index"], ok=ok, seconds=round(time.monotonic() - t0, 3))

    def _loop(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> tuple[Any, int]:
        step = getattr(ctx, "step", None)
        prev: Any = step.prev if step is not None else None
        attempts = 0
        for it in range(step.rounds if step is not None else 0, max(1, op.max_iter)):
            e = {**env, "iter": it, "prev": prev}
            last: BaseException | None = None
            for a in range(op.retries + 1):
                attempts += 1
                try:
                    out = self.execute(op, e, ctx)
                    break
                except BudgetExceeded:
                    raise
                except Exception as exc:
                    last = exc
                    if a < op.retries:
                        ctx.emit("op.retry", attempt=a + 1, error=clip(str(exc), 200))
            else:
                raise last if last else OpError("failed")
            prev = out
            if op.until and truthy(op.until, {**e, "output": out, op.id: out}):
                break
            if op.until and it < op.max_iter - 1:
                ctx.emit("op.iterate", iter=it + 1)
            if step is not None and it < op.max_iter - 1:
                step.round(it + 1, out)
        return prev, attempts


def _each(foreach: str, env: dict[str, Any]) -> list[Any]:
    """What a step goes over: what a reference gives, or a list written out in the step, whose parts may be references."""
    written = _written_list(foreach)
    return _items(render(foreach, env)) if written is None else render(written, env)


def _written_list(text: str) -> list[Any] | None:
    """The list a text is, in JSON or in Python's quotes (small models write both)."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        for read in (json.loads, ast.literal_eval):
            try:
                value = read(text)
            except (ValueError, SyntaxError, RecursionError, MemoryError):
                continue
            if isinstance(value, list):
                return value
    return None


def _items(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    text = as_text(value).strip()
    if not text:
        return []
    try:
        parsed = extract_json(text)
        if isinstance(parsed, list):
            return parsed
    except ValueError:
        pass
    written = _written_list(text)
    if written is not None:
        return written
    return [line.strip("-• ").strip() for line in text.splitlines() if line.strip()]


def rename_ops(graph: SkillGraph, rename: dict[str, str]) -> None:
    """Rename ops of ``graph`` in place, with every reference to them (templates, conditions, args, edges)."""
    for o in graph.ops:
        o.id = rename.get(o.id, o.id)
        for attr in ("prompt", "task", "foreach"):
            setattr(o, attr, _rename_refs(getattr(o, attr), rename))
        for attr in ("when", "until"):
            setattr(o, attr, _rename_refs(getattr(o, attr), rename, expr=True))
        o.args = _rename_refs(o.args, rename)
        o.inputs = _rename_refs(o.inputs, rename)
    for e in graph.edges:
        e.src, e.dst = rename.get(e.src, e.src), rename.get(e.dst, e.dst)
    if graph.output:
        graph.output = rename.get(graph.output, graph.output)


def drop_ops(g: SkillGraph, ids: set[str]) -> None:
    """Take steps out of a graph, in place, with every edge that touches them."""
    g.ops = [o for o in g.ops if o.id not in ids]
    g.edges = [e for e in g.edges if e.src not in ids and e.dst not in ids]


def join_part(g: SkillGraph, part: SkillGraph, states: dict[str, OpState], *, prefix: str) -> list[str]:
    """Join the next part of a plan to the graph that ran the earlier parts, in place.

    The part's ops keep their ids unless one is taken (then it gets ``prefix``); its edges come from any earlier
    op or one of its own and never lead into an earlier op; references to earlier steps become data edges; the
    output, ``more`` and ``remaining`` become the part's. Returns the ids of the ops added."""
    taken = set(g.ids())
    rename = {o.id: prefix + o.id for o in part.ops if o.id in taken}
    if rename:
        rename_ops(part, rename)
    own = set(part.ids())
    g.ops.extend(part.ops)
    g.edges.extend(e for e in part.edges if e.dst in own and (e.src in own or e.src in taken))
    for o in part.ops:
        states[o.id] = OpState("dormant" if part.dormant(o.id) else "pending")
    g.output = part.output if part.output in own else part.ops[-1].id
    g.more, g.remaining = part.more, part.remaining
    g.normalize()
    return [o.id for o in part.ops]


def _rename_refs(value: Any, rename: dict[str, str], *, expr: bool = False) -> Any:
    """Point a re-plan's references (``{{s1}}`` in templates, ``s1`` in conditions) at its renamed ops."""
    import re

    if isinstance(value, str):
        out = value
        for old, new in rename.items():
            if expr:
                out = re.sub(r"(?<![\w.'\"])" + re.escape(old) + r"(?![\w'\"])", new, out)
            else:
                out = re.sub(r"\{\{\s*" + re.escape(old) + r"(?=[\s.}])", "{{" + new, out)
        return out
    if isinstance(value, dict):
        return {k: _rename_refs(v, rename, expr=expr) for k, v in value.items()}
    if isinstance(value, list):
        return [_rename_refs(v, rename, expr=expr) for v in value]
    return value
