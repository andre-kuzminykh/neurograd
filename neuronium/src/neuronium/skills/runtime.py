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

A run that stopped goes on from its graph as it was (``progress``, NG-1501): what is done stays done, what was under way
is run again from where it was (the item of its list, the time it was repeated), its sub-run goes on, and a call that
acts, made and never answered, is asked about (``unfinished``). A person who goes on with a run that failed has what
failed tried again.

Every change of the graph is told with its whole new shape (``SkillGraph.shape``), every operation that did not run
with why (``op.skip``), and every item of a map as it ends (``op.item``): the picture of the run (``opgraph``) is
drawn from the trace alone.

The runtime only schedules. What an operation *does* is the executor's business (the agent supplies it), so
the same runtime runs plans, skills, sub-skills and replays.
"""
from __future__ import annotations

import ast
import json
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Collection

from .. import script
from ..attached import open_card
from ..events import BudgetExceeded, Unsettled
from ..progress import ACTING, ERROR, Had, Progress
from ..script.world import unwrapped
from ..tools.base import ToolCtx
from ..util import as_text, clip, extract_json, kept
from .expr import ExprError, StepError, render, route, truthy
from .flow import (INPUT, RUN, START, Exits, Flow, Place, Rows, at_home, bare, knowing, part, reply_of, rows, some_failed,
                   with_error, zone_of)
from .ir import WAITS, Op, SkillGraph
from .rows import put

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

FINISHED = ("done", "failed", "skipped")
# why an operation did not run, or does not matter any more: the run never came to it; another plan took its place
NOT_REACHED, SUPERSEDED = "not reached", "superseded by a re-plan"


class OpError(RuntimeError):
    """An operation failed; the message is what the repairer and the trace see."""


class UnsureError(OpError):
    """A call that changes something was made, and nothing says whether it was done (``tools.base.Unsure``)."""


class DoneError(OpError):
    """A call that changes something was done, and what it gave cannot be used (``tools.base.Done``)."""


@dataclass
class OpState:
    status: str = "pending"  # pending | dormant | running | fallback | done | failed | skipped
    output: Any = None
    error: str = ""
    attempts: int = 0
    seconds: float = 0.0
    note: str = ""
    # what is known of the rows it gave, beside them (``flow.Rows``): ``origin``, what each was made of; ``failed``, the
    # ones it could not work on; ``answer``, what the process answers whoever began it
    about: dict[str, Any] = field(default_factory=dict)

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
    answer: dict[str, Any] | None = None  # what a step said to answer whoever began it (``rows.answer``)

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


class Base(dict):
    """The names every step of a run reads, with what its formulas count in, what they are told of it, and what opens the
    files that its rows carry (``Flow``)."""

    zone: str = ""
    about: dict[str, Any] = {}
    files: Callable[[dict[str, Any]], bytes] | None = None


@dataclass
class Made:
    """What came of one operation: what it made, or why it failed, and what is known of its rows."""

    output: Any = None
    error: str | None = None
    attempts: int = 1
    seconds: float = 0.0
    fatal: BudgetExceeded | None = None
    about: dict[str, Any] = field(default_factory=dict)
    note: str = ""


Executor = Callable[[Op, dict[str, Any], "Ctx"], Any]
Repairer = Callable[[SkillGraph, Op, str, dict[str, OpState], "Ctx", int, int], "dict[str, Any] | None"]
# (graph so far, states, ctx, number of the part to plan) -> the next part, or None when none could be planned
Extender = Callable[[SkillGraph, dict[str, OpState], "Ctx", int], "SkillGraph | None"]
# (graph of the steps done, states, ctx, what the person added, number of the revision) -> the rest, or None
Reviser = Callable[[SkillGraph, dict[str, OpState], "Ctx", list[str], int], "SkillGraph | None"]
# (graph that reached its output, states, ctx, number of the review) -> the steps still needed, or None when it is done
Reviewer = Callable[[SkillGraph, dict[str, OpState], "Ctx", int], "SkillGraph | None"]
# (an operation whose call that acts was made and never answered, what it reads, ctx, what is known of it) -> whether it
# was done, and what the steps after it read of it then; it raises ``Unsettled`` when nobody says
Unfinished = Callable[[Op, dict[str, Any], "Ctx", str], "tuple[bool, Any]"]
UNSTARTED = ("pending", "dormant", "fallback")


class Runtime:
    def __init__(self, execute: Executor, repair: Repairer | None = None, extend: Extender | None = None,
                 revise: Reviser | None = None, unfinished: Unfinished | None = None) -> None:
        self.execute = execute
        self.repair = repair
        self.extend = extend
        self.revise = revise
        self.unfinished = unfinished

    def run(self, graph: SkillGraph, ctx: "Ctx", *, inputs: dict[str, Any] | None = None,
            parallel: int | None = None, review: Reviewer | None = None, progress: Progress | None = None) -> Outcome:
        """Run ``graph`` to its end. ``progress``: where what it comes to is written as it goes; one that was read back
        (``Progress.load``) has the graph itself, which goes on from where it stopped."""
        inputs = dict(inputs or {})
        around = inputs.pop(RUN, None) or {}  # (a group counts in the zone of its process, and is a part of its run)
        base = Base({"task": inputs.get("task", ""), "inputs": inputs, **{k: v for k, v in inputs.items()
                                                                          if k not in ("task", "inputs")}})
        base.zone = zone_of(graph, str(around.get("zone") or ctx.h("zone", "") or ""))
        if base.zone != str(ctx.h("zone", "") or ""):  # (its tools count in it too)
            ctx = ctx.at(harness={**ctx.harness, "zone": base.zone})
        base.files = lambda card: open_card(ToolCtx(ctx.tools.root, ctx), card)
        base.about = around.get("about") or {"execution": {"id": ctx.run_id},
                                             "workflow": {"name": ctx.skills[-1] if ctx.skills else ""}}
        # what is counted: the repairs and re-plans left, the re-plans made, the plan's parts, the reviews of its answer
        # and the times the person's words changed it
        count = {"edits": int(ctx.h("max_edits", 3)), "replans": int(ctx.h("max_replans", 1)), "n": 0, "parts": 1,
                 "reviews": 0, "revisions": 0}
        workers = max(1, int(parallel or ctx.h("parallel", 4)))
        progress = progress or Progress()
        begun: dict[str, dict[str, Any]] = {}  # what was under way when the run stopped: its row, and its items'
        told: set[str] = set()  # the operations whose end without a run was said
        # where the top plan reads on in what the person said while it ran (a plan made from the task as it stands
        # already has what was said before)
        heard = ctx.budget.planned if ctx.depth == 0 else 0
        if progress.had is None:
            g = graph.copy().normalize()
            states = {op.id: OpState("dormant" if g.dormant(op.id) else "pending") for op in g.ops}
            edits: list[dict[str, Any]] = []
            ctx.emit("graph.start", ops=len(g.ops), output=g.output, shape=g.shape(), **({"more": True} if g.more else {}))
            progress.save(g, states, count, edits)
        else:
            g, states, edits, begun = self._taken_up(progress.had, count)
            told = {i for i, s in states.items() if s.status in ("skipped", "failed") and not s.attempts}
            ctx.emit("graph.resumed", ops=len(g.ops), output=g.output, shape=g.shape(),
                     states={i: s.status for i, s in states.items()}, begun=sorted(begun),
                     done=sum(s.status == "done" for s in states.values()), **({"more": True} if g.more else {}))

        def save(anew: Collection[str] = (), stopped: Collection[str] = ()) -> None:
            """What the graph has come to. A call that acts, made before the run stopped and never answered, stays written
            as that until its step is gone on with: a second stop asks about it too."""
            progress.save(g, states, count, edits, anew=anew, leave={
                *stopped, *(i for i, was in begun.items() if was["status"] == ACTING)})

        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                while True:
                    # what was under way when the run stopped ends first, as it would have: nothing is decided before,
                    # and nothing new begins
                    ready = [op for op in self._ready(g, states, base) if op.id in begun
                             and begun[op.id]["status"] != "failed"] if begun else []
                    if not ready:
                        for op in [o for o in g.ops if states[o.id].status == ERROR]:  # the run stopped before this
                            self._on_failure(g, states, op, states[op.id].error, ctx, count, edits)
                        if ctx.depth == 0:  # between steps, never during one: a step running finishes first
                            news, heard = ctx.budget.news(heard)
                            if news:
                                count["revisions"] += 1
                                self._revised(g, states, ctx, news, edits, count["revisions"])
                        ready = self._ready(g, states, base)
                    self._unrun(g, states, ctx, told)
                    if not ready:
                        save()
                        extended = self._extend(g, states, ctx, count["parts"] + 1)
                        if not extended and review is not None:
                            count["reviews"] += 1
                            extended = self._reviewed(g, states, ctx, count["parts"] + 1, review, count["reviews"])
                        if not extended:
                            break
                        count["parts"] += 1
                        save()
                        continue
                    for op in ready:
                        states[op.id].status = "running"
                    save(anew={op.id for op in ready} - set(begun))
                    futures = {op.id: pool.submit(self._run_op, op, self._env(g, base, states, op),
                                                  ctx.with_node(op.id, final=self._answers(g, op)), workers, progress,
                                                  begun.pop(op.id, None))
                               for op in ready}
                    fatal: BudgetExceeded | None = None
                    stopped: set[str] = set()  # what a spent budget or a person's stop cut short: still under way
                    for op in ready:  # results are applied in graph order: the outcome is deterministic
                        made = futures[op.id].result()
                        st = states[op.id]
                        st.attempts += made.attempts
                        st.seconds += made.seconds
                        st.about = made.about
                        if made.error is None:
                            st.status, st.output, st.error, st.note = "done", made.output, "", made.note
                            self._settled(g, states, op.id)
                            continue
                        st.error = made.error
                        if made.fatal is None:
                            self._on_failure(g, states, op, made.error, ctx, count, edits)
                        else:
                            st.status, fatal = "failed", fatal or made.fatal
                            stopped.add(op.id)
                    save(stopped=stopped)
                    if fatal is not None:
                        raise fatal
            except BudgetExceeded as exc:
                ctx.emit("graph.end", status="failed", error=str(exc))
                raise
        for op in g.ops:  # whatever never became runnable
            st = states[op.id]
            if st.status in ("pending", "dormant", "fallback"):
                st.status, st.note = "skipped", st.note or ("not needed" if st.status == "dormant" else NOT_REACHED)
        self._unrun(g, states, ctx, told)
        save()
        out_id = g.output
        out_state = states.get(out_id)
        no_branch = False
        # a step laid out by hand that failed, with nothing that deals with it, is no side matter: the run failed
        loose = [i for i, s in states.items() if s.status == "failed" and s.note != SUPERSEDED and g.op(i).takes_rows()
                 and not any(states[h].status == "done" for h in g.succs(i, ("error",)))]
        empty = out_state is not None and out_state.status == "skipped" and self._nothing_came(g, states, out_id)
        if out_state and out_state.status == "skipped" and (empty or not out_state.note.startswith("upstream")):
            # The output's branch was not taken: the result of the branch that WAS taken stands in. What the
            # output depends on (the router, its inputs) never does — when no branch matched, that is a failure,
            # not an answer. Rows that none of the steps before it let through are no failure: it had nothing to do.
            upstream = g.ancestors(out_id)
            done = [i for i in g.topo() if states[i].status == "done" and i not in upstream and g.op(i).code != START]
            if done:
                out_id = done[-1]
                out_state = states[out_id]
            else:
                no_branch = not empty
        answer = reply_of(g, states)
        if loose:
            status, output = "failed", None
            error = "; ".join(f"{i}: {states[i].error}" for i in loose[:3])
        elif answer is not None and (empty or out_state and out_state.status == "done"):
            status, output, error = "ok", answer["body"], ""  # a step said what the answer is
        elif out_state and out_state.status == "done":
            status, output, error = "ok", out_state.output, ""
        elif empty:
            status, output, error = "ok", [], ""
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
            parts = count["parts"]
            ctx.emit("plan.unfinished", parts=parts, remaining=left)
            if status == "ok":
                status, output = "failed", None
                error = f"the plan was not finished after {parts} part{'s' if parts != 1 else ''}" + (
                    f"; still to do: {left}" if left else "")
        ctx.emit("graph.end", status=status, error=error or None, edits=len(edits),
                 **({"parts": count["parts"]} if count["parts"] > 1 else {}))
        return Outcome(status, output, g, states, error, edits, answer)

    # -- going on after a stop ------------------------------------------------------------------------------------
    def _taken_up(self, had: Had, count: dict[str, int]
                  ) -> tuple[SkillGraph, dict[str, OpState], list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """The graph of a run that goes on (NG-1501), its states as they were, its edits, and what was under way when it
        stopped, with what is known of it: that is ahead again. What followed from an end and was not written yet
        follows now. ``count`` goes on from what was counted; a person who goes on with a run that failed gives it the
        repairs of a new one."""
        g = SkillGraph.from_dict(had.graph)
        g.more, g.remaining = bool(had.graph.get("more")), str(had.graph.get("remaining") or "")
        count.update({k: int(v) for k, v in had.count.items()
                      if k in count and not (had.afresh and k in ("edits", "replans"))})
        states: dict[str, OpState] = {}
        begun: dict[str, dict[str, Any]] = {}
        for op in g.ops:
            row = had.rows.get(op.id) or {}
            st = states[op.id] = OpState(str(row.get("status") or ("dormant" if g.dormant(op.id) else "pending")),
                                         row.get("output"), str(row.get("error") or ""), int(row.get("attempts") or 0),
                                         float(row.get("seconds") or 0), str(row.get("note") or ""),
                                         dict(row.get("about") or {}))
            if st.status in ("running", ACTING):
                begun[op.id] = {**row, "items": had.items.get(op.id) or {}}
                st.status, st.output = "pending", None
        if had.afresh:
            self._afresh(g, states, begun, had)
        for i in g.topo():
            if states[i].status in ("done", "skipped", "failed"):
                self._settled(g, states, i, failed=states[i].status == "failed")
        return g, states, list(had.edits), begun

    def ended(self, progress: Progress) -> tuple[SkillGraph, dict[str, OpState]]:
        """The graph of a run that had ended, and its states, as they were kept."""
        return self._taken_up(progress.had, {})[:2]

    @staticmethod
    def _afresh(g: SkillGraph, states: dict[str, OpState], begun: dict[str, dict[str, Any]], had: Had) -> None:
        """What failed for good is tried again, and what was left out because of it is ahead again. An operation whose
        failure was dealt with stays as it is: another plan took its place, or its error branch ran."""
        failed = [i for i, s in states.items() if s.status in ("failed", ERROR) and s.note != SUPERSEDED
                  and not any(states[h].status == "done" for h in g.succs(i, ("error",)))]
        ahead = list(failed) + [i for i, s in states.items() if s.status == "skipped" and s.note == NOT_REACHED]
        for i in ahead:  # grows as it goes: what came after each of them
            ahead += [e.dst for e in g.edges if e.src == i and e.dst not in ahead and states[e.dst].status != "done"]
        for i in ahead:
            states[i] = OpState("dormant" if g.dormant(i) else "pending", attempts=states[i].attempts,
                                seconds=states[i].seconds)
            if i in failed and i in had.rows:
                begun[i] = {**had.rows[i], "status": "failed", "items": had.items.get(i) or {}}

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
    def _ready(self, g: SkillGraph, states: dict[str, OpState], base: "Base") -> list[Op]:
        ready: list[Op] = []
        for op_id in g.topo():
            op = g.op(op_id)
            st = states[op_id]
            if op is None or st.status != "pending":
                continue
            preds = g.in_edges(op_id, WAITS)
            # (a step for what several others could not work on takes it of them all, once each is done with)
            if any(states[e.src].status not in FINISHED for e in preds + g.in_edges(op_id, ("error",))):
                continue
            failed = {e.src for e in preds if states[e.src].status == "failed"}
            if op.takes_rows():  # one whose failure is dealt with gave no rows, and the others may have given some
                failed -= {i for i in failed if g.succs(i, ("error",))}
            if failed:
                self._skip(g, states, op_id, "upstream failed")
                continue
            flows = [e for e in preds if e.kind != "read"] or preds  # what it takes from, beside what it only reads
            if flows and all(states[e.src].status in ("skipped", "failed") for e in flows):
                self._skip(g, states, op_id, "upstream skipped" if any(states[e.src].status == "skipped" for e in flows)
                           else "nothing came")
                continue
            blocked = next((e for e in preds if e.kind == "cond" and (
                states[e.src].status != "done" or route(states[e.src].output) != e.label.lower())), None)
            if blocked is not None:
                self._skip(g, states, op_id, f"route of {blocked.src} is not {blocked.label!r}")
                continue
            if op.code == START and self._begun_elsewhere(g, op, base):
                self._skip(g, states, op_id, "begun by another start")
                continue
            exits = [e for e in flows if e.label and e.kind == "data"]
            if not (exits or op.when):
                ready.append(op)
                continue
            env = self._env(g, base, states, op)
            flow: Flow = env["$"]
            if len(exits) == len(flows) and not any(
                    states[e.src].status == "done" and flow.passed(e) for e in exits):
                self._skip(g, states, op_id, "nothing came by " + ", ".join(f"{e.src}.{e.label}" for e in exits))
                continue
            if op.when.strip() == INPUT:
                if not flow.came():
                    self._skip(g, states, op_id, "nothing came")
                    continue
            elif op.when:
                try:
                    if not truthy(op.when, env):
                        self._skip(g, states, op_id, f"condition false: {op.when}")
                        continue
                except (ExprError, TypeError, ValueError) as exc:
                    st.status, st.error = "failed", f"condition {op.when!r}: {exc}"
                    self._settled(g, states, op_id, failed=True)
                    continue
            ready.append(op)
        return ready

    @staticmethod
    def _nothing_came(g: SkillGraph, states: dict[str, OpState], op_id: str) -> bool:
        """Whether a step did not run because no rows came as far as it: the steps before it let none through, or dealt
        with the ones that failed. One left out for another reason (a route not taken, a condition, a failure that nothing
        deals with) is another matter."""
        ahead, seen = [op_id], set()
        while ahead:
            i = ahead.pop()
            seen.add(i)
            if states[i].note.startswith("nothing came"):
                continue
            if states[i].note != "upstream skipped":
                return False
            flows = [e.src for e in g.in_edges(i, ("data", "cond"))] or g.preds(i)
            ahead += [s for s in flows if states[s].status == "skipped" and s not in seen]
        return True

    @staticmethod
    def _begun_elsewhere(g: SkillGraph, op: Op, base: dict[str, Any]) -> bool:
        """Whether a graph with several starts was begun by another of them than ``op``: the caller names the one
        (``inputs["$start"]``, its id or its name), else it is the first."""
        starts = [o for o in g.ops if o.code == START]
        by = str((base.get("inputs") or {}).get("$start") or starts[0].id)
        return op.id != by and op.name != by and any(by in (o.id, o.name) for o in starts)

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
                if failed or e.kind == "error" and states[op_id].about.get("failed"):  # some of its rows failed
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
        """What follows from an operation's error. ``budget``: the repairs and re-plans left (``count``)."""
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
            states[op.id].status = "failed"
            for oid, s in states.items():  # the old remaining work is superseded, what runs beside it too if it fails
                if oid not in done and s.status != "skipped":
                    s.note = SUPERSEDED
                    if s.status in ("pending", "dormant"):
                        s.status = "skipped"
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

    def _env(self, g: SkillGraph, base: "Base", states: dict[str, OpState], op: Op) -> dict[str, Any]:
        env = dict(base)
        nodes = {}
        for oid, s in states.items():
            if s.status == "done":
                env[oid] = s.output
            nodes[oid] = {"output": s.output, "status": s.status, "error": s.error}
        env["nodes"] = nodes
        env["$"] = Flow(g, states, op.id, base, base.zone, base.about, base.files)
        errors = [states[e.src].error for e in g.in_edges(op.id, ("error", "fallback")) if states[e.src].error]
        if errors:
            env["error"] = "; ".join(errors)
        return env

    def _run_op(self, op: Op, env: dict[str, Any], octx: "Ctx", workers: int, progress: Progress,
                was: dict[str, Any] | None = None) -> Made:
        """``octx``: the run's context at this step. ``progress``: where its end is written, before anything goes on from
        it. ``was``: its row, and its items', when it had begun before the run stopped."""
        t0 = time.monotonic()
        octx.emit("op.start", kind=op.kind, name=op.label(), **({"resumed": True} if was else {}))
        attempts = 0
        try:
            flow: Flow = env["$"]
            if op.off:
                output = _passed_on(op, flow)
            elif op.foreach:
                output, attempts = self._map(op, env, octx, workers, progress, was)
            else:
                try:
                    output, attempts = self._loop(op, env, octx, progress, was)
                    output = at_home(_given(op, output), flow.places(op.id))
                except (OpError, StepError) as exc:
                    if flow.lets != "pass":
                        raise
                    output, attempts = _failed_whole(op, str(exc), flow), max(attempts, 1)
            if op.never_empty:
                output = _never_empty(op, output, flow)
            note = getattr(output, "note", "")
            output, about = bare(output)
            secs = time.monotonic() - t0
            progress.ended(op, output=output, attempts=attempts, seconds=secs, about=about)
            octx.emit("op.end", kind=op.kind, status="done", seconds=round(secs, 3), attempts=attempts,
                      preview=clip(as_text(output), 240), **({"note": note} if note else {}))
            return Made(output, None, attempts, secs, None, about, note)
        except BudgetExceeded as exc:
            secs = time.monotonic() - t0
            octx.emit("op.end", kind=op.kind, status="failed", error=str(exc), seconds=round(secs, 3))
            return Made(None, str(exc), max(attempts, 1), secs, exc)
        except Exception as exc:
            secs = time.monotonic() - t0
            msg = str(exc) if isinstance(exc, (OpError, StepError)) else f"{type(exc).__name__}: {exc}"
            progress.ended(op, error=msg, attempts=max(attempts, 1), seconds=secs)
            octx.emit("op.end", kind=op.kind, status="failed", error=clip(msg, 400), seconds=round(secs, 3))
            return Made(None, msg, max(attempts, 1), secs, None)

    def _map(self, op: Op, env: dict[str, Any], octx: "Ctx", workers: int, progress: Progress,
             was: dict[str, Any] | None) -> tuple[list[Any], int]:
        """An operation on each item of a list, side by side (``batch``: on so many of them at a time). What an item came
        to before the run stopped stands (one that failed is tried again when a person goes on with a run that failed);
        the others are gone on with."""
        flow: Flow = env["$"]
        whole = flow.came() if op.foreach.strip() == INPUT else [] if flow.unmade(op.foreach) else _each(op.foreach, env)
        size = max(1, op.batch)
        items = [whole[i:i + size] for i in range(0, len(whole), size)] if op.batch else whole
        limit, note = int(octx.h("max_foreach", 20)), ""
        if op.kind in ("tool", "code"):  # what costs no model call may go over a longer list
            limit = max(limit, int(octx.h("max_rows", 1000)))
        if len(items) > limit:
            note = f"the list has {len(items)} items and one step takes {limit} at most ("\
                   + ("harness.max_rows)" if op.kind in ("tool", "code") else "harness.max_foreach)")
            if op.takes_rows():
                raise OpError(note)
            items, note = items[:limit], f"{note}: the last {len(items) - limit} were not taken"
        outputs: list[Any] = [None] * len(items)
        failed: dict[int, str] = {}
        attempts = 0
        kept_rows = (was or {}).get("items") or {}
        settled = ("done",) if was and was["status"] == "failed" else ("done", "failed")
        octx.emit("op.items", items=[clip(" ".join(as_text(it).split()), 80) for it in items],
                  **({"done": sorted(i for i, r in kept_rows.items() if r["status"] in settled)} if kept_rows else {}))
        stop, turn, ahead = threading.Event(), threading.Lock(), 0.0
        # a step that takes rows stops at the first it cannot work on, unless it is told to let them pass or has an edge
        # for them; the list of a plan goes on without the items that failed, while one is done
        on_error = "pass" if flow.graph.succs(op.id, ("error",)) and op.takes_rows() else op.on_error or (
            "stop" if op.takes_rows() else "")

        def one(i: int, it: Any, row: dict[str, Any] | None) -> tuple[Any, int] | None:
            if stop.is_set():
                return None
            part_ = op.batch or op.graph  # it is given its own rows, and not all of them with the number of its own
            here = flow.over((it if op.batch else [it]) if part_ else whole, i * size if part_ else 0)
            if op.pace:
                nonlocal ahead
                with turn:  # one begins so many seconds after the one before it
                    octx.budget.pause(max(0.0, ahead - time.monotonic()))
                    ahead = time.monotonic() + op.pace
            try:
                return self._item(op, {**env, "item": it, "index": i, "$": here}, octx, progress, row)
            except Exception:
                if on_error == "stop":  # at once: the thread takes the next item before anybody reads of this one
                    stop.set()
                raise

        if items:
            with ThreadPoolExecutor(max_workers=max(1, min(op.at_once or workers, len(items)))) as pool:
                futures: list[Future | None] = []
                for i, it in enumerate(items):
                    row = kept_rows.get(i) or ({"status": was["status"]} if was else None)
                    futures.append(None if i in kept_rows and kept_rows[i]["status"] in settled
                                   else pool.submit(one, i, it, row))
                for i, f in enumerate(futures):
                    try:
                        if f is None:
                            if kept_rows[i]["status"] == "failed":
                                raise OpError(kept_rows[i]["error"])
                            outputs[i] = knowing(kept_rows[i]["output"], kept_rows[i].get("about") or {})
                            continue
                        made = f.result()
                        if made is not None:
                            outputs[i], n = made
                            attempts += n
                    except BudgetExceeded:
                        stop.set()
                        raise
                    except Exception as exc:
                        failed[i] = str(exc)
        if failed and (on_error == "stop" or on_error == "" and len(failed) == len(items)):
            raise OpError(("every item failed: " if len(failed) == len(items) > 1 else "")
                          + "; ".join(f"item {i}: {failed[i]}" for i in sorted(failed)[:3]))
        return self._gathered(op, flow, whole, items, outputs, failed, note), attempts

    @staticmethod
    def _gathered(op: Op, flow: Flow, whole: list[Any], items: list[Any], outputs: list[Any], failed: dict[int, str],
                  note: str) -> Rows | Exits:
        """What a step that went over a list gives: one part for each item, or the rows of them all in one list
        (``gives``, a group), by the exits it sorts them into. An item that failed goes by the edge ``error`` when the step
        has one, and else stands in the list as what it was, with the reason: it is never taken for a result."""
        at, size, took, exits = flow.places(op.id), max(1, op.batch), op.takes_rows(), op.exits()
        by_edge = took and bool(flow.graph.succs(op.id, ("error",)))
        out: dict[str, list[Any]] = {e: [] for e in exits or [""]}
        origin: dict[str, list[list[Place]]] = {e: [] for e in out}
        aside: list[tuple[int, Any]] = []
        for i, made in enumerate(outputs):
            mine = at[i * size:(i + 1) * size]
            if i in failed:
                made = [with_error(r, failed[i]) for r in (items[i] if op.batch else [items[i]])] if took \
                    else [{"error": failed[i]}]
                if by_edge or exits:
                    aside += [(i * size + k, r) for k, r in enumerate(made)]
                    continue
            elif not exits:
                made = made if isinstance(made, Rows) else rows(made) if op.gives == "rows" else [_given(op, made)]
            for e in out:
                got = rows(part(made, e)) if exits else made
                of = getattr(part(made, e) if exits else made, "of", None)
                out[e] += got
                origin[e] += [[mine[k] for k in o if k < len(mine)] for o in of] if of is not None else [
                    [mine[k]] if len(got) == len(mine) else list(mine) if len(mine) == 1 else [] for k in range(len(got))]
        if failed:
            note = "; ".join(filter(None, [note, some_failed(len(failed), len(items), failed[min(failed)], "items")]))
        answer = next((a for m in outputs if (a := getattr(m, "answer", None))), None)
        if len(items) * size < len(whole):  # what the list had beyond the limit
            out[""].append({"error": note.partition("; ")[0]})
            origin[""].append([])
        if exits:
            return Exits({e: Rows(out[e], origin[e] if at else None) for e in out}, aside, note, answer)
        same = all(o == [p] for o, p in zip(origin[""], at)) and len(origin[""]) == len(at)  # a row for each: nothing
        return Rows(out[""], None if same or not at else origin[""], aside, note, answer=answer)  # to remember

    def _item(self, op: Op, env: dict[str, Any], ctx: "Ctx", progress: Progress, was: dict[str, Any] | None
              ) -> tuple[Any, int]:
        """One item of a map, its end said when it ends (they run side by side)."""
        t0, ok = time.monotonic(), False
        try:
            out, attempts = self._loop(op, env, ctx.at(item=env["index"]), progress, was)
            plain, about = bare(out)
            progress.ended(op, env["index"], output=plain, attempts=attempts, seconds=time.monotonic() - t0,
                           about={k: v for k, v in about.items() if k in ("of", "answer")})
            ok = True
            return out if op.graph else plain, attempts
        except BudgetExceeded:
            raise
        except Exception as exc:
            progress.ended(op, env["index"], error=str(exc), seconds=time.monotonic() - t0)
            raise
        finally:
            ctx.emit("op.item", index=env["index"], ok=ok, seconds=round(time.monotonic() - t0, 3))

    def _loop(self, op: Op, env: dict[str, Any], ctx: "Ctx", progress: Progress, was: dict[str, Any] | None = None
              ) -> tuple[Any, int]:
        """An operation, or one item of its list: tried again while it fails, repeated until it is right. ``was``: its
        row when it had begun before the run stopped: the times it was repeated stand, a sub-run it was in goes on
        (``Ctx.again``), and a call that acts, made and never answered, is asked about before anything else: done, it is
        not made again, whatever ``until`` says of a result nobody kept."""
        ctx.budget.check()  # (a step that costs nothing is not counted, and stops with the run all the same)
        begin = min(int((was or {}).get("iter") or 0), max(1, op.max_iter) - 1)
        prev: Any = knowing(was["output"], was.get("about") or {}) if was is not None and begin else None
        ctx = ctx.at(acting=partial(progress.acting, op, ctx.item))
        at = {"item": ctx.item} if ctx.item >= 0 else {}
        attempts = 0
        for it in range(begin, max(1, op.max_iter)):
            e = {**env, "iter": it, "prev": prev}
            if was is not None and was["status"] == ACTING:
                if self.unfinished is None:
                    raise OpError("the run stopped while it was under way: whether it was done is not known")
                done, out = self.unfinished(op, e, ctx, "")
                if done:
                    return out, attempts
            last: BaseException | None = None
            for a in range(op.retries + 1):
                attempts += 1
                try:
                    out = self._sent(op, e, ctx.at(again=str(was["status"])) if was is not None else ctx)
                    break
                except (BudgetExceeded, DoneError, UnsureError):
                    raise
                except Exception as exc:
                    last, was = exc, None
                    progress.returned(op, ctx.item)
                    if a < op.retries:
                        ctx.emit("op.retry", attempt=a + 1, error=clip(str(exc), 200), **at)
                        if op.pause:
                            ctx.budget.pause(op.pause * 2 ** a)
            else:
                raise last if last else OpError("failed")
            prev, was = out, None
            if op.until and truthy(op.until, {**e, "output": out, op.id: out}):
                break
            going = len(rows(part(out, op.again))) if op.again else 0  # the rows of a group that go through it once more
            if op.again and not going:
                return Exits({k: v for k, v in out.items() if k != op.again}, answer=getattr(out, "answer", None)), attempts
            if going and it >= op.max_iter - 1:
                raise OpError(f"it went round {op.max_iter} times (max_iter), and {going} "
                              f"{'row is' if going == 1 else 'rows are'} still to go round")
            if (op.until or op.again) and it < op.max_iter - 1:
                ctx.emit("op.iterate", iter=it + 1, **at)
                progress.again(op, ctx.item, it + 1, *bare(out))
        return prev, attempts

    def _sent(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> Any:
        """What an operation makes. When it is a call that acts, was sent and was never answered, a person says whether it
        was done, and it is made again only when they say that it was not. With nobody to say, it fails where the graph
        says what is done with a step that fails, and else ends the run, which asks again when somebody goes on with it.
        Regression: ``retries`` sent such a call again by itself, and one order was placed twice."""
        while True:
            try:
                return self.execute(op, env, ctx)
            except UnsureError as exc:
                if self.unfinished is None:
                    raise
                try:
                    done, out = self.unfinished(op, env, ctx, str(exc))
                except Unsettled:
                    if op.on_error == "pass" or env["$"].graph.succs(op.id, ("error",)):
                        raise exc from None
                    raise
                if done:
                    return out


def _passed_on(op: Op, flow: Flow) -> Any:
    """What a step that is switched off gives: the rows that came, by its first exit when it has exits."""
    came, exits = Rows(flow.came(), [[p] for p in flow.places(op.id)]), op.exits()
    return Exits({e: came if e == exits[0] else Rows([], []) for e in exits}) if exits else came


def _failed_whole(op: Op, why: str, flow: Flow) -> Any:
    """What a step gives that took all its rows at once, failed, and is to go on (``on_error``): one row with the reason, by
    its first exit when it has exits."""
    exits, note = op.exits(), f"it failed: {clip(why, 160)}"
    row = Rows([{"error": why}], [list(flow.places(op.id))])
    return Exits({e: row if e == exits[0] else Rows([], []) for e in exits}, None, note) if exits else Rows(row, row.origin, None, note)


def _never_empty(op: Op, output: Any, flow: Flow) -> Any:
    """What a step gives that has nothing to give and is to give something all the same: one empty row, made of all that
    came."""
    exits = op.exits()
    if any(rows(part(output, e)) for e in exits) or not exits and rows(output):
        return output
    empty = Rows([{}], [list(flow.places(op.id))], getattr(output, "failed", None), getattr(output, "note", ""),
                 answer=getattr(output, "answer", None))
    return Exits({**output, exits[0]: empty}, empty.failed, empty.note, empty.answer) if exits else empty


def _given(op: Op, output: Any) -> Any:
    """What a step made, as the steps after it read it (``Op.gives``)."""
    if not op.gives or op.graph:  # (a group gives the rows of its last step, whatever is said)
        return output
    if op.gives == "rows":
        return output if isinstance(output, Rows) else Rows(rows(output))
    made: dict[str, Any] = {}
    put(made, op.gives, output)
    return made


def _each(foreach: str, env: dict[str, Any]) -> list[Any]:
    """What a step goes over: what a reference or a formula gives, or a list written out in the step, whose parts may be
    references."""
    written = _written_list(foreach)
    return unwrapped(_items(render(foreach, env))) if written is None else render(written, env)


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
        if (inside := o.inside()) is not None:  # the steps of a group read those around it
            inside = inside.copy()
            rename_ops(inside, {k: v for k, v in rename.items() if k not in set(inside.ids())})
            o.graph = inside.to_dict()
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
    """Point a re-plan's references (``{{s1}}`` in templates, ``s1`` in conditions and formulas, ``$('s1')`` in formulas
    and programs) at its renamed ops."""
    if isinstance(value, dict):  # (a condition of an operation on rows is a formula without its braces)
        return {k: _rename_refs(v, rename, expr=expr or k == "where" and isinstance(v, str) and v.lstrip()[:1] == "=")
                for k, v in value.items()}
    if isinstance(value, list):
        return [_rename_refs(v, rename, expr=expr) for v in value]
    if not isinstance(value, str) or not value:
        return value
    if expr:
        return _renamed(value, rename, formula=value.lstrip().startswith("="))
    if script.OPEN in value:
        try:
            return "".join(_rename_refs(p, rename) if isinstance(p, str) else
                           script.OPEN + "?" * p[0] + _renamed(p[1], rename, formula=True) + "}}"
                           for p in script.split(value))
        except script.ScriptError:
            pass  # it cannot be read, and its step says so
    for old, new in rename.items():
        value = re.sub(r"\{\{\s*" + re.escape(old) + r"(?=[\s.}])", "{{" + new, value)
        value = re.sub(rf"\$\((['\"]){re.escape(old)}\1\)", rf"$(\g<1>{new}\g<1>)", value)
    return value


def _renamed(text: str, rename: dict[str, str], *, formula: bool) -> str:
    """A condition or a formula with the steps it names renamed."""
    for old, new in rename.items():
        text = re.sub(r"(?<![\w.'\"$])" + re.escape(old) + r"(?![\w'\"$])", new, text)
        if formula:
            text = re.sub(rf"(\$\(|\$node\[|\$items\()(['\"]){re.escape(old)}\2", rf"\g<1>\g<2>{new}\g<2>", text)
    return text
