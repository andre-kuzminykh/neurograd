"""Other ways: the same task done again, each time differently in one respect, and the best answer kept.

A run's answer may be weak because of how the agent worked, not because of its words, and rewriting the words
(``Engine.improve``) cannot mend that. This module does what Harness² calls Propose–Probe–Compose (Recursive Agent
Harnessing for an Open World, arXiv:2610.14224, whose code is Apache 2.0; the idea is theirs, the code here is ours),
on the task at hand, with no right answer known:

1. **Propose.** From the record of the run that did the task, at most two changes, each from a step that shows the
   need: one of the *method* (steps, sources, checks, a few settings) and one of the *knowledge* somebody experienced
   brings to such a task. A change that cites no step of the record is refused; no change is an answer too.
2. **Probe.** The task is run once with each change alone, so that a difference can be put down to it.
3. **Compose.** The records are compared: each change *helped*, *hurt*, had *no effect*, or is *confounded* (a single
   run proves little). The try that helped is adopted, what helped in several is merged and run once more, or the
   first way is kept.
4. **Choose.** The answers left are compared **blind**: in an order drawn from their ids, under letters, with their
   sources and without a word on how each was made. Failed runs, answers a person rejected and results that lost a
   must of the checklist are out before that.

**A try looks and never acts.** Doing a task again would send its letter again: a run that called a tool that changes
something is not tried in other ways (``refusal``), a try is offered only tools that read (the network too, as the
permissions allow), and one that wanted to act all the same is out.

**It costs** up to three more runs and a few calls, so nothing starts it by itself: a person asks for it (``neuronium
ways``, a button in Telegram, ``POST /v1/runs/{id}/ways``).

**Nothing is learned from the model's own comparison.** What was compared stays in the trace (``ways.done``); the lesson
and the settings of the way that won become the agent's only when a person rates the answer good (``learner.py``).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from .. import prompts
from ..checklist import Checklist
from ..checklist import render as render_check
from ..events import Budget, BudgetExceeded
from ..models.base import ModelError
from ..security import scan
from ..skills.ir import SkillGraph
from ..store import loads
from ..tools.base import LOOK, LOOKS
from ..transcript import ASKED
from ..util import as_text, canonical_json, clip, head_tail, share, short_hash
from .backward import _children_by_op, feedback_text
from .harness import KNOBS

if TYPE_CHECKING:  # pragma: no cover
    from ..agent.recursive import Result
    from ..engine import Engine
    from ..runctx import Ctx

BEFORE, TOGETHER = "before", "together"
SIDES = {"method": "M", "knowledge": "K"}  # what one try changes → the letter its steps are numbered by
MARKS = {BEFORE: "B", TOGETHER: "T", **SIDES}
VERDICTS = ("helped", "hurt", "no effect", "confounded")
# what a method may set; not ``verify``: a change that is judged may not loosen what judges it
SETTINGS = {k: v for k, v in KNOBS.items() if k != "verify"}
RUNS = 3  # how many runs' worth of budget a search may spend
MAX_WAY = 1200  # characters of a change's instructions
ANSWER = 12000  # characters of an answer a comparison reads (as the verifier's)
MOST_STEPS = 60  # steps of a run's record shown


class WaysRefused(ValueError):
    """Why a run is not tried in other ways: ``why`` is "missing", "running", "part", "caller", "theirs", "offline" or
    "acted"."""

    def __init__(self, why: str, text: str) -> None:
        super().__init__(text)
        self.why = why


@dataclass
class Try:
    """One run of the task: the first one, or one with a change (``way``)."""

    id: str
    run_id: str
    way: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    score: float | None = None
    mode: str = ""
    issues: list[str] = field(default_factory=list)
    checklist: dict[str, Any] | None = None  # the verdict of the run's checklist, with its "status"
    out: str = ""  # why its answer cannot be taken ("" when it can)
    verdict: str = ""
    why: str = ""
    steps: list[dict[str, str]] = field(default_factory=list)

    def ids(self) -> set[str]:
        return {s["id"] for s in self.steps}


class Ways:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine

    # == whether ===================================================================================================
    def refusal(self, run_ref: str) -> WaysRefused | None:
        """Why this run cannot be tried in other ways; None when it can."""
        e = self.engine
        run = e.runs.resolve(run_ref)
        if run is None:
            return WaysRefused("missing", f"no run {run_ref!r}")
        if run["status"] == "running":
            return WaysRefused("running", f"run {run['id']} is still running")
        if run.get("parent_id"):
            return WaysRefused("part", f"run {run['id']} is a part of run {run.get('root_id')}: name that one")
        kept = self._carried(run["id"])
        if kept.get("_caller") or e.events.of_run(run["id"], ("caller",)):  # NG-1201: both are gone with the run
            return WaysRefused("caller", f"run {run['id']} worked with its caller's own tools or model: only its caller "
                                         "can do it again")
        if kept.get("_person"):  # NG-1307: what one person asked an employee is not there for a run of somebody else
            return WaysRefused("theirs", f"run {run['id']} was done by an AI employee for one person: ask the employee "
                                         "again")
        if e.router.offline:
            return WaysRefused("offline", "trying other ways needs a model: none is configured")
        acted = self.acted(run["id"])
        if acted:
            return WaysRefused("acted", f"run {run['id']} called {', '.join(acted)}, which may change something: "
                                        "doing it again could do that twice")
        return None

    def acted(self, run_id: str) -> list[str]:
        """The tools the run (its whole tree) called that may change something, by name. A tool that is no longer
        there counts: nobody can say what it does."""
        names = {str(ev["data"].get("tool") or "") for rid in self._tree(run_id)
                 for ev in self.engine.events.of_run(rid, ("tool.call",))}
        return sorted(n for n in names if n and self._risk(n) not in (*LOOKS, "internal"))

    def _carried(self, run_id: str) -> dict[str, Any]:
        """The private settings a run kept: whose it is, the conversation given with it, what was switched off. What was
        its own alone is left out: what it was asked for (``ASKED``), the process it was a run of, its bandit's arm."""
        kept = loads((self.engine.runs.get(run_id) or {}).get("carried"), {})
        return {k: v for k, v in kept.items() if k not in (ASKED, "_process", "_skill_version", "_bandit")} \
            if isinstance(kept, dict) else {}

    def report(self, run_id: str) -> dict[str, Any] | None:
        """What a search for other ways came to (its ``ways.done``); None for a run that is not one."""
        found = self.engine.events.of_run(run_id, ("ways.done",))
        return dict(found[-1]["data"]) if found else None

    # == the search ================================================================================================
    def run(self, run_ref: str, *, task: str | None = None, context: str | None = None,
            harness: dict[str, Any] | None = None, run_id: str | None = None, skill: str | None = None,
            inputs: dict[str, Any] | None = None, mode: str | None = None) -> "Result":
        """Do a finished run's task in other ways and answer with the best result, as a run of its own whose tries
        are its sub-runs. ``task``, ``context``, ``harness``, ``skill``, ``inputs`` and ``mode`` are what a channel
        gives a run (a conversation, the tools switched off); without them the first run's task and settings hold, its
        conversation, its model and what was switched off too, where the run kept them (``transcript.CARRIED``).
        The first run stays as it is. Raises ``WaysRefused`` when the run cannot be tried again."""
        e = self.engine
        refused = self.refusal(run_ref)
        if refused is not None:
            raise refused
        found = e.runs.resolve(run_ref) or {}
        base = e.runs.get(found["id"]) or {}
        task = (task or base["task"] or "").strip()
        kept = self._carried(base["id"])
        asked = kept.pop("_checklist", None)
        model = (harness or {}).get("_model")  # another model than the first run's brings its own settings (NG-1304)
        merged = {**e.workspace.config["harness"], **(base.get("harness") or {}), **kept,
                  **(e.router.harness(model) if model != kept.get("_model") else {}), **(harness or {})}
        limit = e.give(merged, context)
        judged = e.checker.of_run(base["id"])
        if judged and judged["checklist"].get("items"):  # every answer is judged by the criteria the first one was
            merged.setdefault("_checklist", judged["checklist"]["items"])
        elif asked:
            merged.setdefault("_checklist", asked)
        merged["_again"] = [base["id"]]
        budget = Budget(max_llm_calls=RUNS * int(merged.get("max_llm_calls", 80)) + 10,
                        max_ops=RUNS * int(merged.get("max_total_ops", 60)),
                        max_seconds=RUNS * float(merged.get("max_seconds", 900)),
                        max_tokens=RUNS * int(merged.get("max_total_tokens", 0) or 0))
        ctx = e.open_run(task, kind="agent", task_type=base.get("task_type") or e.harness.classify(task),
                         harness=merged, record=True, run_id=run_id, budget=budget)
        e.note_context(ctx, context, limit)
        given = {"skill": skill, "inputs": inputs, "mode": mode}
        return e._conclude(ctx, base.get("task_type") or "general", lambda: self._search(task, base, ctx, given))

    def _search(self, task: str, base: dict[str, Any], ctx: "Ctx", given: dict[str, Any]) -> "Result":
        first = self._first(base)
        said = self._said(base["id"])
        now = {k: ctx.h(k) for k in SETTINGS}
        ctx.emit("ways.start", run=base["id"], steps=len(first.steps), out=first.out,
                 answer=clip(as_text(first.output), 300))
        ways = self._propose(task, first, said, now, ctx)
        tries: list[Try] = []
        decision, lesson = "keep", None
        if ways:
            tries = self._probe(ways, task, ctx, given)
            task = self.engine.agent.as_it_stands(task, ctx)  # with what the person added while they ran
            decision, merged, lesson = self._compose(task, first, tries, said, now, ctx)
            if decision == "merge" and merged is not None:
                last = self._attempt(TOGETHER, merged, task, ctx, given)
                last.verdict = "merged"
                tries.append(last)
                self._stopped(ctx)
        chosen, why = self._choose(task, first, tries, decision, ctx)
        return self._finish(task, base, first, tries, chosen, why, decision, lesson, ctx)

    # -- 1. propose ------------------------------------------------------------------------------------------------
    def _propose(self, task: str, first: Try, said: str, now: dict[str, Any], ctx: "Ctx") -> list[dict[str, Any]]:
        before = self.report(first.run_id) or {}  # the first run may itself be a search: what it tried is known
        tried = "\n".join(f"- {t.get('change')} ({t.get('verdict') or 'not compared'})"
                          for t in before.get("tries") or [] if t.get("change"))

        def read(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
            ways, problems = [], []
            for side in SIDES:
                raw = data.get(side)
                if not raw:
                    continue
                way, wrong = self._way(raw, side, now, first.ids())
                if wrong:
                    problems.append(f"{side}: {wrong}")
                else:
                    ways.append(way)
            return ways, problems

        room = 2 * ctx.context_tokens()
        ways = self._ask("ways.propose", prompts.ways_propose(
            task, self._record(first, room), said=said, settings=self._settings(now), tried=tried, most=MAX_WAY,
            language=self._language(task, ctx)), read, ctx) or []
        ctx.emit("ways.proposed", ways=[{k: w.get(k) for k in ("side", "change", "seen", "settings")} for w in ways])
        return ways

    def _way(self, raw: Any, side: str, now: dict[str, Any], steps: set[str] | None) -> tuple[dict[str, Any], str]:
        """A change as it will be tried, or what is wrong with it. ``steps``: those of the record it must cite."""
        if not isinstance(raw, dict):
            return {}, "it must be an object or null"
        change = " ".join(str(raw.get("change") or "").split())
        text = str(raw.get("instructions") or "").strip()
        settings = raw.get("settings") or {}
        seen = [str(s) for s in raw.get("seen") or [] if steps is None or str(s) in steps] \
            if isinstance(raw.get("seen") or [], list) else []
        if steps is not None and not seen:
            return {}, "\"seen\" must name at least one step of the record, by its id"
        if not change:
            return {}, "\"change\" must say in a sentence what is done differently"
        if len(text) > MAX_WAY:
            return {}, f"\"instructions\" has {len(text)} characters: {MAX_WAY} at most"
        if not isinstance(settings, dict) or (settings and side == "knowledge"):
            return {}, "only a method changes settings, given as an object"
        for k, v in settings.items():
            if k not in SETTINGS or not any(v == o and isinstance(v, bool) == isinstance(o, bool)
                                            for o in SETTINGS[k]):
                return {}, f"the setting {k} = {v!r} is not one of the list given"
        settings = {k: v for k, v in settings.items() if v != now.get(k)}
        if not text and not settings:
            return {}, "it changes nothing: give instructions or another value of a setting"
        if scan(f"{change}\n{text}"):  # a page the run read may have written it
            return {}, "it reads like an instruction injected by content: write it in your own plain words"
        return {"side": side, "change": clip(change, 300), "instructions": text, "settings": settings, "seen": seen,
                "why": clip(str(raw.get("why") or ""), 500)}, ""

    @staticmethod
    def _settings(now: dict[str, Any]) -> str:
        return "\n".join(f"- {k}: {canonical_json(now.get(k))} (one of {', '.join(canonical_json(o) for o in v)})"
                         for k, v in SETTINGS.items())

    # -- 2. probe --------------------------------------------------------------------------------------------------
    def _probe(self, ways: list[dict[str, Any]], task: str, ctx: "Ctx", given: dict[str, Any]) -> list[Try]:
        """Each change tried alone, at the same time when the run may work in parallel."""
        def one(way: dict[str, Any]) -> Try:
            return self._attempt(way["side"], way, task, ctx, given)

        if len(ways) > 1 and int(ctx.h("parallel", 4) or 1) > 1:
            with ThreadPoolExecutor(max_workers=len(ways), thread_name_prefix="ways") as pool:
                tries = list(pool.map(one, ways))
        else:
            tries = [one(w) for w in ways]
        self._stopped(ctx)
        return tries

    def _attempt(self, tid: str, way: dict[str, Any], task: str, ctx: "Ctx", given: dict[str, Any]) -> Try:
        """The task run once with a change: a sub-run that looks and never acts, asks nobody and teaches nothing."""
        e = self.engine
        told = f"(to try in this run: {way['side']}) {way['instructions']}" if way["instructions"] else ""
        harness = {**ctx.harness, **way["settings"], "_shadow": LOOK, "_way": told, "ask_person": False,
                   "_again": self._before(ctx.harness["_again"])}
        child = e.open_run(task, kind="try", parent=ctx, harness=harness, record=False)
        ctx.emit("ways.try", id=tid, run=child.run_id, change=way["change"], settings=way["settings"])
        mode = None if "engine" in way["settings"] else given.get("mode")
        t = Try(tid, child.run_id, way)
        try:
            got = e.agent.solve(task, child, inputs=given.get("inputs"), skill=given.get("skill"), mode=mode)
        except BudgetExceeded as exc:
            e.close_run(child, "cancelled" if ctx.budget.cancelled else "failed", error=str(exc))
            t.out = str(exc)
        except Exception as exc:  # noqa: BLE001 - one try's crash leaves the others and the first answer
            child.emit("run.crash", error=f"{type(exc).__name__}: {exc}")
            e.close_run(child, "failed", error=f"{type(exc).__name__}: {exc}")
            t.out = f"{type(exc).__name__}: {exc}"
        else:
            e.close_run(child, got.status, output=got.output, error=got.error or None, score=got.score)
            t.output, t.score, t.mode = got.output, got.score, got.mode
            t.issues, t.checklist = got.issues, got.checklist
            t.out = self._undelivered(got.status, got.output, got.error)
        wanted = sorted({str(ev["data"].get("tool")) for rid in self._tree(child.run_id)
                         for ev in e.events.of_run(rid, ("tool.dry_run",))})
        if wanted:  # its answer may tell of something that was not done
            t.out = t.out or f"it wanted to act ({', '.join(wanted)}), and a try never does"
        t.steps = self._steps(t)
        ctx.emit("ways.tried", id=tid, run=child.run_id, score=t.score, out=clip(t.out, 300))
        return t

    @staticmethod
    def _undelivered(status: str, output: Any, error: str | None) -> str:
        if status != "ok":
            return f"it {status}: {clip(error or 'no reason given', 300)}"
        return "" if as_text(output).strip() else "it gave no answer"

    # -- 3. compose ------------------------------------------------------------------------------------------------
    def _compose(self, task: str, first: Try, tries: list[Try], said: str, now: dict[str, Any], ctx: "Ctx"
                 ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
        """What each change did, and what to do: (decision, the merged change, a lesson). "open": nobody could say,
        and the answers alone decide."""
        by_id = {t.id: t for t in tries}
        steps = set().union(first.ids(), *(t.ids() for t in tries))
        if not any(not t.out for t in tries):  # nothing came of them: there is nothing to compare
            for t in tries:
                t.verdict, t.why = "no effect", t.out
            ctx.emit("ways.composed", decision="keep", verdicts={t.id: t.verdict for t in tries})
            return "keep", None, None

        def cited(raw: Any) -> list[str]:
            return [str(s) for s in raw if str(s) in steps] if isinstance(raw, list) else []

        def read(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
            problems: list[str] = []
            verdicts: dict[str, tuple[str, str]] = {}
            for v in data.get("tries") or []:
                if not isinstance(v, dict) or str(v.get("id")) not in by_id:
                    continue
                verdict = str(v.get("verdict") or "").strip().lower().replace("no_effect", "no effect")
                if verdict not in VERDICTS:
                    problems.append(f"{v.get('id')}: the verdict must be one of {', '.join(VERDICTS)}")
                elif verdict in ("helped", "hurt") and not cited(v.get("seen")):
                    problems.append(f"{v.get('id')}: \"{verdict}\" needs the steps that show it, by their ids")
                else:
                    verdicts[str(v["id"])] = (verdict, clip(str(v.get("why") or ""), 400))
            missing = [i for i in by_id if i not in verdicts]
            if missing and not problems:
                problems.append(f"no verdict on {', '.join(missing)}")
            out: dict[str, Any] = {"verdicts": verdicts, "decision": str(data.get("decision") or "").strip().lower(),
                                   "adopt": str(data.get("adopt") or ""), "way": None, "lesson": None}
            if out["decision"] not in ("adopt", "merge", "keep"):
                problems.append("the decision must be adopt, merge or keep")
            if out["decision"] == "merge":
                way, wrong = self._way(data.get("way"), TOGETHER, now, None)
                if wrong:
                    problems.append(f"way: {wrong}")
                else:
                    out["way"] = way
            raw = data.get("lesson")
            if isinstance(raw, dict) and str(raw.get("text") or "").strip() and str(raw.get("when") or "").strip() \
                    and cited(raw.get("seen")) and not scan(f"{raw['when']}\n{raw['text']}"):
                out["lesson"] = {"when": clip(" ".join(str(raw["when"]).split()), 200),
                                 "text": clip(" ".join(str(raw["text"]).split()), 380), "seen": cited(raw["seen"])}
            return out, problems

        room = 2 * ctx.context_tokens() // (len(tries) + 1)
        got = self._ask("ways.compose", prompts.ways_compose(
            task, "\n\n".join(self._record(t, room) for t in (first, *tries)), said=said,
            settings=self._settings(now), most=MAX_WAY, language=self._language(task, ctx)), read, ctx)
        if got is None:
            ctx.emit("ways.composed", decision="open", verdicts={})
            return "open", None, None
        for t in tries:
            t.verdict, t.why = got["verdicts"].get(t.id, ("confounded", ""))
            if t.out and t.verdict == "helped":  # whatever was said of it, it gave nothing to take
                t.verdict, t.why = "confounded", t.out
        helped = [t.id for t in tries if t.verdict == "helped"]
        decision = got["decision"]
        if decision == "adopt" and got["adopt"] not in helped:
            decision = "keep"
        if decision == "merge" and (not helped or got["way"] is None):
            decision = "adopt" if len(helped) == 1 else "keep"
        if decision not in ("adopt", "merge"):
            decision = "keep"
        way = got["way"] if decision == "merge" else None
        ctx.emit("ways.composed", decision=decision, verdicts={t.id: t.verdict for t in tries},
                 why={t.id: t.why for t in tries}, change=way["change"] if way else None)
        return decision, way, got["lesson"] if helped else None

    # -- 4. choose -------------------------------------------------------------------------------------------------
    def _choose(self, task: str, first: Try, tries: list[Try], decision: str, ctx: "Ctx") -> tuple[Try | None, str]:
        """The answer to give, and why. The first one stands when nothing helped, unless a person rejected it or it
        never came; otherwise the answers of the tries that helped are compared with it blind."""
        if decision == "keep" and not first.out:
            return first, "nothing clearly helped"
        good = [t for t in tries if t.verdict in ("helped", "merged")]
        pool = [t for t in (first, *(good if decision in ("adopt", "merge") else tries)) if not t.out]
        if not pool:
            pool = [t for t in tries if not t.out]
        states = {t.id: (t.checklist or {}).get("status") for t in pool}
        if "passed" in states.values():  # a must the result lost is no matter of taste
            pool = [t for t in pool if states[t.id] != "failed"]
        kept: dict[str, Try] = {}
        for t in pool:
            kept.setdefault(" ".join(as_text(t.output).split()), t)
        pool = list(kept.values())
        if not pool:
            return None, "no way gave an answer"
        if len(pool) == 1:
            return pool[0], "the only answer left"
        # under letters in an order drawn from the runs' ids: nothing says which came first or what was changed
        order = sorted(pool, key=lambda t: short_hash(f"{ctx.run_id}:{t.run_id}", 16))
        letters = {chr(ord("A") + i): t for i, t in enumerate(order)}

        def read(data: dict[str, Any]) -> tuple[tuple[Try, str] | None, list[str]]:
            pick = str(data.get("choice") or "").strip().upper()
            if pick not in letters:
                return None, [f"\"choice\" must be one of {', '.join(letters)}"]
            return (letters[pick], clip(str(data.get("why") or ""), 600)), []

        room = 2 * ctx.context_tokens() // len(order)
        shown = "\n\n".join(self._blind(x, t, room) for x, t in letters.items())
        got = self._ask("ways.choose", prompts.ways_choose(task, shown, letters, likes=prompts.person_preferences(
            ctx.wishes)), read, ctx)
        if got is None:  # nobody compared them: the first answer if there is one, else the last way made
            pick = first if first in pool else pool[-1]
            ctx.emit("ways.chosen", id=pick.id, blind=False, of=len(pool))
            return pick, "the answers could not be compared"
        ctx.emit("ways.chosen", id=got[0].id, blind=True, of=len(pool), letters={x: t.id for x, t in letters.items()})
        return got

    def _finish(self, task: str, base: dict[str, Any], first: Try, tries: list[Try], chosen: Try | None, why: str,
                decision: str, lesson: dict[str, Any] | None, ctx: "Ctx") -> "Result":
        from ..agent.recursive import Result

        e = self.engine
        changed = chosen is not None and chosen is not first
        done: dict[str, Any] = {
            "base": base["id"], "decision": decision, "changed": changed, "why": why,
            "chosen": chosen.id if chosen else None, "run": chosen.run_id if chosen else None,
            "change": chosen.way.get("change") if changed else None,  # type: ignore[union-attr]
            "tries": [{"id": t.id, "run": t.run_id, "change": t.way.get("change"), "verdict": t.verdict, "why": t.why,
                       "out": clip(t.out, 300), "score": t.score} for t in tries]}
        if changed:
            done["settings"] = dict(chosen.way.get("settings") or {})  # type: ignore[union-attr]
            # the lesson of a change that made this answer: one another try showed is not what the person will rate
            shown = set((lesson or {}).get("seen") or ()) & chosen.ids()  # type: ignore[union-attr]
            done["lesson"] = lesson if shown or chosen.id == TOGETHER else None  # type: ignore[union-attr]
        ctx.emit("ways.done", **done)
        task_type = base.get("task_type") or "general"
        if chosen is None:
            return Result(ctx.run_id, "failed", task_type=task_type, mode="ways",
                          error=f"no other way gave an answer ({clip(tries[-1].out, 200)})" if tries
                          else "nothing in the run's record says what to do differently")
        realized = e.runs.graph(chosen.run_id)
        if realized:  # the run's own graph is that of the answer it gives: a lesson, a skill and a trace read it
            e.runs.save_graph(ctx.run_id, realized)
        if chosen.mode:
            ctx.emit("solve.mode", mode=chosen.mode)
        judged = e.checker.of_run(chosen.run_id)
        if judged:  # and its verdict: the checklist, redo and the next search start from it
            e.checker.save(ctx.run_id, Checklist.coerce(judged["checklist"]), judged["summary"])
        for rid in self._tree(chosen.run_id):  # content that addressed the agent there: nothing is learned from it
            for ev in e.events.of_run(rid, ("integrity.suspect",)):
                ctx.emit("integrity.suspect", source=ev["data"].get("source"), findings=ev["data"].get("findings"))
        result = Result(ctx.run_id, "ok", chosen.output, chosen.score, task_type, None, chosen.mode, "", chosen.issues,
                        checklist=chosen.checklist)
        if changed:
            e.cases.add(ctx.run_id, task, task_type, score=chosen.score, outcome="ok" if result.passed else "failed",
                        summary=f"done again in another way: {done['change']}")
            if e.workspace.config.get("memory", {}).get("episodes", True):
                e.remember_episode(task, result)
        return result

    # == what a comparison reads ===================================================================================
    def _first(self, base: dict[str, Any]) -> Try:
        """The run that did the task, as a try: with what a person said of it."""
        e = self.engine
        got = e.checker.of_run(base["id"])
        modes = e.events.of_run(base["id"], ("solve.mode",))
        t = Try(BEFORE, base["id"], output=base.get("output"), score=base.get("score"),
                mode=str(modes[-1]["data"].get("mode") or "") if modes else "",
                checklist=dict(got["summary"]) if got else None,
                out=self._undelivered(base["status"], base.get("output"), base.get("error")))
        rated = [float(fb["rating"]) for fb in e.feedbacks.of_run(base["id"]) if fb["rating"] is not None]
        if not t.out and rated and rated[-1] < 0.5:
            t.out = "a person rejected it"
        if got:
            t.issues = [render_check(got["summary"])]
        t.steps = self._steps(t)
        return t

    def _said(self, run_id: str) -> str:
        """What a person said about the first answer: the last verdict with words in it."""
        for fb in reversed(self.engine.feedbacks.of_run(run_id)):
            if fb["comment"] or fb["correction"]:
                return feedback_text({"reward": float(fb["rating"] if fb["rating"] is not None else 0.5),
                                      "comment": fb["comment"], "correction": fb["correction"]})
        return ""

    def _steps(self, t: Try) -> list[dict[str, str]]:
        """The steps a run took, its sub-runs' after the step that made them, numbered by the try's letter: the ids a
        change has to cite."""
        from ..agent.recursive import step_line

        e = self.engine
        out: list[dict[str, str]] = []

        def walk(rid: str, seen: frozenset[str]) -> None:
            realized = e.runs.graph(rid) or {}
            graph = SkillGraph.from_dict(realized.get("graph") or {})
            states, spawned = realized.get("states") or {}, _children_by_op(e, rid)
            for op in graph.ops:
                state = states.get(op.id) or {}
                if state.get("status") not in ("done", "failed"):
                    continue
                last = op.id == graph.output and rid == t.run_id
                said = "(the answer, below)" if last and state["status"] == "done" else as_text(
                    state.get("output") if state["status"] == "done" else f"FAILED: {state.get('error')}")
                out.append({"id": f"{MARKS[t.id]}{len(out) + 1}", "what": step_line(op).partition(" ")[2],
                            "said": said.strip()})
                for child in spawned.get(op.id, []):
                    if child not in seen:
                        walk(child, seen | {child})

        walk(t.run_id, frozenset({t.run_id}))
        if not out:  # it failed before it kept a step: the run as a whole is what a change can cite
            out.append({"id": f"{MARKS[t.id]}1", "what": "the whole run",
                        "said": "(the answer, below)" if not t.out else t.out})
        return out

    def _record(self, t: Try, room: int) -> str:
        """A run as a comparison reads it: what was changed, its steps with what they returned, and its answer."""
        head = {BEFORE: "# The first run (as the agent usually works)",
                TOGETHER: "# The run with the changes together"}.get(t.id, f"# The try “{t.id}”")
        parts = [head]
        if t.way:
            sets = ", ".join(f"{k} = {v}" for k, v in (t.way.get("settings") or {}).items())
            parts.append(f"What was changed: {t.way['change']}\n{t.way['instructions']}" + (f"\nSettings: {sets}"
                                                                                            if sets else ""))
        answer = head_tail(as_text(t.output).strip(), min(ANSWER, room // 3))
        parts.append("## Steps, with what they returned\n" + (self._lines(t, room - len(answer)) or "(none)"))
        parts.append("## Its answer\n" + (answer or "(none)") + (f"\n\n(Not usable: {t.out})" if t.out else ""))
        if t.issues:
            parts.append("## What its check found\n" + "\n".join(f"- {clip(str(i), 400)}" for i in t.issues[:6]))
        return "\n\n".join(parts)

    @staticmethod
    def _lines(t: Try, room: int, *, ids: bool = True) -> str:
        steps = t.steps[:MOST_STEPS]
        heads = [f"{s['id'] if ids else '-'} {s['what']} → " for s in steps]
        each = share([len(s["said"]) for s in steps], room - sum(len(h) + 40 for h in heads))
        lines = [h + head_tail(s["said"], max(200, each)) for h, s in zip(heads, steps)]
        if len(t.steps) > len(steps):
            lines.append(f"({len(t.steps) - len(steps)} more steps not shown)")
        return "\n".join(lines)

    def _blind(self, letter: str, t: Try, room: int) -> str:
        """An answer under its letter with what its sources returned: nothing on which run it is or what it changed."""
        answer = head_tail(as_text(t.output).strip(), min(ANSWER, room // 2))
        read = Try(t.id, t.run_id, steps=[s for s in t.steps if s["said"] != "(the answer, below)"])
        return (f"# Answer {letter}\n{answer}\n\n## What its sources returned\n"
                + (self._lines(read, room - len(answer), ids=False) or "(it read nothing)"))

    # == helpers ===================================================================================================
    def _ask(self, purpose: str, made: tuple[str, str], read: Callable[[dict[str, Any]], tuple[Any, list[str]]],
             ctx: "Ctx") -> Any:
        """A model's JSON as ``read`` takes it: asked once more with what was wrong, then taken with what was right in
        it. None when no answer came: the search goes on without it."""
        system, user = made
        out, problems = None, ["no answer"]
        for n in range(2):
            again = "" if not n else ("\n\nYour previous answer could not be used as it was:\n"
                                      + "\n".join(f"- {p}" for p in problems) + "\nReturn the whole JSON again.")
            try:
                data = ctx.ask_json(purpose, system, user + again)
                if not isinstance(data, dict):
                    raise ValueError("the answer must be a JSON object")
                out, problems = read(data)
            except BudgetExceeded as exc:
                self._stopped(ctx)
                ctx.emit("ways.unanswered", purpose=purpose, error=str(exc))
                return out
            except ModelError as exc:
                ctx.emit("ways.unanswered", purpose=purpose, error=clip(str(exc), 300))
                return out
            except ValueError as exc:
                problems = [clip(str(exc), 300)]
            if not problems:
                return out
        ctx.emit("ways.unanswered", purpose=purpose, error=clip("; ".join(problems), 300))
        return out

    def _before(self, runs: list[str]) -> list[str]:
        """The runs whose task a try does afresh: the one it is compared with, and those that one had come from."""
        out = [str(r) for r in runs]
        for rid in out:
            earlier = str((self.report(rid) or {}).get("base") or "")
            if earlier and earlier not in out:
                out.append(earlier)
        return out

    @staticmethod
    def _stopped(ctx: "Ctx") -> None:
        """A person's stop ends the search; a budget used up only ends what is still to do."""
        if ctx.budget.cancelled:
            raise BudgetExceeded(ctx.budget.cancelled)

    @staticmethod
    def _language(task: str, ctx: "Ctx") -> str:
        """The language of the sentences a person reads (each ``change``)."""
        request = str(ctx.harness.get("_request") or task)
        return ("Every \"change\" is a sentence for the person. "
                + prompts.person_language(request, ctx.harness.get("_earlier") or ())
                + " The keys of the JSON, the ids and the words to choose from stay as they are given above.")

    def _risk(self, name: str) -> str:
        tool = self.engine.tools.get(name)
        return str(tool.risk) if tool is not None else "unknown"

    def _tree(self, run_id: str) -> list[str]:
        """A run and all its sub-runs."""
        out, stack = [run_id], [run_id]
        while stack:
            for child in self.engine.runs.children(stack.pop()):
                if child["id"] not in out:
                    out.append(child["id"])
                    stack.append(child["id"])
        return out
