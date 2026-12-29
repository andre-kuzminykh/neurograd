"""The REASONING graph inside one ``llm`` operation: thoughts are nodes, operations on thoughts are edges.

Strategies (pick per operation, or let the self-harness pick per task type):

* ``direct`` — one call;
* ``cot``    — one call that reasons step by step, answer after ``ANSWER:``;
* ``sc``     — self-consistency: k independent samples, majority answer, merge when there is none;
* ``tot``    — tree of thoughts: expand k next steps, score them, keep a beam, two levels deep;
* ``got``    — graph of thoughts: k candidates → score → aggregate the best → critique → refine;
* ``heavy``  — k parallel trajectories, then a deliberate merge instead of a vote (HeavySkill).

Every non-trivial strategy stores its thought graph with the run, so a person (or the learner) can see how
an answer was reached, not just what it was. Offline, every strategy is ``direct``: no fake deliberation. And so it
is with a model whose provider declines to have it write out its reasoning: it is asked for the answer alone from
then on.
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable

from .. import prompts
from ..models.base import Declined, Image
from ..util import clip

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

STRATEGIES = ("direct", "cot", "sc", "tot", "got", "heavy")
_ANSWER = re.compile(r"ANSWER\s*:\s*", re.I)
SHOWN = 40  # thoughts of one step whose shape its event tells


def answer_of(text: str) -> str:
    """The part after the last ``ANSWER:`` marker, or the whole text."""
    parts = _ANSWER.split(text or "")
    return (parts[-1] if len(parts) > 1 else text or "").strip()


class ThoughtGraph:
    def __init__(self, strategy: str, problem: str) -> None:
        self.strategy = strategy
        self.problem = problem
        self.nodes: list[dict[str, Any]] = []
        self.answer = ""

    def add(self, kind: str, text: str, parents: tuple[str, ...] | list[str] = (), score: float | None = None) -> str:
        tid = f"t{len(self.nodes) + 1}"
        self.nodes.append({"id": tid, "kind": kind, "text": clip(text, 6000), "parents": list(parents),
                           "score": score})
        return tid

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "problem": clip(self.problem, 2000), "nodes": self.nodes,
                "answer": clip(self.answer, 6000)}

    def shape(self) -> list[dict[str, Any]]:
        """The thoughts as their event tells them: what each is, what it came from, its score, its first words."""
        return [{"id": n["id"], "kind": n["kind"], "parents": n["parents"], "text": clip(" ".join(n["text"].split()), 160),
                 **({} if n["score"] is None else {"score": n["score"]})} for n in self.nodes[:SHOWN]]

    def mermaid(self) -> str:
        lines = ["graph TD"]
        for n in self.nodes:
            label = f"{n['kind']}{'' if n['score'] is None else ' ' + str(n['score'])}: {clip(n['text'], 50)}"
            lines.append(f'  {n["id"]}["{label.replace(chr(34), chr(39))}"]')
            for p in n["parents"]:
                lines.append(f"  {p} --> {n['id']}")
        return "\n".join(lines)


class Reasoner:
    def __init__(self) -> None:
        self.declined: set[str] = set()  # models that are not asked for their reasoning again

    def solve(self, problem: str, ctx: "Ctx", strategy: str = "cot", k: int = 3, *, system: str | None = None,
              images: list[Image] | None = None) -> tuple[str, dict[str, Any]]:
        """``images``: the pictures the problem is about; it is answered in one call then, which is shown them."""
        strategy = "direct" if images else strategy if strategy in STRATEGIES else "cot"
        model = ctx.engine.router.for_purpose("thought." + strategy, ctx.preset).name
        if ctx.offline("thought.direct") or model in self.declined:
            strategy = "direct"
        k = max(1, min(int(k or 3), 8))
        g = ThoughtGraph(strategy, problem)
        try:
            answer = self._direct(problem, ctx, g, k, system, images) if images else \
                getattr(self, "_" + strategy)(problem, ctx, g, k, system)
        except Declined as exc:
            if strategy == "direct":
                raise
            # every other strategy has the model write out how it reasons, which its provider will not have: the
            # answer alone is what the step needs (Regression: the step failed, and with it the task)
            self.declined.add(model)
            ctx.emit("thought.declined", strategy=strategy, model=model, error=clip(str(exc), 300))
            strategy = "direct"
            g = ThoughtGraph(strategy, problem)
            answer = self._direct(problem, ctx, g, k, system)
        g.answer = answer
        if strategy != "direct":
            ctx.engine.runs.save_thoughts(ctx.run_id, ctx.node, g.to_dict())
        ctx.emit("thought.done", strategy=strategy, thoughts=len(g.nodes), shape=g.shape())
        return answer, g.to_dict()

    # -- strategies -----------------------------------------------------------------------------------------
    def _direct(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None,
                images: list[Image] | None = None) -> str:
        text = ctx.text("thought.direct", system, problem, **({"images": images} if images else {}))
        g.add("answer", text)
        return text.strip()

    def _cot(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None) -> str:
        text = ctx.text("thought.cot", system, prompts.cot(problem))
        tid = g.add("chain", text)
        ans = answer_of(text)
        g.add("answer", ans, [tid])
        return ans

    def _samples(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None) -> list[tuple[str, str]]:
        def one(i: int) -> str:
            return ctx.text("thought.generate", system, prompts.thought_generate(problem, i + 1, k), temperature=0.7)
        texts = _parallel([lambda i=i: one(i) for i in range(k)])
        return [(g.add("sample", t), t) for t in texts]

    def _sc(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None) -> str:
        samples = self._samples(problem, ctx, g, k, system)
        answers = [(tid, answer_of(t)) for tid, t in samples]
        votes = Counter(_normal(a) for _, a in answers)
        best, count = votes.most_common(1)[0] if votes else ("", 0)
        if count >= 2 and best:
            winner = next(a for _, a in answers if _normal(a) == best)
            g.add("vote", f"{count}/{len(answers)} agree", [tid for tid, a in answers if _normal(a) == best])
            return winner
        return self._merge(problem, ctx, g, samples, system)

    def _heavy(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None) -> str:
        return self._merge(problem, ctx, g, self._samples(problem, ctx, g, k, system), system)

    def _merge(self, problem: str, ctx: "Ctx", g: ThoughtGraph, samples: list[tuple[str, str]],
               system: str | None) -> str:
        listed = "\n\n".join(f"Candidate {i + 1}:\n{clip(t, 3000)}" for i, (_, t) in enumerate(samples))
        text = ctx.text("thought.aggregate", system, prompts.thought_aggregate(problem, listed))
        g.add("merge", text, [tid for tid, _ in samples])
        return answer_of(text)

    def _score(self, problem: str, ctx: "Ctx", candidate: str) -> float:
        try:
            data = ctx.ask_json("thought.score", None, prompts.thought_score(problem, clip(candidate, 4000)))
            return max(0.0, min(10.0, float(data.get("score", 0))))
        except (ValueError, TypeError, AttributeError):
            return 0.0

    def _got(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None) -> str:
        samples = self._samples(problem, ctx, g, k, system)
        scores = _parallel([lambda t=t: self._score(problem, ctx, t) for _, t in samples])
        for (tid, _), s in zip(samples, scores):
            next(n for n in g.nodes if n["id"] == tid)["score"] = s
        ranked = [x for _, x in sorted(zip(scores, samples), key=lambda p: -p[0])]
        top = ranked[: max(1, min(3, len(ranked)))]
        if len(top) > 1:
            listed = "\n\n".join(f"Candidate {i + 1}:\n{clip(t, 3000)}" for i, (_, t) in enumerate(top))
            merged = ctx.text("thought.aggregate", system, prompts.thought_aggregate(problem, listed))
            mid = g.add("aggregate", merged, [tid for tid, _ in top])
        else:
            mid, merged = top[0]
        solution = answer_of(merged)
        critique = ctx.text("thought.critique", None, prompts.thought_critique(problem, solution))
        cid = g.add("critique", critique, [mid])
        if "NO ISSUES" in critique.upper():
            return solution
        refined = ctx.text("thought.refine", system, prompts.thought_refine(problem, solution, critique))
        g.add("refine", refined, [mid, cid])
        return answer_of(refined)

    def _tot(self, problem: str, ctx: "Ctx", g: ThoughtGraph, k: int, system: str | None, depth: int = 2,
             beam: int = 2) -> str:
        frontier: list[tuple[str | None, str]] = [(None, "")]
        for _ in range(depth):
            candidates: list[tuple[str, str]] = []
            for parent, path in frontier:
                try:
                    data = ctx.ask_json("thought.expand", system, prompts.thought_expand(problem, path, k))
                    steps = [str(s) for s in (data.get("steps") or []) if str(s).strip()][:k]
                except (ValueError, AttributeError):
                    steps = []
                for step in steps:
                    tid = g.add("step", step, [parent] if parent else [])
                    candidates.append((tid, f"{path}\n- {step}".strip()))
            if not candidates:
                break
            scores = _parallel([lambda c=c: self._score(problem, ctx, c[1]) for c in candidates])
            for (tid, _), s in zip(candidates, scores):
                next(n for n in g.nodes if n["id"] == tid)["score"] = s
            ranked = [c for _, c in sorted(zip(scores, candidates), key=lambda p: -p[0])]
            frontier = [(tid, path) for tid, path in ranked[:beam]]
        best_parent, best_path = frontier[0]
        text = ctx.text("thought.final", system, prompts.thought_final(problem, best_path or "(no steps)"))
        g.add("answer", text, [best_parent] if best_parent else [])
        return answer_of(text)


def _normal(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(" .")


def _parallel(fns: list[Callable[[], Any]]) -> list[Any]:
    if len(fns) <= 1:
        return [f() for f in fns]
    with ThreadPoolExecutor(max_workers=len(fns)) as pool:
        return [f.result() for f in [pool.submit(fn) for fn in fns]]
