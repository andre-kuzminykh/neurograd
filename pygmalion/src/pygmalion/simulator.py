"""The persona simulator: how a persona, as of a date, would judge results and get through an app.

``PersonaSimulator`` is Pygmalion's Simulator (the plug-in protocol of the family's ``contracts/README.md``):

* ``predict(persona, as_of, candidates)`` gives, per candidate, a probability that the persona would take it,
  with the reasons — or an abstention with why, when nothing the persona has lived through or said by that
  date bears on the candidate. It abstains rather than guess.
* ``simulate(persona, as_of, app)`` walks an app's steps and returns, per step, the memories it calls up, a
  think-aloud line and an ease estimate on the Single Ease Question's 1–7 scale, plus a report.
* ``persona_prompt(persona, as_of, ...)`` gives the persona-time prompt (``prompt.py``): the persona as of the
  date, for a model to reason about or to speak as. It is not part of the family's Simulator protocol; a host
  calls it on the plug-in itself.

**This is a deterministic reference simulator for wiring and tests, not a validated model of a person.** Its
verdicts come from a transparent heuristic — the words a candidate shares with the persona's stated
preferences and with remembered events that felt good or bad — so every number can be traced to its causes.
It has not been calibrated against anyone's real choices. Even far richer simulators track a population's
averages much better than an individual (arXiv 2611.27449), and a prompted twin can do worse than ignoring the
person altogether (arXiv 2612.03130); a twin worth trusting is learned from real choices, conditioned on the
person's own, and measured against their retest agreement. Use these predictions to order candidates and find
questions to ask, never as a person's verdict.

In Neuronium every prediction is journaled with ``origin: simulated``: it can order candidates, it cannot
overrule a failed mandatory checklist item, and it never trains anything.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from ._text import clip, mentions
from .persona import Persona, load_personas
from .prompt import persona_time_prompt
from .retrieval import NAMESPACE, Index
from .selfhood import Embedder, Selfhood

SEQ_PRIOR = 5  # the ease given to a step nothing informs: a neutral prior, not a measurement
PREFERENCE_WEIGHT = 1.5  # log-odds per stated preference that a candidate touches
MEMORY_WEIGHT = 1.0  # log-odds per remembered experience, times its valence, salience and recency
NOTE = "deterministic reference heuristic over stated preferences and recalled memories; not a validated model " \
       "of a person"

_POSITIVE = frozenset(("like likes liked love loves loved prefer prefers preferred want wants enjoy enjoys trust "
                       "trusts yes good positive + нравится нравятся люблю любит хочу хочет предпочитаю "
                       "предпочитает доверяю доверяет да хорошо").split())
_NEGATIVE = frozenset(("dislike dislikes disliked hate hates hated avoid avoids avoided distrust distrusts no "
                       "never bad negative - ненавижу ненавидит избегаю избегает нет плохо никогда").split())
_NEGATIONS = frozenset("not don't doesn't didn't never не никогда".split())


def polarity(value: Any) -> float | None:
    """Which way a stated preference leans, in [-1, 1], or ``None`` when it has no direction.

    ``true``/``false``; a number (clamped, 0 has no direction); or a word such as "likes", "dislikes",
    "avoids", "нравится" — with a leading "not"/"не" turning it round. Any other value ("formal", "blue") is a
    statement without a direction: it is kept and shown, but cannot move a prediction."""
    if isinstance(value, bool):
        return 1.0 if value else -1.0
    if isinstance(value, (int, float)):
        lean = float(value)
        return None if math.isnan(lean) or lean == 0 else max(-1.0, min(1.0, lean))
    if not isinstance(value, str):
        return None
    words = value.lower().replace("’", "'").split()
    if not words:
        return None
    if words[0] in _NEGATIONS and len(words) > 1:
        inner = polarity(" ".join(words[1:]))
        return -inner if inner is not None else None
    if words[0] in _POSITIVE:
        return 1.0
    if words[0] in _NEGATIVE:
        return -1.0
    return None


class PersonaSimulator:
    """Pygmalion's Simulator over a set of personas: a dict (id → persona dict or ``Persona``), the file format as
    a dict, or the path of a JSON file in Pygmalion's format. A relative path is read from the current directory.

    ``k`` bounds working memory: at most that many memories are recalled per candidate or step (5). A memory
    counts as evidence only when its lexical relevance is at least ``min_relevance`` (0.1). ``embedder`` (any
    object with ``embed(texts)``) is used by the persona-time prompt's search, and so is ``retriever``, a host's
    search (the family's Retriever: Neuronium passes its own when it loads the plug-in): the personas' records are
    indexed there under ``namespace`` when the simulator is built. Predictions stay lexical, so that every reason
    can be traced to the words that caused it.

    A deterministic reference simulator for wiring and tests, not a validated model of a person."""

    name = "pygmalion"

    def __init__(self, personas: Mapping[str, Any] | Iterable[Any] | str | Path, *, k: int = 5,
                 min_relevance: float = 0.1, root: str | Path | None = None,
                 embedder: Embedder | None = None, retriever: Any = None, namespace: str = NAMESPACE) -> None:
        """``personas``: a file, the file format as a dict, or personas by id. ``root``: where a relative file
        path is found (a host passes its project folder; by default, the current directory)."""
        if int(k) < 1:
            raise ValueError("k must be at least 1")
        if not 0.0 <= float(min_relevance) <= 1.0:
            raise ValueError("min_relevance must be within [0, 1]")
        if root is not None and isinstance(personas, (str, Path)) and not Path(personas).is_absolute():
            personas = Path(root) / personas
        self.personas = load_personas(personas)
        self.k = int(k)
        self.min_relevance = float(min_relevance)
        self.embedder = embedder
        self.index = Index(retriever, namespace) if retriever is not None else None
        if self.index is not None:
            for p in self.personas.values():  # the host's passages follow the file: none left of a removed record
                self.index.forget(p.id)
                self.index.add(p, p.events)
        self._selves: dict[str, Selfhood] = {}

    def persona(self, persona_id: str) -> Persona:
        try:
            return self.personas[str(persona_id)]
        except KeyError:
            known = ", ".join(sorted(self.personas)) or "none"
            raise KeyError(f"no persona {persona_id!r}; known: {known}") from None

    def selfhood(self, persona_id: str) -> Selfhood:
        """The persona's Self, with this simulator's embedder; built once per persona."""
        if persona_id not in self._selves:
            self._selves[persona_id] = Selfhood(self.persona(persona_id), self.embedder, retriever=self.index)
        return self._selves[persona_id]

    # -- the persona-time prompt ------------------------------------------------------------------------------
    def persona_prompt(self, persona: str, as_of: str, **options: Any) -> dict[str, Any]:
        """The persona-time prompt of ``persona`` as of ``as_of``; ``options`` are those of
        ``persona_time_prompt`` (``query``, ``mode``, ``lang``, ``k_epoch`` …)."""
        return persona_time_prompt(self.persona(persona), as_of, selfhood=self.selfhood(persona), **options)

    # -- predict ----------------------------------------------------------------------------------------------
    def predict(self, persona: str, as_of: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Per candidate ``{"id", "p", "reasons"}`` — or ``{"id", "abstain": True, "why"}`` when the persona has
        nothing relevant as of the date. A candidate's ``run_id``, if it has one, is passed through, so the host
        can journal the prediction against that run.

        p = the logistic of the summed evidence: each stated preference the candidate touches adds
        ±``PREFERENCE_WEIGHT``; each relevant memory that felt good or bad adds ``MEMORY_WEIGHT`` × valence ×
        salience × recency. With no evidence there is no p."""
        p = self.persona(persona)
        moment = p.moment(as_of)
        prefs = p.preferences(moment)
        out = []
        for i, c in enumerate(candidates):
            cid = str(c.get("id") if c.get("id") is not None else f"candidate_{i}")
            text = _candidate_text(c)
            score, reasons, neutral = self._evidence(p, moment, prefs, text)
            if not text:
                verdict: dict[str, Any] = {"id": cid, "abstain": True, "why": "the candidate has no text to judge"}
            elif not reasons:
                why = (f"as of {as_of}, nothing persona {p.id} has lived through or said bears on it"
                       + (f"; {neutral} related memory(ies) felt neither good nor bad" if neutral else ""))
                verdict = {"id": cid, "abstain": True, "why": why}
            else:
                verdict = {"id": cid, "p": round(1.0 / (1.0 + math.exp(-score)), 4), "reasons": reasons}
            if c.get("run_id"):
                verdict["run_id"] = c["run_id"]
            out.append(verdict)
        return out

    def _evidence(self, p: Persona, moment: Any, prefs: dict[str, dict[str, Any]],
                  text: str) -> tuple[float, list[str], int]:
        """The summed evidence (log-odds), the reasons behind it, and how many related memories were neutral."""
        if not text:
            return 0.0, [], 0
        score, reasons = 0.0, []
        for lean, info in _touched(prefs, text):
            score += PREFERENCE_WEIGHT * lean
            reasons.append(f"{'likes' if lean > 0 else 'dislikes'} {info['topic']} (said so on {info['since']})")
        neutral = 0
        for m in self._memories(p, moment, text):
            if not m["valence"]:
                neutral += 1
                continue
            score += MEMORY_WEIGHT * m["valence"] * m["salience"] * m["recency"]
            feeling = "a good" if m["valence"] > 0 else "a bad"
            reasons.append(f"remembers {feeling} experience ({m['kind']}, {m['when']}): {clip(m['text'], 120)}")
        return score, reasons, neutral

    def _memories(self, p: Persona, moment: Any, text: str) -> list[dict[str, Any]]:
        return [m for m in p.recall(moment, text, self.k) if m["relevance"] >= self.min_relevance]

    # -- simulate ---------------------------------------------------------------------------------------------
    def simulate(self, persona: str, as_of: str, app: dict[str, Any]) -> dict[str, Any]:
        """Walk ``app`` (``{"name", "steps": [{"id", "text"}]}``) as the persona as of ``as_of``.

        Per step: the memories the step calls up, the stated preferences it touches, a think-aloud line, and an
        ease estimate on the 1–7 Single Ease Question scale with what it rests on (``basis``). The estimate starts
        from a neutral prior (``SEQ_PRIOR``); it gains a point when the persona has done something like it that did
        not go badly, moves with how those experiences felt (two points at most either way) and with the stated
        preferences the step touches (one point at most). A step nothing informs keeps the prior and says so.
        The Big Five as of the date is reported, not used: no validated mapping from traits to ease is encoded."""
        p = self.persona(persona)
        moment = p.moment(as_of)
        prefs = p.preferences(moment)
        trace = [self._step(p, moment, prefs, step) for step in _steps(app)]
        seqs = [t["seq"] for t in trace]
        lowest = min(seqs) if seqs else None
        report = {"persona": p.id, "as_of": as_of, "app": app.get("name"), "age": round(p.age(moment), 1),
                  "stage": p.stage(moment), "epoch": (p.epoch(moment) or {}).get("number"), "big5": p.big5(moment),
                  "steps": len(trace),
                  "mean_seq": round(sum(seqs) / len(seqs), 2) if seqs else None,
                  "hardest": [t["step"] for t in trace if t["seq"] == lowest] if seqs else [],
                  "informed_steps": sum(1 for t in trace if t["basis"] != "prior only"),
                  "seq_prior": SEQ_PRIOR, "simulator": NOTE}
        return {"trace": trace, "report": report}

    def _step(self, p: Persona, moment: Any, prefs: dict[str, dict[str, Any]],
              step: dict[str, Any]) -> dict[str, Any]:
        text = str(step["text"])
        memories = self._memories(p, moment, text)
        touched = _touched(prefs, text)
        familiar = 1.0 if any(m["valence"] >= 0 for m in memories) else 0.0  # a bad memory makes nothing easier
        felt = max(-2.0, min(2.0, sum(m["valence"] * m["salience"] * m["recency"] for m in memories)))
        leaning = max(-1.0, min(1.0, sum(lean for lean, _ in touched)))
        raw = SEQ_PRIOR + familiar + felt + leaning
        seq = int(min(7, max(1, math.floor(raw + 0.5))))
        basis = (" and ".join(b for b, used in (("memories", memories), ("preferences", touched)) if used)
                 or "prior only")
        return {"step": str(step["id"]), "text": text, "memories": memories,
                "preferences": [{"topic": info["topic"], "value": info["value"], "since": info["since"]}
                                for _, info in touched],
                "think_aloud": _think_aloud(text, memories, touched), "seq": seq, "basis": basis}


def _touched(prefs: dict[str, dict[str, Any]], text: str) -> list[tuple[float, dict[str, Any]]]:
    """The stated preferences with a direction whose topic the text speaks of, with their lean."""
    out = []
    for info in prefs.values():
        lean = polarity(info["value"])
        if lean is not None and mentions(text, info["topic"]):
            out.append((lean, info))
    return out


def _think_aloud(text: str, memories: list[dict[str, Any]], touched: list[tuple[float, dict[str, Any]]]) -> str:
    """One first-person line from a template: what the step reminds the persona of, or what they prefer."""
    head = clip(text, 60)
    if memories:
        m = memories[0]
        feeling = " It went badly then." if m["valence"] < 0 else " That went well." if m["valence"] > 0 else ""
        return f"{head} — this reminds me of {m['kind']} ({m['when']}): {clip(m['text'], 80)}.{feeling}"
    if touched:
        lean, info = touched[0]
        return f"{head} — I {'like' if lean > 0 else 'do not like'} {info['topic']}."
    return f"{head} — nothing I have done before looks like this; I would go slowly."


def _candidate_text(c: Mapping[str, Any]) -> str:
    return " ".join(str(c[k]) for k in ("title", "text", "output", "description") if c.get(k)).strip()


def _steps(app: Any) -> list[dict[str, Any]]:
    if not isinstance(app, Mapping) or not isinstance(app.get("steps"), list):
        raise ValueError('an app is {"name": ..., "steps": [{"id": ..., "text": ...}, ...]}')
    for step in app["steps"]:
        if not isinstance(step, Mapping) or step.get("id") is None or not str(step.get("text") or "").strip():
            raise ValueError(f"every step needs an id and a text, not {step!r}")
    return list(app["steps"])
