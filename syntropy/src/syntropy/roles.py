"""The three Work Models, and which of a host's model calls each one serves.

Neuronium builds **Work Graphs**: a business process as a graph of model and code calls, each call made for a
*purpose* (``plan``, ``answer``, ``guard``, ``checklist`` …) by a *role* (planner, worker, critic …). Syntropy
trains **Work Models** for those calls, one per kind of work:

* **cortex** thinks. It plans a graph, re-plans it after a failure, repairs a broken step, and works a problem out
  step by step before it answers. A reasoning model: its examples keep the reasoning next to the answer.
* **reflex** acts. It carries out the steps: tool calls with the right arguments, the agent loop's turns, the
  answer a step returns. Fast, without reasoning, and exact about its tools' formats.
* **instinct** decides. A yes or a no on a checklist item, an action allowed or held, one option of several, a
  route. Small and fast; its answer is a label from a closed set, then one line why.

The map below copies the purposes of Neuronium's ``models/router.py`` (copying is allowed, importing is not), so
that a trajectory exported by the host can be split by Work Model without loading the host. The learner's calls
(``gradient``, ``update``, ``reflect``, ``distill``, ``diagnose``) belong to no Work Model: they improve the
system, and a model trained on them would be trained to grade its own lessons.

**instinct and the yardstick.** The host's checks before an action and its checklists are its yardstick, and
Neuronium's gate refuses any artifact aimed at the critic's purposes from its manifest alone. So a trained
instinct cannot be put into service through the gate today: it needs a gate of its own, which measures its
agreement with people's held-out verdicts and never lets it judge itself. Syntropy builds its data and its
recipe; serving it is the host's decision, and the README says what is missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ROLES = ("cortex", "reflex", "instinct")


@dataclass(frozen=True)
class WorkModel:
    name: str
    does: str
    purposes: tuple[str, ...]          # the host's purposes it serves (a purpose's first part counts: plan.x → plan)
    host_roles: tuple[str, ...]        # the host's roles those purposes belong to
    reasoning: bool                    # whether its examples and its serving keep a reasoning trace
    methods: tuple[str, ...]           # the training methods its data supports, in the order they are run
    answer: str                        # the shape of its answer
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "does": self.does, "purposes": list(self.purposes),
                "host_roles": list(self.host_roles), "reasoning": self.reasoning, "methods": list(self.methods),
                "answer": self.answer, "notes": list(self.notes)}


WORK_MODELS: dict[str, WorkModel] = {
    "cortex": WorkModel(
        "cortex", "thinks: plans a work graph, re-plans and repairs it, works a problem out before answering",
        purposes=("plan", "replan", "repair"), host_roles=("planner",), reasoning=True,
        methods=("sft", "grpo"), answer="a reasoning trace, then the plan or the answer"),
    "reflex": WorkModel(
        "reflex", "acts: carries out the steps, calls tools with the right arguments, returns a step's answer",
        purposes=("answer", "direct", "agent", "writer", "extract", "compact"),
        host_roles=("worker", "extractor", "summarizer"), reasoning=False,
        methods=("sft", "dpo", "kto", "grpo"), answer="tool calls, or the answer itself"),
    "instinct": WorkModel(
        "instinct", "decides: a checklist item's yes or no, an action allowed or held, one option of several",
        purposes=("guard", "checklist", "verify"), host_roles=("critic",), reasoning=False,
        methods=("sft", "kto"), answer="one label from a closed set on the first line, then one line why",
        notes=("serves the host's yardstick: admitted only by agreement with people's held-out verdicts, "
               "which Neuronium's gate does not measure yet",)),
}

# Neuronium's purpose → role table (models/router.py), copied. A purpose not here is looked up by its first part;
# anything else is the worker's (the ``writer`` purpose too: the host asks its writer model, a worker's call).
HOST_PURPOSE_ROLES = {
    "plan": "planner", "repair": "planner", "replan": "planner",
    "verify": "critic", "guard": "critic", "thought.score": "critic", "rag.judge": "critic", "eval": "critic",
    "checklist": "critic", "security": "critic", "skill.judge": "critic",
    "gradient": "learner", "update": "learner", "reflect": "learner", "distill": "learner", "diagnose": "learner",
    "extract": "extractor", "compact": "summarizer", "direct": "worker",
}
# The critic's purposes that are not decisions a Work Model learns: scoring thoughts, judging retrieval, running
# evals and security probes are the yardstick measuring itself.
_NOT_DECISIONS = ("thought.score", "rag.judge", "eval", "security", "skill.judge")


def host_role(purpose: str) -> str:
    """The host's role for a purpose: Neuronium's own rule (exact purpose, then its first part, else worker)."""
    p = (purpose or "").strip().lower()
    return HOST_PURPOSE_ROLES.get(p) or HOST_PURPOSE_ROLES.get(p.split(".")[0], "worker")


def work_model(purpose: str) -> str | None:
    """The Work Model that serves a call made for this purpose, or ``None`` (the learner's, and the critic's
    calls that are not decisions)."""
    p = (purpose or "").strip().lower()
    if p.startswith(_NOT_DECISIONS) or p.split(".")[0] in _NOT_DECISIONS:
        return None
    role = host_role(p)
    if role == "planner":
        return "cortex"
    if role == "critic":
        return "instinct"
    if role == "learner":
        return None
    return "reflex"


def get(name: str) -> WorkModel:
    if name not in WORK_MODELS:
        raise KeyError(f"no Work Model {name!r}; there are {', '.join(ROLES)}")
    return WORK_MODELS[name]
