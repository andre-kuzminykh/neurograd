"""The two Work Models, and which of a host's model calls each one serves.

Neuronium builds **Work Graphs**: a business process as a graph of model and code calls, each call made for a
*purpose* (``plan``, ``answer``, ``guard``, ``checklist`` …) by a *role* (planner, worker, critic …). Syntropy
trains **Work Models** for those calls, one per kind of work:

* **cortex** thinks. It plans a graph, re-plans it after a failure, repairs a broken step, and works a problem out
  step by step before it answers. A reasoning model: its examples keep the reasoning next to the answer.
* **reflex** carries out. It does the steps: tool calls with the right arguments, the agent loop's turns, the
  answer a step returns — and the decisions inside a graph, which are steps without an action: the branch a
  ``cond`` edge takes, one option of several, allow or hold. Fast, without reasoning, exact about formats.

There is no third model for decisions. In Neuronium a branch is chosen by an ordinary step (a worker's call whose
answer is the route label), so a decision is reflex's work with an answer from a closed set instead of a tool call.
Whether a separate decision model would do better is a question to measure, not a role to assume.

The map below copies the purposes of Neuronium's ``models/router.py`` (copying is allowed, importing is not), so
that a trajectory exported by the host can be split by Work Model without loading the host. Two of the host's roles
belong to no Work Model:

* **the critic** (``verify``, ``guard``, ``checklist``, ``eval``, ``security`` …) is the yardstick: it checks the
  steps and the results. A model trained to do the work must not also grade it, and Neuronium's gate refuses any
  artifact aimed at the critic's purposes. Its calls are never training data for a Work Model;
* **the learner** (``gradient``, ``update``, ``reflect``, ``distill``, ``diagnose``) improves the system; a model
  trained on its calls would be trained to grade its own lessons.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ROLES = ("cortex", "reflex")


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
        "reflex", "carries out: calls tools with the right arguments, returns a step's answer, and makes the "
        "decisions inside a graph (a branch, one option of several, allow or hold) as steps without an action",
        purposes=("answer", "direct", "agent", "writer", "extract", "compact"),
        host_roles=("worker", "extractor", "summarizer"), reasoning=False,
        methods=("sft", "dpo", "kto", "grpo"),
        answer="tool calls; or the answer itself; or, for a decision, one label from a closed set, then one line why"),
}

# Neuronium's purpose → role table (models/router.py), copied. A purpose not here is looked up by its first part;
# anything else is the worker's (the ``writer`` purpose too: the host asks its writer model, a worker's call).
HOST_PURPOSE_ROLES = {
    "plan": "planner", "repair": "planner", "replan": "planner",
    "verify": "critic", "guard": "critic", "thought.score": "critic", "rag.judge": "critic", "eval": "critic",
    "checklist": "critic", "security": "critic", "skill.judge": "critic",
    "gradient": "learner", "update": "learner", "reflect": "learner", "distill": "learner", "diagnose": "learner",
    "ways": "learner", "ways.choose": "critic",
    "extract": "extractor", "compact": "summarizer", "direct": "worker",
    "employee.draft": "planner", "preference": "extractor", "preference.propose": "learner",
}


def host_role(purpose: str) -> str:
    """The host's role for a purpose: Neuronium's own rule (exact purpose, then its first part, else worker)."""
    p = (purpose or "").strip().lower()
    return HOST_PURPOSE_ROLES.get(p) or HOST_PURPOSE_ROLES.get(p.split(".")[0], "worker")


def work_model(purpose: str) -> str | None:
    """The Work Model that serves a call made for this purpose, or ``None``: the critic's calls (the yardstick)
    and the learner's belong to none."""
    role = host_role(purpose)
    if role == "planner":
        return "cortex"
    if role in ("critic", "learner"):
        return None
    return "reflex"


def get(name: str) -> WorkModel:
    if name not in WORK_MODELS:
        raise KeyError(f"no Work Model {name!r}; there are {', '.join(ROLES)}")
    return WORK_MODELS[name]
