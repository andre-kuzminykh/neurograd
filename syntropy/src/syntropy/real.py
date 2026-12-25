"""People's data for the Work Models: the decision journal and the host's trajectories, joined.

Synthetic tasks fill the gaps the metrics show; this is the data they fill gaps *in*. Everything here comes from
a person's own verdict (``origin: human``), as the family's provenance rule requires:

* ``from_journal(entries)`` — per Work Model, from the effective verdicts about results:
  reflex gets the task → the answer people wanted (an edit's correction, a well-rated accept), preference pairs
  from edits and good/bad examples from accepts and rejects. Checklist verdicts are not training data: deciding
  checklist items is the critic's work, the host's yardstick, which no Work Model serves.
* ``from_trajectories(trajectories, entries)`` — Neuronium's ``export trajectories`` lines (a run with every model
  call it made: purpose, messages, response, tool calls), kept only for runs a person accepted, rated at least
  ``min_rating`` or not rated. Each call goes to the Work Model of its purpose (``roles.work_model``): the plan
  and its repairs to cortex, the steps and tool calls to reflex. The critic's calls are left out: their answers
  are a model's judgements, and a model's judgement does not become a label.

The trajectory lines are read in the shape ``neuronium export trajectories`` writes them today; that shape is not
yet a versioned contract of the family (``contracts/``), and the README lists it as open.
"""
from __future__ import annotations

from typing import Any, Iterable

from . import journal
from .roles import work_model

def _example(messages: list[dict[str, Any]], answer: dict[str, Any], *, role: str, source: dict[str, Any],
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    out = {"role": role, "origin": "human", "messages": messages + [answer], "source": source}
    if tools:
        out["tools"] = tools
    return out


def from_journal(entries: Iterable[dict[str, Any]], *, min_rating: float = 0.75,
                 system: str | None = None) -> dict[str, Any]:
    """People's verdicts → ``{"sft": [...], "pairs": [...], "binary": [...]}`` records, each tagged with its Work
    Model (``role``) and the journal entry it came from (``source``)."""
    rows = list(entries)
    problems = journal.check(rows)
    if problems:
        raise ValueError("not a valid journal: " + "; ".join(problems[:5]))
    used = journal.learnable(rows)
    sft: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    binary: list[dict[str, Any]] = []
    head = [{"role": "system", "content": system}] if system else []
    for e in used:
        task = (e.get("task") or "").strip()
        src = {"entry": e["id"], "run": e.get("run_id"), "task_type": e.get("task_type"), "reason": e.get("reason")}
        prompt = head + [{"role": "user", "content": task}]
        answer = journal.wanted_answer(e, min_rating)
        output = (e.get("output") or "").strip()
        if task and answer:
            sft.append(_example(prompt, {"role": "assistant", "content": answer}, role="reflex", source=src))
        if task and e["action"] == "edit" and output and answer and output != answer:
            pairs.append({"role": "reflex", "origin": "human", "prompt": prompt,
                          "chosen": [{"role": "assistant", "content": answer}],
                          "rejected": [{"role": "assistant", "content": output}], "source": src})
        if task and output and e["action"] in ("accept", "reject"):
            good = e["action"] == "accept" and journal.wanted_answer(e, min_rating) is not None
            if e["action"] == "reject" or good:
                binary.append({"role": "reflex", "origin": "human", "prompt": prompt,
                               "completion": [{"role": "assistant", "content": output}], "label": good, "source": src})
    return {"sft": sft, "pairs": pairs, "binary": binary}


def tool_specs(offered: Iterable[Any] | None, described: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The tools a call was offered, as a chat template reads them (JSON schemas). A trajectory names a call's tools
    and describes each once, for all of its calls (``tools``: name → description and parameters); a tool it does not
    describe is left out, since a name alone would teach the model a list it never sees when it is served.

    Regression: the names were handed on as they are; ``apply_chat_template`` refuses a tool that is not a schema, so
    training on any run that was offered tools stopped there."""
    out = []
    for tool in offered or []:
        if isinstance(tool, dict):
            out.append(tool)
            continue
        spec = (described or {}).get(str(tool))
        if isinstance(spec, dict):
            out.append({"type": "function", "function": {
                "name": str(tool), "description": str(spec.get("description") or ""),
                "parameters": spec.get("parameters") or {"type": "object", "properties": {}}}})
    return out


def from_trajectories(trajectories: Iterable[dict[str, Any]], entries: Iterable[dict[str, Any]], *,
                      min_rating: float = 0.75) -> dict[str, list[dict[str, Any]]]:
    """Model calls of the runs people accepted → supervised examples per Work Model: ``{"cortex": [...],
    "reflex": [...]}``. A run with no accepting verdict in the journal is left out, whatever score it carries:
    the score in a trajectory may be the host's own critic's."""
    accepted = {str(e.get("run_id") or (e.get("target") or {}).get("id")): e for e in journal.learnable(entries)
                if e.get("action") == "accept" and journal.wanted_answer(e, min_rating) is not None}
    out: dict[str, list[dict[str, Any]]] = {"cortex": [], "reflex": []}
    for t in trajectories:
        verdict = accepted.get(str(t.get("id")))
        if verdict is None:
            continue
        for i, call in enumerate(t.get("calls") or []):
            role = work_model(str(call.get("purpose") or ""))
            if role not in out:
                continue
            messages = [m for m in (call.get("messages") or []) if isinstance(m, dict) and m.get("role")]
            response = call.get("response") or ""
            tool_calls = call.get("tool_calls") or []
            if not messages or not (str(response).strip() or tool_calls):
                continue
            answer: dict[str, Any] = {"role": "assistant", "content": str(response or "")}
            if tool_calls:
                answer["tool_calls"] = tool_calls
            out[role].append(_example(messages, answer, role=role, tools=tool_specs(call.get("tools"), t.get("tools")),
                                      source={"entry": verdict["id"], "run": t.get("id"), "call": i,
                                              "purpose": call.get("purpose"), "task_type": t.get("task_type")}))
    return out
