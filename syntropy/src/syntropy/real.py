"""People's data for the Work Models: the decision journal and the host's trajectories, joined.

Synthetic tasks fill the gaps the metrics show; this is the data they fill gaps *in*. Everything here comes from
a person's own verdict (``origin: human``), as the family's provenance rule requires:

* ``from_journal(entries)`` — per Work Model, from the effective verdicts about results:
  reflex gets the task → the answer people wanted (an edit's correction, a well-rated accept), preference pairs
  from edits and good/bad examples from accepts and rejects; instinct gets the checklist items a **person**
  decided (``by: person``, yes or no) about a result whose output the entry carries, and the items decided by
  code (``by: code``): rules a person wrote, so their verdicts are verified, not judged. Items a model judged
  (``by: judge``) are never labels: they are what instinct is measured against people with
  (``needs.from_checklists``).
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

INSTINCT_SYSTEM = ("You decide one item of a checklist about a result. Answer with one word on the first line, "
                   "yes or no, then one line why.")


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
    for e in used:
        sft.extend(_checklist_examples(e))
    return {"sft": sft, "pairs": pairs, "binary": binary}


def _checklist_examples(e: dict[str, Any]) -> list[dict[str, Any]]:
    """A person's (or a written rule's) yes or no on a checklist item about a result, as an instinct example."""
    items = ((e.get("checklist") or {}).get("items")) or []
    result = (e.get("correction") if e.get("action") == "edit" else None) or e.get("output")
    if not items or not isinstance(result, str) or not result.strip():
        return []
    out = []
    for item in items:
        if item.get("verdict") not in ("yes", "no") or item.get("by") not in ("person", "code"):
            continue
        user = (f"Task: {(e.get('task') or '').strip() or '(not given)'}\n\nResult:\n{result.strip()}\n\n"
                f"Checklist item ({'must' if item.get('must') else 'want'}): {item['text']}")
        why = (item.get("note") or "").strip()
        answer = item["verdict"] + (f"\n{why}" if why else "")
        out.append(_example([{"role": "system", "content": INSTINCT_SYSTEM}, {"role": "user", "content": user}],
                            {"role": "assistant", "content": answer}, role="instinct",
                            source={"entry": e["id"], "run": e.get("run_id"), "item": item["id"], "by": item["by"]}))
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
            out[role].append(_example(messages, answer, role=role, tools=call.get("tools"),
                                      source={"entry": verdict["id"], "run": t.get("id"), "call": i,
                                              "purpose": call.get("purpose"), "task_type": t.get("task_type")}))
    return out
