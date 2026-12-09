"""Training data for a closed perimeter, exported from the decision journal.

When you run your own model, people's decisions can change its weights. Syntropy exports them in the shapes
common fine-tuning stacks read. **It does not train anything**: training needs a GPU stack, an eval set of your
own and a gate in front of the result, and none of that is here.

* **SFT** — ``{"messages": [...]}``: the task as the user turn, the answer people wanted as the assistant turn
  (an edit's correction, or the output of an accept rated at least ``min_rating``).
* **Preference pairs** — ``{"prompt", "chosen", "rejected"}``, from edits: the correction is chosen over the
  output it replaced. This is the shape DPO trains on (arXiv 2305.18290).
* **Binary feedback** — ``{"prompt", "completion", "label"}``, unpaired: an accepted output is ``true``, a
  rejected one ``false``. This is the shape KTO trains on (arXiv 2402.01306); it needs only a good/bad signal,
  which is what people give most often.

The provenance rule holds here exactly as in the few-shot compiler: people's decisions only, unless
``allow_simulated``. Two notes for whoever trains on these files: a low-rank adapter learns less of the new
domain than full fine-tuning but forgets less of everything else (arXiv 2405.09673); and training on curated
outputs alone amplifies early biases, while mixing reference data in at a sufficient rate keeps the loop stable
(arXiv 2610.09415). ``export`` does not mix reference data in for you.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import journal
from ._version import __version__

EXPORT = "syntropy.export/1"
Record = tuple[str, dict[str, Any]]  # (the journal entry it came from, the training record)


def sft_examples(entries: Iterable[dict[str, Any]], *, min_rating: float = 0.75, allow_simulated: bool = False,
                 system: str | None = None) -> list[dict[str, Any]]:
    """Supervised examples: ``{"messages": [system?, user: task, assistant: the wanted answer]}``."""
    return [r for _, r in _sft(_slice(entries, allow_simulated), min_rating, system)]


def preference_pairs(entries: Iterable[dict[str, Any]], *, allow_simulated: bool = False) -> list[dict[str, Any]]:
    """Paired preferences from edits: ``{"prompt": task, "chosen": correction, "rejected": output}``."""
    return [r for _, r in _pairs(_slice(entries, allow_simulated))]


def binary_feedback(entries: Iterable[dict[str, Any]], *, min_rating: float = 0.75,
                    allow_simulated: bool = False) -> list[dict[str, Any]]:
    """Unpaired good/bad examples from accepts and rejects: ``{"prompt", "completion", "label": true|false}``."""
    return [r for _, r in _binary(_slice(entries, allow_simulated), min_rating)]


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write records as JSON lines (UTF-8, one record per line); returns how many."""
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    return n


def export(entries: Iterable[dict[str, Any]], folder: str | Path, *, min_rating: float = 0.75,
           allow_simulated: bool = False, system: str | None = None) -> dict[str, Any]:
    """Write ``sft.jsonl``, ``pairs.jsonl`` and ``binary.jsonl`` into ``folder``, plus ``export.json``: what was
    exported, from which journal slice (the same digest an artifact manifest carries), and which entry every
    record came from. Returns that summary."""
    used = _slice(entries, allow_simulated)
    built = {"sft": list(_sft(used, min_rating, system)), "pairs": list(_pairs(used)),
             "binary": list(_binary(used, min_rating))}
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in built.items():
        write_jsonl((r for _, r in rows), out / f"{name}.jsonl")
    labels = [r["label"] for _, r in built["binary"]]
    summary = {
        "format": EXPORT,
        "producer": {"framework": "syntropy", "version": __version__, "component": "datasets"},
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "journal": journal.digest(used),
        "files": {name: f"{name}.jsonl" for name in built},
        "counts": {"sft": len(built["sft"]), "pairs": len(built["pairs"]),
                   "binary": {"true": labels.count(True), "false": labels.count(False)}},
        "sources": {name: [entry_id for entry_id, _ in rows] for name, rows in built.items()},
        "training": "not done by Syntropy: train inside your perimeter, with your own stack, eval set and gate",
    }
    (out / "export.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _slice(entries: Iterable[dict[str, Any]], allow_simulated: bool) -> list[dict[str, Any]]:
    rows = list(entries)
    problems = journal.check(rows)
    if problems:
        raise ValueError("not a valid journal: " + "; ".join(problems[:5]))
    return journal.learnable(rows, allow_simulated=allow_simulated)


def _task(entry: dict[str, Any]) -> str:
    return (entry.get("task") or "").strip()


def _sft(used: list[dict[str, Any]], min_rating: float, system: str | None) -> Iterator[Record]:
    for e in used:
        answer = journal.wanted_answer(e, min_rating)
        if answer and _task(e):
            head = [{"role": "system", "content": system}] if system else []
            yield e["id"], {"messages": head + [{"role": "user", "content": _task(e)},
                                                {"role": "assistant", "content": answer}]}


def _pairs(used: list[dict[str, Any]]) -> Iterator[Record]:
    for e in used:
        if e["action"] != "edit" or not _task(e):
            continue
        chosen, rejected = (e.get("correction") or "").strip(), (e.get("output") or "").strip()
        if chosen and rejected and chosen != rejected:  # an edit that changed nothing prefers nothing
            yield e["id"], {"prompt": _task(e), "chosen": chosen, "rejected": rejected}


def _binary(used: list[dict[str, Any]], min_rating: float) -> Iterator[Record]:
    for e in used:
        output = (e.get("output") or "").strip()
        if not output or not _task(e):
            continue
        if e["action"] == "accept" and journal.wanted_answer(e, min_rating):
            yield e["id"], {"prompt": _task(e), "completion": output, "label": True}
        elif e["action"] == "reject":
            yield e["id"], {"prompt": _task(e), "completion": output, "label": False}
