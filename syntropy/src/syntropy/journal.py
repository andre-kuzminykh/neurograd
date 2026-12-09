"""Reading a decision journal (``neurograd.journal/1``) the way Syntropy learns from it.

The journal is append-only. A changed verdict or a withdrawal is a new entry that names the old one in
``supersedes``; nothing is edited or deleted. So a learner must not read it as a flat list: it reads the
*effective* entries — those no other entry supersedes, without the ``revoke`` entries themselves — exactly as the
host (Neuronium) computes them, so that an artifact compiled here and one compiled inside the host agree.

**The provenance rule.** Syntropy learns only from ``origin: human`` entries by default. ``simulated`` entries (a
persona's predictions, from Pygmalion) are used only when the caller passes ``allow_simulated=True`` — meant for
a closed perimeter with a validated simulator — and the artifact then lists ``"simulated"`` in
``journal.origins``, so the host's gate can refuse it. ``agent`` entries (an automated check, an agent judging
its own work) are never learned from. Synthetic judgements do not train synthetic models: training on generated
data makes the tails of the original distribution disappear (arXiv 2305.17493), and keeping real data
accumulating alongside is what avoids the collapse (arXiv 2404.01413).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import IO, Any, Iterable

from .contracts import JOURNAL, validate

VERDICTS = ("accept", "reject", "edit", "rate", "redo")  # decisions about a result
RESULTS = ("run", "op", "record")  # targets that are results (not skills, proposals or artifacts)
ORIGINS = ("human", "agent", "simulated")


def load(source: str | Path | IO[str] | Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Journal entries, oldest first, from a JSONL file (a path), an open text stream, or a list of dicts.

    Every entry is checked against ``journal/1``; an invalid one stops the load with what is wrong and where,
    rather than being skipped: a learner that silently drops what it cannot read learns from a different slice
    than the one its manifest names."""
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8") as fh:
            entries = _parse_lines(fh, str(source))
    elif hasattr(source, "read"):
        entries = _parse_lines(source, getattr(source, "name", "stream"))  # type: ignore[arg-type]
    else:
        entries = list(source)
    problems = check(entries)
    if problems:
        raise ValueError("not a valid journal: " + "; ".join(problems[:5]))
    return entries


def _parse_lines(fh: IO[str], label: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n, line in enumerate(fh, 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}, line {n}: not JSON ({exc.msg})") from None
    return out


def check(entries: Iterable[Any]) -> list[str]:
    """Problems with the entries under ``journal/1``, each prefixed by its position and id; ``[]`` if none."""
    problems: list[str] = []
    for i, entry in enumerate(entries):
        where = f"entry {i}" + (f" ({entry.get('id')})" if isinstance(entry, dict) and entry.get("id") else "")
        problems += [f"{where}: {p}" for p in validate(entry, JOURNAL)]
    return problems


def effective(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The entries that still stand: drop every entry another entry supersedes, and the revocations themselves.

    The same rule as the host's ``Journal.query(effective=True)``, so it must see the whole journal (all origins)
    before anything is filtered: a person's verdict superseded by a later one is gone whoever wrote the later."""
    rows = list(entries)
    gone = {e.get("supersedes") for e in rows if e.get("supersedes")}
    return [e for e in rows if e.get("id") not in gone and e.get("action") != "revoke"]


def with_origin(entries: Iterable[dict[str, Any]], origins: str | Iterable[str]) -> list[dict[str, Any]]:
    """The entries whose judgement came from one of these origins (``human``, ``agent``, ``simulated``)."""
    wanted = {origins} if isinstance(origins, str) else set(origins)
    return [e for e in entries if e.get("origin") in wanted]


def origins_allowed(allow_simulated: bool = False) -> tuple[str, ...]:
    """The provenance rule as a list: people's decisions, plus simulated ones only when switched on."""
    return ("human", "simulated") if allow_simulated else ("human",)


def learnable(entries: Iterable[dict[str, Any]], *, allow_simulated: bool = False) -> list[dict[str, Any]]:
    """The slice a learner may read: effective verdicts about results, from the allowed origins, oldest first."""
    return [e for e in with_origin(effective(entries), origins_allowed(allow_simulated))
            if e.get("action") in VERDICTS and (e.get("target") or {}).get("kind") in RESULTS]


def wanted_answer(entry: dict[str, Any], min_rating: float = 0.75) -> str | None:
    """The answer a person said they wanted, if this verdict says so; ``None`` otherwise.

    An ``edit`` gives it outright (its ``correction``). An ``accept`` gives its ``output`` when the rating is at
    least ``min_rating`` — or when there is no rating at all: an acceptance without a grade is still an explicit
    "this is right". Rejections, redos and middling ratings say what was wrong, not what was wanted."""
    action, rating = entry.get("action"), entry.get("rating")
    if action == "edit":
        answer = entry.get("correction")
    elif action == "accept" and (rating is None or float(rating) >= min_rating):
        answer = entry.get("output")
    else:
        return None
    return (answer.strip() or None) if isinstance(answer, str) else None


def digest(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The ``journal`` block of an artifact manifest for the entries it was compiled from.

    Computed exactly as the host's ``plugins.journal_digest``: a SHA-256 over each entry as
    ``json.dumps(entry, sort_keys=True, ensure_ascii=False)``, the lines joined by newlines. The host can then
    recompute it over the same slice and see that the manifest names what it was built from."""
    blob = "\n".join(json.dumps(e, sort_keys=True, ensure_ascii=False) for e in entries)
    return {"entries": len(entries), "first": entries[0]["id"] if entries else None,
            "last": entries[-1]["id"] if entries else None,
            "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "ids": [str(e["id"]) for e in entries if e.get("id")],
            "origins": sorted({str(e.get("origin")) for e in entries if e.get("origin")})}
