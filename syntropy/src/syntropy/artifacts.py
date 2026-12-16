"""A trained Work Model as an ``artifact/1`` manifest, for the host's gate and its record.

``manifest(report, data=…, entries=…)`` turns a ``train.json`` into a ``neurograd.artifact/1`` of kind ``lora``
(an adapter served beside its base) or ``model`` (merged, perhaps quantized). It says:

* which Work Model it is and which of the host's purposes it is for (``applies_to.purposes``, from
  ``roles``);
* the journal slice people's examples came from (``journal``, computed as the host computes it, with the ids of
  the entries, so the gate recomputes their origins from its own journal);
* what the training data was (``payload.data``: counts by origin, the share of people's and reference data,
  whether it was synthetic only, the verifiers' families), the base, the recipe and the adapter's SHA-256;
* the producer's own measurement (``metrics``): the held-out comparison, which the gate does not trust.

What the host does with it is the host's decision. Today Neuronium's gate stores it and checks its provenance and
its aim: it refuses an artifact aimed at the critic's purposes (the yardstick), which no Work Model serves, and
it has no way yet to route a role's calls to a served model, so a cortex or reflex manifest stays ``pending`` and
the model is put in service by a person, in the config's ``roles`` (``recipes.neuronium_roles``).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import journal
from ._version import __version__
from .contracts import ARTIFACT, validate
from .roles import get

PAYLOAD = "syntropy.workmodel/1"


def _tree_sha(folder: str | Path) -> str | None:
    p = Path(folder)
    if not p.exists():
        return None
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(p)).encode("utf-8") + b"\0" + f.read_bytes())
    return h.hexdigest()


def manifest(report: dict[str, Any], *, data: dict[str, Any] | None = None,
             entries: Iterable[dict[str, Any]] = (), scope: dict[str, Any] | None = None) -> dict[str, Any]:
    """A ``train.json`` report (and the ``data.json`` of its data, and the journal entries people's examples came
    from) → a ``neurograd.artifact/1`` manifest."""
    r = report["recipe"]
    wm = get(r["role"])
    merged = bool(report.get("merged"))
    used = journal.learnable(list(entries))
    adapter_sha = _tree_sha(report["adapter"]) if report.get("adapter") else None
    seed = json.dumps({"recipe": r, "data": report.get("data"), "adapter": adapter_sha}, sort_keys=True, default=str)
    m: dict[str, Any] = {
        "format": ARTIFACT,
        "id": f"art_{r['role']}_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12],
        "kind": "model" if merged else "lora",
        "producer": {"framework": "syntropy", "version": __version__, "component": "train"},
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "journal": journal.digest(used),
        "applies_to": {"purposes": list(wm.purposes)},
        "payload": {
            "format": PAYLOAD, "role": r["role"], "does": wm.does, "base": r["base"], "method": r["method"],
            "adapter": {"path": report.get("adapter"), "sha256": adapter_sha, "kind": r["adapter"]["kind"]},
            "merged": report.get("merged"), "serve": r["serve"], "template": r["template"],
            "data": _data_block(data), "recipe_sha256": hashlib.sha256(
                json.dumps(r, sort_keys=True).encode("utf-8")).hexdigest(),
            "notes": list(wm.notes),
        },
        "metrics": {"held_out": report.get("eval"), "loss": report.get("loss"), "reward": report.get("reward"),
                    "examples": report.get("examples"), "steps": report.get("steps")},
    }
    if scope:
        m["scope"] = scope
    problems = validate(m, ARTIFACT)
    if problems:
        raise RuntimeError("Syntropy built an invalid manifest: " + "; ".join(problems[:5]))
    return m


def _data_block(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    return {k: data.get(k) for k in ("counts", "real_share", "synthetic_only", "dropped_synthetic", "options",
                                     "synthesis", "warnings")}
