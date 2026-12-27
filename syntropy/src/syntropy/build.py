"""One Work Model's training data: people's examples, reference data and verified synthetic ones, mixed by rule.

``build(role, folder, real=…, reference=…, synthesis=…)`` writes into ``folder``:

* ``sft.jsonl`` — ``{"messages": [...], "tools"?}``: conversations whose last turn is the answer to learn;
* ``pairs.jsonl`` — ``{"prompt": [...], "chosen": [msg], "rejected": [msg]}``: preferences (DPO);
* ``binary.jsonl`` — ``{"prompt": [...], "completion": [msg], "label": bool}``: good or bad, unpaired (KTO);
* ``rl.jsonl`` — ``{"prompt": [...], "tools"?, "verify": {...}, "teacher_pass"}``: tasks with a verifier, for a
  group-relative method (GRPO); the trainer computes the reward on its own samples with ``syntropy.verify``;
* ``eval.jsonl`` — people's examples held out of training, the only ones the result is measured on;
* ``data.json`` — what is in each file, by origin, the shares, the options and the warnings.

Every line carries its ``origin`` (``human``, ``reference`` or ``synthetic``) and where it came from.

**The mixing rule.** Training only on generated data makes a model lose the tails of the real distribution
(arXiv 2305.17493); keeping real data alongside avoids the collapse (arXiv 2404.01413), and reference data mixed in
at a sufficient rate keeps a loop of curated outputs from amplifying its own biases (arXiv 2610.09415). So in
``sft``, ``pairs`` and ``binary`` the share of people's and reference examples is at least ``min_real`` (0.2):
synthetic examples beyond that are left out, deterministically, and ``data.json`` says how many. ``min_real=0``
trains on verified synthetic examples alone and is recorded as ``synthetic_only``. ``rl`` is not capped: its
lines hold tasks and verifiers, not answers, and the model learns from its own samples, judged by code.

**Measured on people's data only.** ``eval`` holds a share (``eval_share``) of people's examples, chosen by a hash
of the run each came from, so the same example is held out every time, and with it everything made of that run: its
task alone, its calls, its preference pairs. Synthetic examples are never in it. With no people's examples there is
nothing to measure on, and ``data.json`` says so.

**Nothing held out is trained on.** A training record of any origin whose prompt is the prompt of a held-out
example (``eval``, or any of ``held_out``: a team's own benchmark kept apart) is left out and counted under
``held_out_overlap``: drawn tasks repeat, and people ask the same thing twice, so without this check a measurement
could reward memory. Prompts are compared after case and spacing are made the same.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ._version import __version__
from .roles import ROLES

DATA = "syntropy.data/1"
FILES = ("sft", "pairs", "binary", "rl", "eval")
CAPPED = ("sft", "pairs", "binary")


def kind_of(record: dict[str, Any]) -> str:
    if "chosen" in record and "rejected" in record:
        return "pairs"
    if "label" in record and "completion" in record:
        return "binary"
    if "verify" in record and "prompt" in record:
        return "rl"
    if "messages" in record:
        return "sft"
    raise ValueError(f"not a training record: {sorted(record)[:6]}")


def _key(record: dict[str, Any]) -> str:
    src = record.get("source") or record.get("instance") or {}
    blob = json.dumps(src if src else {k: record.get(k) for k in ("messages", "prompt", "chosen", "completion")},
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _origin_key(record: dict[str, Any]) -> str:
    """What a person's record was made of: the run, or the journal entry, or else the record itself.
    Regression: the examples of one run (its task alone, and each of its calls) were split one by one, so one of them
    could be measured on while another, with the same answer, was trained on."""
    src = record.get("source") or {}
    return str(src.get("run") or src.get("entry") or _key(record))


def prompt_key(record: dict[str, Any]) -> str:
    """What a record asks — its prompt, or its conversation without the last turn — as a hash that ignores case
    and spacing."""
    msgs = record["prompt"] if "prompt" in record else (record.get("messages") or [])[:-1]
    norm = [[m.get("role"), " ".join(str(m.get("content") or "").lower().split())] for m in msgs or []]
    return hashlib.sha256(json.dumps(norm, ensure_ascii=False).encode("utf-8")).hexdigest()


def _bucket(key: str, salt: str) -> float:
    return int(hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def synthetic_records(synthesis: dict[str, Any] | None, role: str) -> dict[str, list[dict[str, Any]]]:
    """The verified training records a ``syntropy.synthesis/1`` gives one Work Model."""
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in ("sft", "pairs", "binary", "rl")}
    for rec in (synthesis or {}).get("records") or []:
        inst = rec["instance"]
        if inst["role"] != role:
            continue
        origin = inst.get("origin", "synthetic")
        meta = {"origin": origin, "source": {"instance": inst["id"], "family": inst["family"],
                                             "task_type": inst["task_type"]}}
        tools = {"tools": inst["tools"]} if inst.get("tools") else {}
        good = [a for a in rec["answers"] if a["ok"]]
        bad = [a for a in rec["answers"] if not a["ok"]]
        taught = [a for a in good if a["by"] != "reference"]
        best = (taught or good or [None])[0]
        if best is not None:
            out["sft"].append({"messages": inst["messages"] + [best["message"]], **tools, **meta,
                               "verified": {"by": best["by"], "why": best["why"]}})
        if good and bad:
            out["pairs"].append({"prompt": inst["messages"], "chosen": [good[0]["message"]],
                                 "rejected": [bad[0]["message"]], **tools, **meta,
                                 "verified": {"chosen": good[0]["why"], "rejected": bad[0]["why"]}})
        seen: set[str] = set()
        for a in rec["answers"]:
            text = json.dumps(a["message"], sort_keys=True, ensure_ascii=False)
            if text in seen:
                continue
            seen.add(text)
            out["binary"].append({"prompt": inst["messages"], "completion": [a["message"]], "label": bool(a["ok"]),
                                  **tools, **meta, "verified": {"by": a["by"], "why": a["why"]}})
        out["rl"].append({"prompt": inst["messages"], **tools, "verify": inst["verify"],
                          "teacher_pass": rec.get("teacher_pass"), **meta})
    return out


def build(role: str, folder: str | Path, *, real: Iterable[dict[str, Any]] = (),
          reference: Iterable[dict[str, Any]] = (), synthesis: dict[str, Any] | None = None,
          held_out: Iterable[dict[str, Any]] = (), min_real: float = 0.2, eval_share: float = 0.1,
          seed: int = 0) -> dict[str, Any]:
    """Write one Work Model's training files into ``folder`` and return the ``data.json`` summary.

    ``real`` are people's records (``real.from_journal`` and ``real.from_trajectories``), ``reference`` are
    records someone vouches for (public datasets, hand-written golden answers); both in the shapes above, and only
    those for ``role`` (or with no role) are used. ``synthesis`` is what ``synth.synthesize`` returned.
    ``held_out`` are examples measured elsewhere (any shape above): nothing with their prompts is trained on."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    if not 0.0 <= min_real < 1.0:
        raise ValueError("min_real is a share within [0, 1)")
    if not 0.0 <= eval_share < 1.0:
        raise ValueError("eval_share is a share within [0, 1)")
    files: dict[str, list[dict[str, Any]]] = {k: [] for k in FILES}
    people = {k: 0 for k in FILES}
    overlap = {k: 0 for k in FILES if k != "eval"}
    for r in real:
        if r.get("role", role) != role:
            continue
        kind = kind_of(r)
        rec = {**r, "origin": "human"}
        if _bucket(_origin_key(rec), f"eval:{seed}") >= eval_share:
            files[kind].append(rec)
            people[kind] += 1
        elif kind == "sft":
            files["eval"].append(rec)
        else:
            overlap[kind] += 1
    refs = {k: 0 for k in FILES}
    for r in reference:
        if r.get("role", role) != role:
            continue
        kind = kind_of(r)
        files[kind].append({**r, "role": role, "origin": "reference"})
        refs[kind] += 1
    made = synthetic_records(synthesis, role)
    blocked = {prompt_key(r) for r in files["eval"]} | {prompt_key(r) for r in held_out}
    for kind in overlap:
        for pool, counted in ((files, True), (made, False)):
            keep = []
            for r in pool[kind]:
                if prompt_key(r) not in blocked:
                    keep.append(r)
                    continue
                overlap[kind] += 1
                if counted and r["origin"] in ("human", "reference"):  # the mixing rule counts what is left
                    (people if r["origin"] == "human" else refs)[kind] -= 1
            pool[kind] = keep
    dropped: dict[str, int] = {}
    for kind in CAPPED:
        syn = sorted(made[kind], key=lambda r: _bucket(_key(r), f"cap:{seed}"))
        base = people[kind] + refs[kind]
        cap = len(syn) if min_real == 0 else int(base * (1 - min_real) / min_real + 1e-9)
        files[kind].extend(syn[:cap])
        dropped[kind] = max(0, len(syn) - cap)
    files["rl"].extend(made["rl"])
    rng = random.Random(f"order:{seed}:{role}")
    for kind in FILES:
        files[kind].sort(key=_key)
        rng.shuffle(files[kind])
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for kind in FILES:
        with open(out / f"{kind}.jsonl", "w", encoding="utf-8") as fh:
            for rec in files[kind]:
                fh.write(json.dumps({**rec, "role": role}, ensure_ascii=False, default=str) + "\n")
    counts = {k: _origins(files[k]) for k in FILES}
    shares = {k: (round(1 - counts[k].get("synthetic", 0) / len(files[k]), 4) if files[k] else None) for k in CAPPED}
    warnings = []
    if not files["eval"]:
        warnings.append("no people's examples held out: nothing to measure the trained model on; the gate cannot "
                        "admit it by measurement")
    if any(overlap.values()):
        warnings.append("left out as the same prompt as a held-out example, or of the same run: " +
                        ", ".join(f"{k} {n}" for k, n in overlap.items() if n))
    for kind in CAPPED:
        if dropped[kind] and not (people[kind] + refs[kind]):
            warnings.append(f"{kind}: no people's or reference examples, so its {dropped[kind]} synthetic one(s) were "
                            f"left out; give reference data, or set min_real to 0 to train on verified synthetic "
                            f"examples alone")
        elif dropped[kind]:
            warnings.append(f"{kind}: {dropped[kind]} synthetic example(s) left out to keep people's and reference "
                            f"data at {min_real:.0%} or more")
    synthetic_only = any(files[k] and counts[k].get("synthetic", 0) == len(files[k]) for k in CAPPED)
    summary = {
        "format": DATA, "role": role,
        "producer": {"framework": "syntropy", "version": __version__, "component": "build"},
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "options": {"min_real": min_real, "eval_share": eval_share, "seed": seed},
        "files": {k: f"{k}.jsonl" for k in FILES}, "counts": counts, "real_share": shares,
        "dropped_synthetic": dropped, "held_out_overlap": overlap, "held_out_given": len(blocked),
        "synthetic_only": synthetic_only,
        "rl": {"tasks": len(files["rl"]),
               "mixed": sum(1 for r in files["rl"] if r.get("teacher_pass") is not None and 0 < r["teacher_pass"] < 1),
               "unsampled": sum(1 for r in files["rl"] if r.get("teacher_pass") is None)},
        "synthesis": {"seed": (synthesis or {}).get("seed"), "teacher": (synthesis or {}).get("teacher"),
                      "families": sorted({r["source"]["family"] for k in ("sft", "rl") for r in files[k]
                                          if r.get("origin") != "human" and "family" in (r.get("source") or {})})},
        "warnings": warnings,
    }
    (out / "data.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _origins(rows: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r.get("origin", "?")] = out.get(r.get("origin", "?"), 0) + 1
    return dict(sorted(out.items()))
