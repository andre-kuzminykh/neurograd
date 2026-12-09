"""How often the learning gate admits a change that does nothing, one that hurts, and one that helps.

The gate (``neuronium.gate.compare``, as ``Learner.evaluate`` calls it) runs the eval cases once as things are and
once with the change, and accepts unless a case that passed fully before now fails, the mean falls beyond the
tolerance, or fewer checks could run. Agents are noisy: the same case can pass on one run and fail on the next.
Re-scoring an unchanged system changes which questions fail (arXiv 2611.39847), so a gate can admit noise as a
gain or reject a real gain for noise. This simulation measures both, with the real ``compare`` and ``split``.

Each case has a true pass probability under the baseline. A share of the cases is **flaky** (probability drawn
from 0.2–0.8); the rest are solid passes (0.97) or solid fails (0.03). A candidate is one of:

* ``neutral`` — the same method (an edit that changes nothing that matters);
* ``worse`` — a third of the cases lose 0.4 of pass probability;
* ``better`` — a third of the cases gain 0.4 (the cases it can help: not those already solid);
* ``tradeoff`` — a third gains 0.4, a sixth loses 0.4 (better on average, with regressions).

Rules compared: ``gate`` — the shipped rule; ``gate+noise`` — the shipped rule, rejecting a difference within the
measured noise floor (``noise_runs`` = 1); ``sign`` — accept only when wins beat losses by an exact sign test at
p < 0.1, and nothing that passed before regressed; ``majority3`` — the shipped rule on each case's majority of
three runs per arm. Every cell is 2,000 simulated gates, with a Wilson interval on the acceptance rate.
"""
from __future__ import annotations

import random
from typing import Any, Callable

from neuronium.gate import compare, split
from neuronium.stats import sign_test

from .common import Timer, save
from .metrics import rate

KINDS = ("neutral", "worse", "better", "tradeoff")


def population(n: int, flaky: float, rng: random.Random) -> list[float]:
    out = []
    for _ in range(n):
        if rng.random() < flaky:
            out.append(rng.uniform(0.2, 0.8))
        else:
            out.append(0.97 if rng.random() < 0.75 else 0.03)
    return out


def candidate(p: list[float], kind: str, rng: random.Random) -> list[float]:
    q = list(p)
    idx = list(range(len(p)))
    rng.shuffle(idx)
    third, sixth = idx[: max(1, len(p) // 3)], idx[len(p) // 3: len(p) // 3 + max(1, len(p) // 6)]
    if kind == "worse":
        for i in third:
            q[i] = max(0.0, q[i] - 0.4)
    elif kind == "better":
        helpable = [i for i in idx if p[i] < 0.9][: max(1, len(p) // 3)]
        for i in helpable:
            q[i] = min(1.0, q[i] + 0.4)
    elif kind == "tradeoff":
        helpable = [i for i in idx if p[i] < 0.9][: max(1, len(p) // 3)]
        for i in helpable:
            q[i] = min(1.0, q[i] + 0.4)
        for i in [i for i in sixth if i not in helpable]:
            q[i] = max(0.0, q[i] - 0.4)
    return q


def run_arm(probs: list[float], rng: random.Random, repeats: int = 1) -> list[float]:
    """One measurement: each case passes (1.0) or fails (0.0); with repeats, the majority of the runs."""
    out = []
    for p in probs:
        passes = sum(rng.random() < p for _ in range(repeats))
        out.append(1.0 if passes * 2 > repeats else 0.0)
    return out


def report(ids: list[str], scores: list[float]) -> dict[str, Any]:
    return {"results": [{"id": i, "score": s} for i, s in zip(ids, scores)], "cases": len(ids),
            "score": sum(scores) / len(scores) if scores else None, "coverage": None}


def gate_once(p: list[float], q: list[float], rule: str, holdout: float, rng: random.Random) -> bool:
    ids = [f"c{i}" for i in range(len(p))]
    cases = [{"id": i} for i in ids]
    dev, held = split(cases, holdout)
    dev_i = [int(c["id"][1:]) for c in dev]
    held_i = [int(c["id"][1:]) for c in held]
    reps = 3 if rule == "majority3" else 1

    def measure(idx: list[int], probs: list[float]) -> dict[str, Any]:
        return report([ids[i] for i in idx], run_arm([probs[i] for i in idx], rng, reps))

    base, cand = measure(dev_i, p), measure(dev_i, q)
    noise = None
    if rule == "gate+noise":
        again = measure(dev_i, p)
        moved = [abs(a["score"] - b["score"]) for a, b in zip(base["results"], again["results"])]
        noise = sum(moved) / len(moved) if moved else 0.0
    verdict = compare(base, cand, noise=noise)
    if rule == "gate+noise" and any("noise floor" in f for f in verdict["flags"]):
        return False
    if rule == "sign":
        paired = verdict["paired"]
        ok = not verdict["regressed"] and paired["wins"] > paired["losses"] and \
            sign_test(paired["wins"], paired["losses"]) < 0.1
        accepted = ok
    else:
        accepted = verdict["verdict"] == "accepted"
    if accepted and held_i:
        second = compare(measure(held_i, p), measure(held_i, q))
        accepted = second["verdict"] == "accepted"
    return accepted


def cell(n: int, flaky: float, kind: str, rule: str, holdout: float, sims: int, seed: int) -> dict[str, Any]:
    rng = random.Random(f"{n}-{flaky}-{kind}-{rule}-{holdout}-{seed}")
    accepted = 0
    true_gain: list[float] = []
    for _ in range(sims):
        p = population(n, flaky, rng)
        q = candidate(p, kind, rng)
        true_gain.append((sum(q) - sum(p)) / n)
        accepted += gate_once(p, q, rule, holdout, rng)
    return {**rate(accepted, sims), "true_gain": round(sum(true_gain) / len(true_gain), 4)}


def run(sims: int = 2000, seed: int = 0, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    t = Timer()
    grid = []
    for n in (10, 20, 30):  # the learner admitted 10 cases; the plug-in gate takes 20 (learn.gate_cases)
        for flaky in (0.0, 0.1, 0.3):
            for holdout in (0.0, 0.3):
                for rule in ("gate", "gate+noise", "sign", "majority3"):
                    row = {"cases": n, "flaky": flaky, "holdout": holdout, "rule": rule}
                    for kind in KINDS:
                        row[kind] = cell(n, flaky, kind, rule, holdout, sims, seed)
                    grid.append(row)
                    if progress:
                        progress(f"n={n} flaky={flaky} holdout={holdout} {rule}: " +
                                 " ".join(f"{k}={row[k]['rate']:.3f}" for k in KINDS))
    return {"sims_per_cell": sims, "grid": grid, "seconds": t.seconds()}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.gate_sim", description=__doc__.splitlines()[0])
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = run(args.sims, args.seed, progress=lambda s: print(s, flush=True))
    print("wrote", save("gate-simulation", res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
