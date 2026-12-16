"""Continuity over decades, in compressed time: an assistant and one user over thirty simulated years, offline.

Pygmalion is meant to let an assistant stay one continuous personality for years, and to remember a person the way
someone who has known them that long would. This bench writes such a history in minutes — a seeded generator,
the same life on every machine — into a ``Store``, consolidates as it goes, and probes the context of a
conversation at chosen years (1, 10 and 30 by default). Nothing calls a model.

The life: small talk on about three days in five (low salience, each with a detail that can be looked for), a few
highlights (a wedding, a child, an accident … high salience, told to the assistant), changes of state (where the
user lives, what they do) and of stated preferences (how they take their coffee, when reminders suit them).

What each probe measures, in the context of one conversation at a budget of characters:

* ``identity`` — the assistant's name and character are in it, the same at every probe;
* ``current`` — the user's present city and work are in it with no question asked, and come first when asked
  (a move or a new job is written as a fact on the user's side, ``Event.facts``; with ``facts=False`` as an
  ordinary record only, which is how the first version of this bench wrote it);
* ``preferences`` — every stated preference shows its latest value, and none an earlier one;
* ``highlights`` — the share of past highlights in it with no question, and when asked about each;
* ``fading`` — the share of small-talk details older than a year still in it (it should be small), and of the
  last week's (it should be large);
* ``size`` — its length, whether it ran over the budget, and how long it took to build.

A model judge can be given to ``run`` (``judge(probe, context_text, expected) -> float``) to score what these
checks cannot, such as whether the assistant sounds like itself. It is a hook only: a judge is a model call, which
is the owner's to approve and to run on their own machine; nothing here calls one.

Run from the repository root: ``python -m benchmarks.continuity`` (``--help`` for the options).
"""
from __future__ import annotations

import random
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

from pygmalion import Persona, Store

from .common import Timer, save

TRAITS = "Patient, precise, brief; dry humour; never pretends to know what it does not."
HIGHLIGHTS = [  # (years in, what happened, a word it is asked about by)
    (0.5, "Got married on a windy beach", "married"),
    (2.3, "A first child, a daughter, was born", "daughter"),
    (5.1, "Finished a doctorate in hydrology", "doctorate"),
    (8.7, "Was badly hurt in a car accident and recovered over a year", "accident"),
    (13.2, "Bought an old vineyard with a friend", "vineyard"),
    (17.9, "The daughter left home for university", "university"),
    (22.4, "Lost a parent after a long illness", "parent"),
    (27.0, "Retired early to restore boats", "boats"),
]
STATES = {  # what the user does and where they live, from a year on
    "city": [(0.0, "Lisbon"), (6.0, "Oslo"), (15.0, "Kyoto"), (24.0, "Porto")],
    "work": [(0.0, "an analyst at a water utility"), (9.0, "a lead engineer at a flood-defence firm"),
             (19.0, "an independent consultant on river basins")],
}
PREFERENCES = {
    "coffee": [(0.0, "black"), (4.0, "oat flat white"), (16.0, "green tea instead")],
    "reminders": [(0.0, "in the morning"), (11.0, "in the evening")],
    "messages": [(0.0, "short"), (20.0, "detailed, with sources")],
}
TOPICS = "weather|a book|the garden|a film|the commute|dinner|a podcast|the neighbours|a museum|football".split("|")
THINGS = "umbrella|kettle|bicycle|notebook|scarf|lamp|teapot|backpack|radio|camera".split("|")
COLOURS = "blue|green|red|yellow|grey|orange|white|black|purple|brown".split("|")


def life(years: float, *, seed: int = 7, start: datetime = datetime(2026, 1, 15, 9),
         days_with_talk: float = 0.6) -> list[dict[str, Any]]:
    """The history, as the operations that write it, in time order: ``{"op": "interact" | "record", "at", ...}``."""
    rng = random.Random(seed)
    ops: list[dict[str, Any]] = []
    end = start + timedelta(days=365.25 * years)

    def at(y: float) -> datetime:
        return start + timedelta(days=365.25 * y, hours=rng.randint(1, 10))

    note = 0
    day = start + timedelta(days=1)
    while day < end:
        if rng.random() < days_with_talk:
            note += 1
            topic, thing = rng.choice(TOPICS), f"{rng.choice(COLOURS)} {rng.choice(THINGS)}"
            ops.append({"op": "interact", "at": day + timedelta(hours=rng.randint(0, 12), minutes=rng.randint(0, 59)),
                        "kind": "chat", "salience": round(rng.uniform(0.05, 0.2), 2), "note": f"note {note}",
                        "text_a": f"Chatted with the user about {topic}; the user mentioned a {thing} (note {note})",
                        "text_b": f"Chatted with the assistant about {topic}; mentioned a {thing} (note {note})"})
        day += timedelta(days=1)
    for y, text, word in HIGHLIGHTS:
        if y < years:
            when = at(y)
            ops.append({"op": "record", "at": when, "persona": "user", "highlight": word,
                        "event": {"kind": "life", "text": text, "salience": 0.95, "valence": 0.6}})
            ops.append({"op": "interact", "at": when + timedelta(days=2), "kind": "news", "salience": 0.85,
                        "highlight": word, "text_a": f"Heard from the user: {text.lower()}",
                        "text_b": f"Told the assistant: {text.lower()}"})
    for name, values in STATES.items():
        for y, value in values:
            if y < years:
                did = f"moved to {value}" if name == "city" else f"started work as {value}"
                ops.append({"op": "interact", "at": at(y), "kind": name, "salience": 0.7, "state": (name, value),
                            "text_a": f"Learned that the user {did}", "text_b": f"{did[0].upper()}{did[1:]}; told the assistant"})
    for topic, values in PREFERENCES.items():
        for y, value in values:
            if y < years:
                ops.append({"op": "record", "at": at(y), "persona": "user", "preference": (topic, value),
                            "event": {"kind": "preference", "text": f"Said that {topic}: {value}", "salience": 0.4,
                                      "preferences": [{"topic": topic, "value": value}]}})
    ops.sort(key=lambda o: o["at"])
    return ops


def write(store: Store, ops: Iterable[dict[str, Any]], start: datetime, *, facts: bool = True) -> None:
    """The assistant and the user, met the day the assistant started, and their history. With ``facts``, a change
    of state is also written as a fact on the user's side."""
    store.add(Persona(id="asst", name="Aide", kind="assistant", born=start.isoformat(), traits=TRAITS))
    store.add(Persona(id="user", name="the user", born="1990-04-12", traits="A synthetic hydrologist."))
    store.meet("asst", "user", at=(start + timedelta(hours=1)).isoformat(), role_a="user", role_b="assistant")
    for i, op in enumerate(ops):
        if op["op"] == "interact":
            said = {"facts_b": [{"topic": op["state"][0], "value": op["state"][1]}]} if facts and "state" in op else {}
            store.interact("asst", "user", at=op["at"].isoformat(), kind=op["kind"], text_a=op["text_a"],
                           text_b=op["text_b"], salience=op["salience"], interaction=f"i{i}", **said)
        else:
            store.record(op["persona"], {**op["event"], "id": f"r{i}", "at": op["at"].isoformat()})


def probe(store: Store, ops: list[dict[str, Any]], moment: datetime, *, budget: int,
          judge: Callable[[str, str, Any], float] | None = None) -> dict[str, Any]:
    """Every measure at ``moment`` (see the module's docstring)."""
    as_of = moment.isoformat()
    past = [o for o in ops if o["at"] < moment]
    t = time.perf_counter()
    ctx = store.context("asst", "user", as_of, max_chars=budget)
    ms = (time.perf_counter() - t) * 1000
    text = ctx["text"]
    out: dict[str, Any] = {}
    out["identity"] = {"name": "Aide" in ctx["speaker_prompt"]["text"], "traits": TRAITS in text}
    current, asked_state = {}, {}
    for name, question in (("city", "where has the user moved"), ("work", "what work has the user started")):
        values = [o["state"][1] for o in past if o.get("state", ("",))[0] == name]
        if values:
            current[name] = values[-1] in text
            lines = _bearing(store.context("asst", "user", as_of, query=question, max_chars=budget))
            asked_state[name] = bool(lines) and values[-1] in lines[0]  # the present one comes first
    out["current"] = current
    out["current_asked"] = asked_state
    prefs_section = ctx["listener_prompt"]["text"].split("## Stated preferences", 1)[-1].split("\n## ", 1)[0]
    latest: dict[str, str] = {}
    stale: dict[str, list[str]] = {}
    for o in past:
        if "preference" in o:
            topic, value = o["preference"]
            if topic in latest:
                stale.setdefault(topic, []).append(latest[topic])
            latest[topic] = value
    out["preferences"] = {"latest_shown": sum(f"- {k}: {v} (" in prefs_section for k, v in latest.items()),
                          "topics": len(latest),
                          "stale_shown": sum(f"- {k}: {v} (" in prefs_section for k, vs in stale.items() for v in vs)}
    words = sorted({o["highlight"] for o in past if "highlight" in o})
    asked = 0
    for word in words:
        found = store.context("asst", "user", as_of, query=word, max_chars=budget)
        asked += any(word in m.lower() for m in _bearing(found))
    out["highlights"] = {"n": len(words), "shown": sum(word in text.lower() for word in words), "found_asked": asked}
    old = [o["note"] for o in past if "note" in o and (moment - o["at"]).days > 365]
    week = [o["note"] for o in past if "note" in o and (moment - o["at"]).days <= 7]
    out["fading"] = {"older_than_a_year": len(old), "older_shown": sum(f"({n})" in text for n in old),
                     "last_week": len(week), "last_week_shown": sum(f"({n})" in text for n in week)}
    out["size"] = {"chars": ctx["chars"], "over_budget": ctx["over_budget"], "ms": round(ms, 1)}
    if judge is not None:  # a model's verdicts, when the owner runs one (see the module's docstring)
        out["judge"] = {"identity": judge("identity", text, {"name": "Aide", "traits": TRAITS}),
                        "current": judge("current", text, {k: v for k, v in current.items()})}
    return out


def _bearing(ctx: dict[str, Any]) -> list[str]:
    """The memories a context's two prompts show for its question, the speaker's first."""
    lines = []
    for key in ("speaker_prompt", "listener_prompt"):
        part = ctx[key]["text"].split("## Bearing on:", 1)
        if len(part) == 2:
            lines += [x for x in part[1].split("\n## ", 1)[0].splitlines()[1:] if x.startswith("- ") and " · " in x]
    return lines


def run(years: float = 30, *, probes: Iterable[float] = (1, 10, 30), seed: int = 7, budget: int = 9000,
        path: str | Path | None = None, judge: Callable[[str, str, Any], float] | None = None,
        progress: Callable[[str], None] | None = None, facts: bool = True) -> dict[str, Any]:
    """Write the life into a store (a file at ``path``, else a temporary one), consolidate up to each probe and
    measure there."""
    start = datetime(2026, 1, 15, 9)
    ops = life(years, seed=seed, start=start)
    timer = Timer()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(path) if path else Path(tmp) / "continuity.db"
        with Store(file) as store:
            write(store, ops, start, facts=facts)
            wrote = timer.seconds()
            if progress:
                progress(f"wrote {len(ops)} operations over {years} years in {wrote}s")
            results = []
            for y in sorted(set(float(p) for p in probes)):
                if y > years:
                    continue
                moment = start + timedelta(days=365.25 * y)
                t = Timer()
                written = len(store.consolidate(moment.isoformat()))
                result = {"year": y, **probe(store, ops, moment, budget=budget, judge=judge)}
                result["consolidated"] = {"summaries": written, "seconds": t.seconds()}
                results.append(result)
                if progress:
                    progress(f"year {y}: {result}")
            size = file.stat().st_size
            summaries = len(store.summaries)
    return {"years": years, "seed": seed, "budget": budget, "facts": facts, "operations": len(ops),
            "interactions": sum(o["op"] == "interact" for o in ops), "write_seconds": wrote,
            "summaries": summaries, "file_mb": round(size / 1e6, 1), "probes": results, "seconds": timer.seconds()}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m benchmarks.continuity", description=__doc__.splitlines()[0])
    ap.add_argument("--years", type=float, default=30)
    ap.add_argument("--probes", default="1,10,30")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--budget", type=int, default=9000, help="characters of context")
    ap.add_argument("--no-facts", action="store_true", help="write a change of state as an ordinary record only")
    ap.add_argument("--label", default="offline")
    args = ap.parse_args(argv)
    result = run(args.years, probes=[float(x) for x in args.probes.split(",")], seed=args.seed, budget=args.budget,
                 progress=lambda m: print(m, flush=True), facts=not args.no_facts)
    print(json.dumps({k: v for k, v in result.items() if k != "probes"}))
    print("wrote", save(f"continuity-{args.label}", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
