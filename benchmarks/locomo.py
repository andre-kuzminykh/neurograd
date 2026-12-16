"""LoCoMo (Maharana et al., ACL 2024, arXiv 2402.17753): Pygmalion's memory on very long conversations, offline.

Ten conversations between two people, 19 to 32 sessions over months, 369 to 689 turns each, and 1,986 questions
whose answers are in particular turns (the dataset's ``evidence``). Each conversation becomes two Pygmalion
personas who have met; each turn is an interaction recorded on both sides at its session's date, with the words
as its quote and, as its text, the same words in the third person by a fixed rule (``third_person``, a stand-in
for the record a model would write) and the caption of a photo shared. The questions are asked a day after the
last session, from the first speaker's memory.

**What is measured** is whether the turns that answer a question reach the model, not the answer:

* ``search`` — the share of a question's evidence turns among the top k a search returns (recall@k), and how
  often all of them are (complete@k): the most recent turns (``recency``), Pygmalion's own search
  (``pygmalion``: words × recency × salience, ``Persona.recall``), Neuronium's search of the passages
  (``host``: BM25 among the persona's passages, and vectors with an embedding model), and Pygmalion's search
  with the host's ranking taken in (``pygmalion+host``, what a persona-time prompt uses).
* ``prompt`` — the share of evidence turns whose text is in the persona-time prompt at a budget of characters: the
  pyramid of summaries alone (``pyramid``: the same prompt for every question), with the question searched
  (``pyramid+query``), and searched through the host as well (``pyramid+query+host``).

No model answers here and no judge scores an answer, so these are **not** comparable with the accuracy, F1 or
LLM-judge scores memory systems report on LoCoMo; they say how much of the evidence an answering model would be
shown. An answer score needs a model run, which is the owner's to approve and to run on their machine.

The categories are numbered in the data; they are read as 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop,
5 adversarial (a question about the wrong speaker), the reading their questions bear out. ``1-4`` leaves out the
adversarial ones, as most papers do. A few evidence references in the data are malformed (``D:11:26``,
``D8:6; D9:17``); they are repaired when the turn they name is unambiguous and dropped otherwise, and a question
left with no evidence is not scored (both counts are in the result).

The data is downloaded on first use from the authors' repository (CC BY-NC 4.0) into the cache; it is never
committed. Run from the repository root: ``python -m benchmarks.locomo``.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

from pygmalion import Index, Memory, Persona, Selfhood, passages, persona_time_prompt
from pygmalion._text import clip

from .common import CACHE, Timer, engine_env, fetch, save
from .metrics import complete_at_k, mean_ci, recall_at_k

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
KS = (5, 10, 25, 50)
BUDGETS = (4000, 8000, 16000)
SEARCHES = ("recency", "pygmalion", "host", "pygmalion+host")
PROMPTS = ("pyramid", "pyramid+query", "pyramid+query+host")
_REF = re.compile(r"D(\d+):(\d+)")


def load(path: str | Path | None = None) -> list[dict[str, Any]]:
    """The ten conversations, as released (downloaded into the cache unless ``path`` names a copy)."""
    file = Path(path) if path else fetch(URL, CACHE / "locomo" / "locomo10.json")
    return json.loads(file.read_text(encoding="utf-8"))


def when(text: str) -> datetime:
    """A session's date as the data writes it: ``1:56 pm on 8 May, 2023``."""
    return datetime.strptime(" ".join(text.split()), "%I:%M %p on %d %B, %Y")


def evidence(refs: Iterable[str], turns: Iterable[str]) -> list[str]:
    """A question's evidence as turn ids of the conversation; malformed references are repaired when the turn
    they name exists (``D:11:26`` → ``D11:26``, ``D8:6; D9:17`` → both), and dropped otherwise."""
    known = set(turns)
    out: list[str] = []
    for ref in refs:
        found = [f"D{s}:{t}" for s, t in _REF.findall(str(ref).replace("D:", "D"))]
        out += [x for x in found if x in known and x not in out]
    return out


def sessions(conversation: dict[str, Any]) -> list[tuple[datetime, list[dict[str, Any]]]]:
    """The sessions in order, each with its date and its turns."""
    numbers = sorted(int(k.split("_")[1]) for k in conversation if re.fullmatch(r"session_\d+", k))
    return [(when(conversation[f"session_{n}_date_time"]), conversation[f"session_{n}"]) for n in numbers]


_CONTRACTED = re.compile(r"\b(I|we|you)(['’])(m|re|ve|ll|d)\b", re.IGNORECASE)
_VERBS = {"m": "is", "re": "are", "ve": "have", "ll": "will", "d": "would"}


def third_person(words: str, speaker: str, listener: str) -> str:
    """The speaker's words turned into the third person by a fixed rule: I, me, my → the speaker's name; you,
    your → the listener's; we, our → both. A stand-in for the third-person record a model writes at intake; the
    words themselves are kept as the record's quote."""
    both = f"{speaker} and {listener}"

    def contracted(m: re.Match[str]) -> str:
        who = {"i": speaker, "we": both, "you": listener}[m.group(1).lower()]
        verb = _VERBS[m.group(3).lower()]
        return f"{who} {({'are': 'is', 'have': 'has'}.get(verb, verb)) if who != both else verb}"

    names = {"i": speaker, "me": speaker, "myself": speaker, "my": f"{speaker}'s", "mine": f"{speaker}'s",
             "we": both, "us": both, "our": f"{both}'s", "ours": f"{both}'s", "ourselves": both,
             "you": listener, "your": f"{listener}'s", "yours": f"{listener}'s", "yourself": listener,
             "yourselves": listener}

    def word(m: re.Match[str]) -> str:
        w = m.group(0)
        return w if w.isupper() and len(w) > 1 else names.get(w.lower(), w)  # an acronym (US, ME) stays

    return re.sub(r"\b[A-Za-z]+\b", word, _CONTRACTED.sub(contracted, words))


def turn_record(turn: dict[str, Any], listener: str) -> tuple[str, str]:
    """A turn as a record's text (third person, with the caption of a photo shared) and its quote (the words)."""
    words = " ".join(str(turn.get("text") or "").split())
    text = f"{turn['speaker']} to {listener}: {third_person(words, turn['speaker'], listener)}"
    if turn.get("blip_caption"):
        text += f" [shares a photo: {turn['blip_caption']}]"
    return text, words


def build(sample: dict[str, Any]) -> dict[str, Any]:
    """A conversation as two personas who met at its first session: ``{"memory", "as_of", "turns", "questions",
    "dropped"}``. Each turn is one interaction, on both sides, at its session's time (a turn every 30 seconds)."""
    conv = sample["conversation"]
    ordered = sessions(conv)
    first, last = ordered[0][0], ordered[-1][0]
    turns: dict[str, dict[str, Any]] = {}
    events: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}
    names = {conv["speaker_a"]: conv["speaker_b"], conv["speaker_b"]: conv["speaker_a"]}
    for start, session in ordered:
        for i, turn in enumerate(session):
            at = (start + timedelta(seconds=30 * i)).isoformat()
            text, words = turn_record(turn, names.get(turn["speaker"], "the other"))
            turns[turn["dia_id"]] = {"text": text, "at": at, "speaker": turn["speaker"]}
            for side, other in (("a", "b"), ("b", "a")):
                events[side].append({"id": turn["dia_id"], "at": at, "kind": "dialogue", "text": text,
                                     "quote": words, "people": [other], "interaction": turn["dia_id"],
                                     "salience": 0.5})
    born = f"{first.year - 30}-01-01"  # the data gives no ages: a placeholder that changes no ranking here
    personas = [Persona.from_dict({"id": side, "name": conv[f"speaker_{side}"], "born": born, "events": events[side],
                                   "relations": [{"id": other, "role": "friend", "persona": other,
                                                  "start": first.isoformat()}]})
                for side, other in (("a", "b"), ("b", "a"))]
    questions, dropped = [], 0
    for i, qa in enumerate(sample["qa"]):
        gold = evidence(qa.get("evidence") or [], turns)
        if not gold:
            dropped += 1
            continue
        questions.append({"id": f"{sample.get('sample_id', '')}#{i}", "category": int(qa["category"]),
                          "question": str(qa["question"]), "evidence": gold,
                          "answer": None if qa.get("answer") is None else str(qa["answer"])})
    return {"memory": Memory(personas), "as_of": (last + timedelta(days=1)).isoformat(), "turns": turns,
            "questions": questions, "dropped": dropped}


def shown(prompt_text: str, record_text: str) -> bool:
    """Whether a record's text is in a prompt: its first 60 characters, which a prompt's clipping keeps (a record
    is clipped at 90 characters in a summary and at 120 in a person's line)."""
    return clip(record_text, 400)[:60].rstrip() in prompt_text


def run(samples: list[dict[str, Any]], *, ks: Iterable[int] = KS, budgets: Iterable[int] = BUDGETS,
        embedder: Any = None, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Every measure over ``samples`` (conversations in LoCoMo's format)."""
    from neuronium.data.passages import SqlitePassages  # the host's search, offered as a host would offer it

    ks, budgets = sorted(set(int(k) for k in ks)), sorted(set(int(b) for b in budgets))
    kmax = max(ks)
    rows: list[dict[str, Any]] = []
    stats = {"conversations": 0, "turns": 0, "questions": 0, "dropped": 0, "summaries": 0}
    timer = Timer()
    for sample in samples:
        conv = build(sample)
        memory, as_of = conv["memory"], conv["as_of"]
        memory.consolidate(as_of)
        a = memory.persona("a")
        host = SqlitePassages(":memory:", embedder)
        ns = f"locomo/{sample.get('sample_id', stats['conversations'])}"
        host.index(ns, passages(a))
        index = Index(host, ns)
        recent = [e.id for e in sorted(a.known(as_of), key=lambda e: (e.begins, e.id), reverse=True)]
        alone, helped = Selfhood(a), Selfhood(a, retriever=index)
        pyramid = {b: persona_time_prompt(a, as_of, summaries=memory.summaries, max_chars=b)["text"] for b in budgets}
        for q in conv["questions"]:
            gold = set(q["evidence"])
            ranked = {"recency": recent,
                      "pygmalion": [m["event"] for m in alone.search(as_of, q["question"], kmax)],
                      "host": [h["id"] for h in host.search(ns, q["question"], owner="a", k=kmax)],
                      "pygmalion+host": [m["event"] for m in helped.search(as_of, q["question"], kmax)]}
            row: dict[str, Any] = {"id": q["id"], "category": q["category"], "n": len(gold)}
            for name, ids in ranked.items():
                for k in ks:
                    row[f"search/{name}/recall@{k}"] = recall_at_k(ids, gold, k)
                    row[f"search/{name}/complete@{k}"] = complete_at_k(ids, gold, k)
            for b in budgets:
                k_query = max(5, b // 800)  # a larger budget shows more of what the search found
                texts = {"pyramid": pyramid[b],
                         "pyramid+query": persona_time_prompt(a, as_of, query=q["question"], k_query=k_query,
                                                              summaries=memory.summaries, max_chars=b)["text"],
                         "pyramid+query+host": persona_time_prompt(a, as_of, query=q["question"], k_query=k_query,
                                                                   summaries=memory.summaries, max_chars=b,
                                                                   retriever=index)["text"]}
                for name, text in texts.items():
                    found = sum(1 for t in gold if shown(text, conv["turns"][t]["text"]))
                    row[f"prompt/{name}/recall@{b}"] = found / len(gold)
            rows.append(row)
        host.close()
        stats["conversations"] += 1
        stats["turns"] += len(conv["turns"])
        stats["questions"] += len(conv["questions"])
        stats["dropped"] += conv["dropped"]
        stats["summaries"] += len(memory.summaries)
        if progress:
            progress(f"{ns}: {len(conv['turns'])} turns, {len(conv['questions'])} questions, {timer.seconds()}s")
    return {**stats, "ks": ks, "budgets": budgets, "results": summarize(rows), "seconds": timer.seconds(),
            "embedder": "offline (BM25 only)" if embedder is None else type(embedder).__name__}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Each measure over the questions of categories 1-4 (mean, bootstrap 95% interval), and its mean per category
    and over all five."""
    keys = [k for k in (rows[0] if rows else {}) if "/" in k]
    out: dict[str, Any] = {}
    for key in keys:
        main = [r[key] for r in rows if r["category"] != 5]
        cell: dict[str, Any] = {"1-4": mean_ci(main, n_boot=1000)}
        for cat, name in CATEGORIES.items():
            vals = [r[key] for r in rows if r["category"] == cat]
            cell[f"{cat} {name}"] = {"mean": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals)}
        every = [r[key] for r in rows]
        cell["all"] = {"mean": round(sum(every) / len(every), 4) if every else None, "n": len(every)}
        out[key] = cell
    return out


def table(result: dict[str, Any]) -> str:
    """The headline numbers as a Markdown table: recall over categories 1-4."""
    res = result["results"]
    lines = ["| measure | " + " | ".join(f"@{k}" for k in result["ks"]) + " |",
             "|---|" + "---|" * len(result["ks"])]
    for name in SEARCHES:
        cells = [f"{res[f'search/{name}/recall@{k}']['1-4']['mean']:.3f}" for k in result["ks"]]
        lines.append(f"| search: {name} | " + " | ".join(cells) + " |")
    lines += ["", "| prompt | " + " | ".join(f"{b} chars" for b in result["budgets"]) + " |",
              "|---|" + "---|" * len(result["budgets"])]
    for name in PROMPTS:
        cells = [f"{res[f'prompt/{name}/recall@{b}']['1-4']['mean']:.3f}" for b in result["budgets"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.locomo", description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="a local copy of locomo10.json (default: download into the cache)")
    ap.add_argument("--limit", type=int, default=None, help="conversations (default: all ten)")
    ap.add_argument("--start", type=int, default=0, help="skip this many conversations first (5: the held-out half)")
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--config", default=None, help="a JSON file with Neuronium's \"embeddings\" config: the host "
                                                   "ranks with that model's vectors too")
    ap.add_argument("--label", default="offline", help="a name for the configuration, kept with the result")
    args = ap.parse_args(argv)
    samples = load(args.data)[args.start:][:args.limit]
    embedder = None
    if args.config:
        from neuronium.models.embed import build_embedder

        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")).get("embeddings") or {}
        env = engine_env()  # only the variables named in NEURONIUM_BENCH_PASS_ENV
        embedder = build_embedder(cfg, lambda name: env.get(name, ""))
        if getattr(embedder, "offline", False):
            embedder = None
    result = run(samples, ks=[int(x) for x in args.ks.split(",")], budgets=[int(x) for x in args.budgets.split(",")],
                 embedder=embedder, progress=lambda m: print(m, flush=True))
    data = Path(args.data) if args.data else CACHE / "locomo" / "locomo10.json"
    result["first"] = args.start
    result["data"] = {"url": URL, "sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "licence": "CC BY-NC 4.0"}
    print(table(result))
    print("wrote", save(f"locomo-{args.label}", result))
    return 0


__all__ = ["load", "build", "evidence", "run", "summarize", "table"]

if __name__ == "__main__":
    raise SystemExit(main())
