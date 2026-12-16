"""LoCoMo answers: a model answers each question from what Pygmalion shows it, and the answer is scored.

``benchmarks.locomo`` measures whether the evidence reaches the model; this measures the answer. Each question of
categories 1–4 (``--categories`` to change) is put to a model with one of three contexts:

* ``pygmalion`` — the persona-time prompt of the first speaker as of a day after the last session, searched with
  the question, at a budget of characters (``--budget``, 8,000 by default);
* ``pygmalion+host`` — the same, with Neuronium's search of the passages taken in (BM25 offline; vectors too with
  ``--config``, as ``benchmarks.locomo``);
* ``full`` — the whole conversation, session by session with its date, as the dataset's authors gave it to their
  models (cut from the start to ``--full-chars`` when given, the latest kept): the long-context baseline.

**Scoring is the authors'** (``task_eval/evaluation.py`` in their repository): the answer and the gold answer are
normalized (lower case; punctuation, commas and the words a, an, the, and dropped), each word Porter-stemmed, and
their token F1 taken; for a multi-hop question (category 1) each comma-separated part of the gold answer is matched
with the best part of the answer and the scores averaged; for category 3 only the gold answer before ``;`` counts.
Adversarial questions (category 5) score 1 when the answer says "no information available" or "not mentioned".
The stemmer is NLTK's ``PorterStemmer``, the one the authors used: without ``nltk`` installed the words are not
stemmed, and the result says so (``"stemmer": "none"``) — such an F1 is lower and not comparable.

The question is asked as the authors asked it (``QA_PROMPT``; for a temporal question, the hint to answer with an
approximate date from the dates shown). An optional **judge** (``--judge-model``) marks each answer CORRECT or
WRONG against the gold answer with the prompt in ``JUDGE``, which is this harness's own: judges' scores depend on
their prompt and model, so a judge score here is comparable only with one from the same prompt and judge.

**The model is the owner's.** Any OpenAI-compatible server: ``--base-url`` (``http://127.0.0.1:8000/v1`` for a local
vLLM, ``http://127.0.0.1:11434/v1`` for Ollama) and ``--model``. A key, when the server asks for one, is read from
the environment variable named by ``--key-env``, never from the command line. Nothing is sent anywhere else. The
answers are written to the cache (they quote the dataset, CC BY-NC 4.0, so they are not committed); the scores, with
no text of the data, to ``benchmarks/results/locomo-qa-<label>.json``.

Run from the repository root::

    python -m benchmarks.locomo_qa --base-url http://127.0.0.1:8000/v1 --model <served model> --limit 1
"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

from pygmalion import Index, passages, persona_time_prompt

from .common import CACHE, Timer, save
from .locomo import CATEGORIES, URL, build, load, sessions
from .metrics import mean_ci

CONTEXTS = ("pygmalion", "pygmalion+host", "full")
QA_PROMPT = ("Based on the above context, write an answer in the form of a short phrase for the following question. "
             "Answer with exact words from the context whenever possible.\n\nQuestion: {} Short answer:")
QA_PROMPT_CAT_5 = "Based on the above context, answer the following question.\n\nQuestion: {} Short answer:"
TEMPORAL = " Use the dates in the context to answer with an approximate date."
JUDGE = ("You grade an answer to a question about a long conversation against the gold answer. The answer is CORRECT "
         "when it means the same as the gold answer, even if worded differently, longer, or a date written another "
         "way that names the same day, month or year; it is WRONG when it misses or contradicts what the gold answer "
         "says.\n\nQuestion: {question}\nGold answer: {gold}\nAnswer: {answer}\n\nReply with one word: CORRECT or "
         "WRONG.")

Complete = Callable[[str], str]  # a prompt in, the model's text out


# == the authors' scoring ===============================================================================================

def stemmer() -> tuple[str, Callable[[str], str]]:
    """NLTK's Porter stemmer, which the authors' scoring uses; without ``nltk``, no stemming (and the name says so)."""
    try:
        from nltk.stem import PorterStemmer  # type: ignore[import-not-found]
    except ImportError:
        return "none", lambda w: w
    return "porter (nltk)", PorterStemmer().stem


def normalize(text: str) -> str:
    """As the authors normalize an answer: commas removed, lower case, punctuation dropped, the words a, an, the
    and and dropped, white space collapsed."""
    text = str(text).replace(",", "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return " ".join(text.split())


def f1_score(prediction: str, gold: str, stem: Callable[[str], str]) -> float:
    """Token F1 of two answers, normalized and stemmed."""
    p = [stem(w) for w in normalize(prediction).split()]
    g = [stem(w) for w in normalize(gold).split()]
    same = sum((Counter(p) & Counter(g)).values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def score(category: int, prediction: str, gold: str | None, stem: Callable[[str], str]) -> float:
    """A question's score by its category, as the authors score it."""
    if category == 5:
        said = prediction.lower()
        return float("no information available" in said or "not mentioned" in said)
    gold = str(gold or "")
    if category == 3:
        gold = gold.split(";")[0].strip()
    if category == 1:
        parts = [x.strip() for x in prediction.split(",")]
        wanted = [x.strip() for x in gold.split(",")]
        return sum(max(f1_score(p, g, stem) for p in parts) for g in wanted) / len(wanted)
    return f1_score(prediction, gold, stem)


def verdict(text: str) -> float | None:
    """A judge's reply as 1 (CORRECT), 0 (WRONG) or None (neither)."""
    words = re.findall(r"[A-Z]+", text.upper())
    if "CORRECT" in words and "WRONG" not in words:
        return 1.0
    if "WRONG" in words and "CORRECT" not in words:
        return 0.0
    return None


# == the contexts =======================================================================================================

def transcript(sample: dict[str, Any], max_chars: int | None = None) -> str:
    """The whole conversation as the authors gave it to a model, the latest kept when cut to ``max_chars``."""
    conv = sample["conversation"]
    head = (f"Below is a conversation between two people: {conv['speaker_a']} and {conv['speaker_b']}. The "
            "conversation takes place over multiple days and the date of each conversation is written at the "
            "beginning of the conversation.\n\n")
    parts = []
    for n, (_, turns) in zip(_numbers(conv), sessions(conv)):
        lines = [f"{t['speaker']} said, \"{t.get('text', '')}\""
                 + (f" and shared {t['blip_caption']}." if t.get("blip_caption") else "") for t in turns]
        parts.append(f"DATE: {conv[f'session_{n}_date_time']}\nCONVERSATION:\n" + "\n".join(lines))
    body = "\n\n".join(parts)
    if max_chars is not None and len(head) + len(body) > max_chars:
        body = body[len(body) - max(0, max_chars - len(head)):]
    return head + body


def _numbers(conv: dict[str, Any]) -> list[int]:
    return sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k))


def question_text(q: dict[str, Any]) -> str:
    """The question put to the model, with the authors' prompt."""
    if q["category"] == 5:
        return QA_PROMPT_CAT_5.format(q["question"])
    return QA_PROMPT.format(q["question"] + (TEMPORAL if q["category"] == 2 else ""))


# == the run ============================================================================================================

def run(samples: list[dict[str, Any]], answer: Complete, *, context: str = "pygmalion", budget: int = 8000,
        categories: Iterable[int] = (1, 2, 3, 4), per_conversation: int | None = None, judge: Complete | None = None,
        full_chars: int | None = None, embedder: Any = None, workers: int = 4,
        progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Every question of ``categories`` (the first ``per_conversation`` of each conversation when given) answered
    by ``answer`` from ``context``, scored, and judged by ``judge`` when given. Returns the summary and the rows."""
    if context not in CONTEXTS:
        raise ValueError(f"the context is one of {', '.join(CONTEXTS)}, not {context!r}")
    wanted = {int(c) for c in categories}
    name, stem = stemmer()
    rows: list[dict[str, Any]] = []
    timer = Timer()
    for sample in samples:
        conv = build(sample)
        memory, as_of = conv["memory"], conv["as_of"]
        questions = [q for q in conv["questions"] if q["category"] in wanted][:per_conversation]
        if not questions:
            continue
        index = host = None
        if context != "full":
            memory.consolidate(as_of)
        if context == "pygmalion+host":
            from neuronium.data.passages import SqlitePassages

            host = SqlitePassages(":memory:", embedder)
            ns = f"locomo/{sample.get('sample_id', len(rows))}"
            host.index(ns, passages(memory.persona("a")))
            index = Index(host, ns)
        whole = transcript(sample, full_chars) if context == "full" else None

        def shown(q: dict[str, Any]) -> str:
            if whole is not None:
                return whole
            return persona_time_prompt(memory.persona("a"), as_of, query=q["question"], k_query=max(5, budget // 800),
                                       summaries=memory.summaries, max_chars=budget, retriever=index)["text"]

        prompts = [shown(q) + "\n\n" + question_text(q) for q in questions]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            said = list(pool.map(answer, prompts))
            judged: list[float | None] = [None] * len(questions)
            if judge is not None:
                asks = [JUDGE.format(question=q["question"], gold=q["answer"], answer=a) for q, a in zip(questions, said)]
                judged = [verdict(t) for t in pool.map(judge, asks)]
        for q, a, j, p in zip(questions, said, judged, prompts):
            rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "gold": q["answer"],
                         "answer": a, "f1": round(score(q["category"], a, q["answer"], stem), 4), "judge": j,
                         "context_chars": len(p)})
        if host is not None:
            host.close()
        if progress:
            progress(f"{sample.get('sample_id', '?')}: {len(questions)} questions, {timer.seconds()}s")
    return {"context": context, "budget": None if context == "full" else budget, "full_chars": full_chars,
            "categories": sorted(wanted), "questions": len(rows), "stemmer": name,
            "judge": "this harness's JUDGE prompt" if judge is not None else None,
            "results": summarize(rows), "seconds": timer.seconds(), "rows": rows}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """F1 (and the judge's share of CORRECT, when it judged) over all the questions asked, with a bootstrap 95%
    interval, and per category; the judge's unreadable replies are counted, not scored."""
    out: dict[str, Any] = {}
    for key in ("f1", "judge"):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            continue
        cell: dict[str, Any] = {"all": mean_ci(vals, n_boot=1000)}
        for cat, label in CATEGORIES.items():
            these = [r[key] for r in rows if r["category"] == cat and r[key] is not None]
            if these:
                cell[f"{cat} {label}"] = {"mean": round(sum(these) / len(these), 4), "n": len(these)}
        if key == "judge":
            cell["unreadable"] = sum(1 for r in rows if r["judge"] is None)
        out[key] = cell
    out["context_chars"] = round(sum(r["context_chars"] for r in rows) / len(rows)) if rows else 0
    return out


def table(result: dict[str, Any]) -> str:
    res = result["results"]
    head = ["| measure | all | " + " | ".join(f"{c} {CATEGORIES[c]}" for c in result["categories"]) + " |",
            "|---|---|" + "---|" * len(result["categories"])]
    for key in ("f1", "judge"):
        if key in res:
            cells = [f"{res[key][f'{c} {CATEGORIES[c]}']['mean']:.3f}" if f"{c} {CATEGORIES[c]}" in res[key] else "—"
                     for c in result["categories"]]
            head.append(f"| {key} | {res[key]['all']['mean']:.3f} | " + " | ".join(cells) + " |")
    return "\n".join(head)


def client(base_url: str, model: str, key: str = "", *, max_tokens: int = 256, timeout: float = 300.0) -> Complete:
    """A prompt → text function over an OpenAI-compatible server (Neuronium's client: retries, and the
    ``<think>`` blocks of local reasoning models dropped), at temperature 0."""
    from neuronium.models.base import Message, ModelRequest
    from neuronium.models.openai_compat import OpenAICompatModel

    m = OpenAICompatModel(model, base_url, key, timeout=timeout, json_mode=False, max_tokens=max_tokens,
                          temperature=0.0)

    def complete(prompt: str) -> str:
        return m.complete(ModelRequest(messages=[Message("user", prompt)], purpose="locomo-qa")).text.strip()
    return complete


def main(argv: list[str] | None = None) -> int:
    import argparse
    import hashlib
    import os

    ap = argparse.ArgumentParser(prog="python -m benchmarks.locomo_qa", description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True, help="the OpenAI-compatible server, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="the model's name as the server serves it")
    ap.add_argument("--key-env", default="", help="the environment variable holding the server's key, if any")
    ap.add_argument("--context", default="pygmalion", choices=CONTEXTS)
    ap.add_argument("--budget", type=int, default=8000, help="characters of the persona-time prompt")
    ap.add_argument("--full-chars", type=int, default=None, help="cut the full transcript to this many characters")
    ap.add_argument("--categories", default="1,2,3,4")
    ap.add_argument("--limit", type=int, default=None, help="conversations (default: all ten)")
    ap.add_argument("--per-conversation", type=int, default=None, help="questions per conversation (default: all)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4, help="questions in flight at once")
    ap.add_argument("--judge-model", default=None, help="a judge model (default: no judge)")
    ap.add_argument("--judge-base-url", default=None, help="the judge's server (default: --base-url)")
    ap.add_argument("--judge-key-env", default=None, help="the judge's key variable (default: --key-env)")
    ap.add_argument("--config", default=None, help="Neuronium's embeddings config for pygmalion+host, as locomo")
    ap.add_argument("--data", default=None, help="a local copy of locomo10.json")
    ap.add_argument("--label", default="local")
    args = ap.parse_args(argv)
    key = os.environ.get(args.key_env, "") if args.key_env else ""
    answer = client(args.base_url, args.model, key, max_tokens=args.max_tokens)
    judge = None
    if args.judge_model:
        jkey_env = args.judge_key_env if args.judge_key_env is not None else args.key_env
        judge = client(args.judge_base_url or args.base_url, args.judge_model,
                       os.environ.get(jkey_env, "") if jkey_env else "", max_tokens=16)
    embedder = None
    if args.config:
        from neuronium.models.embed import build_embedder

        from .common import engine_env

        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")).get("embeddings") or {}
        env = engine_env()
        embedder = build_embedder(cfg, lambda name: env.get(name, ""))
        if getattr(embedder, "offline", False):
            embedder = None
    samples = load(args.data)[:args.limit]
    result = run(samples, answer, context=args.context, budget=args.budget,
                 categories=[int(c) for c in args.categories.split(",")], per_conversation=args.per_conversation,
                 judge=judge, full_chars=args.full_chars, embedder=embedder, workers=args.workers,
                 progress=lambda m: print(m, flush=True))
    rows = result.pop("rows")
    answers = CACHE / "locomo-qa" / f"{args.label}.jsonl"
    answers.parent.mkdir(parents=True, exist_ok=True)
    answers.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    data = Path(args.data) if args.data else CACHE / "locomo" / "locomo10.json"
    result.update({"model": args.model, "judge_model": args.judge_model, "conversations": len(samples),
                   "data": {"url": URL, "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                            "licence": "CC BY-NC 4.0"}})
    print(table(result))
    print("answers in", answers)
    print("wrote", save(f"locomo-qa-{args.label}", result))
    return 0


__all__ = ["run", "score", "f1_score", "normalize", "verdict", "transcript", "question_text", "summarize", "client"]

if __name__ == "__main__":
    raise SystemExit(main())
