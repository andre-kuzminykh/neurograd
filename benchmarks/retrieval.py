"""Passage retrieval on the HippoRAG 2 question sets: MuSiQue, 2WikiMultiHopQA, HotpotQA (multi-hop) and
PopQA, NQ (single-hop: the control — a step that helps multi-hop questions must not cost simple ones).

The data are the 1,000 questions and the merged passage corpus per set that HippoRAG 2 (arXiv 2502.14802)
released on the Hugging Face Hub (``osunlp/HippoRAG_2``). Each passage is ingested into a fresh Neuronium data
graph as its own document, the way a folder of files is. Then, per question, four retrievers rank passages:

* ``bm25`` — Okapi BM25 over the passages (the shared baseline, same tokenizer and stemmer);
* ``hybrid`` — Neuronium's search: BM25 and the embedding channel fused by reciprocal rank;
* ``walk`` — the hybrid hits, then a personalized-PageRank walk over the entities they mention: the retrieval
  step with links by name turned off (``memory.links: false``);
* ``graphrag`` — Neuronium's retrieval step as it ships (``GraphRAG.retrieve``), which is what an ``ask`` starts
  from: the walk, then links by name — the documents the question names by title, and, when it names one, those
  the best passages name (``data/links.py``). ``graphrag`` against ``walk`` is what the links add.

Without a model, the embedding channel is the offline hashing embedder (lexical) and entities come from the
capitalised-phrase heuristic: this measures the offline floor. A run with an embedding model and an extraction
model (``--config``) measures what the graph adds on top of real embeddings — the number HippoRAG 2 reports.

Metric: recall@k of the gold supporting passages, averaged over questions, as in HippoRAG 2; plus complete@k
(every gold passage in the top k) and the paired difference from BM25 (and, for ``graphrag``, from ``walk``) with
a bootstrap interval. The design of the links was chosen on the dev fifth (``common.is_dev``); the ``test`` block
reports the other four fifths.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from .bm25 import BM25
from .common import CACHE, RESULTS, Timer, engine_env, environment, hf_file, is_dev, read_json, save
from .metrics import complete_at_k, mean_ci, paired_diff_ci, recall_at_k

SETS = {"musique": "musique", "2wiki": "2wikimultihopqa", "hotpotqa": "hotpotqa", "popqa": "popqa", "nq": "nq_rear"}
MULTI_HOP = ("musique", "2wiki", "hotpotqa")
KS = (2, 5, 10)
SYSTEMS = ("bm25", "hybrid", "walk", "graphrag")
REPO = "osunlp/HippoRAG_2"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _listish(value: Any) -> Any:
    """Some fields are stored as the text of a Python literal; read it without evaluating code."""
    if isinstance(value, str):
        import ast

        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def load(name: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """``(questions, corpus)``; each question carries ``gold``: the indexes of its supporting passages."""
    stem = SETS[name]
    questions = read_json(hf_file(REPO, f"{stem}.json"))
    corpus = read_json(hf_file(REPO, f"{stem}_corpus.json"))
    by_text: dict[str, int] = {}
    by_title: dict[str, list[int]] = {}
    for i, p in enumerate(corpus):
        by_text.setdefault(_norm(p["title"]) + "\n" + _norm(p["text"]), i)
        by_title.setdefault(_norm(p["title"]), []).append(i)
    out = []
    for q in questions:
        gold: set[int] = set()
        missing = 0
        if name in ("musique", "popqa", "nq"):  # supporting paragraphs are given whole: found by title and text
            paras = _listish(q.get("paragraphs") or q.get("contexts") or [])
            for para in paras:
                if para.get("is_supporting"):
                    text = para.get("paragraph_text", para.get("text", ""))
                    idx = by_text.get(_norm(para["title"]) + "\n" + _norm(text))
                    if idx is None:
                        missing += 1
                    else:
                        gold.add(idx)
            if name == "musique":
                answers = [q["answer"]] + list(_listish(q.get("answer_aliases")) or [])
            elif name == "popqa":
                answers = list(_listish(q.get("possible_answers")) or [q.get("obj", "")])
            else:
                answers = list(_listish(q.get("reference")) or [])
        else:
            for title in {t for t, _ in _listish(q["supporting_facts"])}:
                hits = by_title.get(_norm(title))
                if hits:
                    gold.update(hits)
                else:
                    missing += 1
            answers = [q["answer"]]
        qid = q.get("id") or q.get("_id") or hashlib.sha256(q["question"].encode()).hexdigest()[:16]  # NQ: none
        out.append({"id": qid, "question": q["question"], "answers": answers,
                    "gold": sorted(gold), "missing_gold": missing})
    return out, corpus


def build_engine(name: str, corpus: list[dict[str, str]], *, label: str = "offline",
                 config: dict[str, Any] | None = None):
    """An engine whose data graph holds the corpus, one document per passage (source ``p<i>``).

    The graph is built once per set and configuration and kept in the cache (``graphs/<set>-<label>``), so the
    question-answering pilot asks the same graph this benchmark measured. An interrupted build resumes: a passage
    already ingested is skipped by its hash."""
    from neuronium import Engine

    folder = CACHE / "graphs" / f"{name}-{label}"
    folder.mkdir(parents=True, exist_ok=True)
    e = Engine(folder, config=merged_config(config), env=engine_env())
    marker = folder / "complete.json"
    if not marker.exists():
        for i, p in enumerate(corpus):
            e.ingestor.ingest_text(p["text"], source=f"p{i}", title=p["title"], embed=False)
        e.graph.embed_missing()
        e.graph.flush()
        marker.write_text(json.dumps({"passages": len(corpus), "graph": e.graph.stats()}), encoding="utf-8")
    return e


def merged_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Heuristic entities unless the configuration names an extraction model; the rest as given."""
    cfg: dict[str, Any] = {"ingest": {"extract": "heuristic"}}
    for key, value in (config or {}).items():
        cfg[key] = {**cfg.get(key, {}), **value} if isinstance(value, dict) else value
    return cfg


def passage_ranking(hits: list[dict[str, Any]]) -> list[int]:
    """Chunk hits → passage indexes, first occurrence first (a long passage may come back as several chunks)."""
    seen: dict[int, None] = {}
    for h in hits:
        src = str(h.get("source") or "")
        if src.startswith("p") and src[1:].isdigit():
            seen.setdefault(int(src[1:]), None)
    return list(seen)


def run(name: str, *, limit: int | None = None, config: dict[str, Any] | None = None,
        label: str = "offline", progress: Any = None) -> dict[str, Any]:
    questions, corpus = load(name)
    if limit:
        questions = questions[:limit]
    t = Timer()
    docs = [f"{p['title']}\n{p['text']}" for p in corpus]
    bm25 = BM25(docs)
    e = build_engine(name, corpus, label=label, config=config)
    build_s = t.seconds()
    stats = e.graph.stats()
    k_max = max(KS)
    per: dict[str, dict[int, list[float]]] = {s: {k: [] for k in KS} for s in SYSTEMS}
    complete: dict[str, list[float]] = {s: [] for s in per}
    latency: dict[str, list[float]] = {s: [] for s in per}
    for n, q in enumerate(questions, 1):
        gold = {str(i) for i in q["gold"]}
        rankings = {}
        t0 = time.perf_counter()
        rankings["bm25"] = [str(i) for i in bm25.top(q["question"], k_max)]
        latency["bm25"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        hits = e.search.hybrid(q["question"], k=2 * k_max, types=("chunk",))
        rankings["hybrid"] = [str(i) for i in passage_ranking(hits)][:k_max]
        latency["hybrid"].append(time.perf_counter() - t0)
        for s, links in (("walk", False), ("graphrag", True)):
            e.rag.links = links
            t0 = time.perf_counter()
            hits = e.rag.retrieve(q["question"], k=2 * k_max)
            rankings[s] = [str(i) for i in passage_ranking(hits)][:k_max]
            latency[s].append(time.perf_counter() - t0)
        for s, ranked in rankings.items():
            for k in KS:
                per[s][k].append(recall_at_k(ranked, gold, k))
            complete[s].append(complete_at_k(ranked, gold, 5))
        if progress and n % 100 == 0:
            progress(f"{name}: {n}/{len(questions)} " + " ".join(
                f"{s}={sum(per[s][5]) / len(per[s][5]):.3f}" for s in per))
    e.close()
    systems = {}
    for s in per:
        lat = sorted(latency[s])
        systems[s] = {f"recall@{k}": mean_ci(per[s][k]) for k in KS}
        systems[s]["complete@5"] = mean_ci(complete[s])
        systems[s]["latency_ms_p50"] = round(1000 * lat[len(lat) // 2], 1) if lat else None
        # the held-out four fifths: a choice made while measuring was made on the other fifth (common.is_dev)
        test = [i for i, q in enumerate(questions) if not is_dev(q["id"])]
        systems[s]["test"] = {f"recall@{k}": mean_ci([per[s][k][i] for i in test]) for k in KS}
        for base in ("bm25", "walk") if s == "graphrag" else ("bm25",) if s != "bm25" else ():
            systems[s][f"vs_{base}_recall@5"] = paired_diff_ci(per[base][5], per[s][5])
            systems[s]["test"][f"vs_{base}_recall@5"] = paired_diff_ci([per[base][5][i] for i in test],
                                                                       [per[s][5][i] for i in test])
    return {"dataset": name, "questions": len(questions), "passages": len(corpus), "config": label,
            "gold_missing_in_corpus": sum(q["missing_gold"] for q in questions),
            "graph": stats, "build_seconds": build_s, "seconds": t.seconds(), "systems": systems}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.retrieval", description=__doc__.splitlines()[0])
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--limit", type=int, default=None, help="questions per set (default: all 1,000)")
    ap.add_argument("--config", default=None, help="a JSON file of Neuronium config (embeddings, model) to use")
    ap.add_argument("--label", default="offline", help="a name for the configuration, kept with the result")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text()) if args.config else None
    out = RESULTS / f"retrieval-{args.label}.json"
    for name in args.sets.split(","):
        result = run(name.strip(), limit=args.limit, config=config, label=args.label,
                     progress=lambda m: print(m, flush=True))
        print(name, {s: (v["recall@2"]["mean"], v["recall@5"]["mean"]) for s, v in result["systems"].items()},
              flush=True)
        # the file keeps the other sets' results, read just before writing: sets often run one per process, side
        # by side. Each set carries the environment it was measured in.
        sets = dict(read_json(out).get("sets") or {}) if out.exists() else {}
        save(f"retrieval-{args.label}", {"sets": {**sets, name: {**result, "environment": environment()}}})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
