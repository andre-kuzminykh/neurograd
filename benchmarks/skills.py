"""Skill retrieval on ToolRet: does the skill graph's search find the methods a task needs among thousands?

ToolRet (arXiv 2503.01763; ``mangopy/ToolRet-Queries`` and ``mangopy/ToolRet-Tools`` on the Hugging Face Hub)
has 7,961 tasks from 35 tool-use datasets and 44,453 tools in three corpora: web APIs, code functions and
customized tools. Every tool becomes a skill of a fresh library (its name, description and documentation; the
graph is one model step that stands for the call), and each task is searched with ``SkillRAG.search`` — the
ranking the planner's skill list is built from. A task is searched among the tools of its own corpus.

Baseline: BM25 over each tool's whole documentation, with the same tokenizer. Metrics, as in ToolRet: NDCG@10 and
recall@10; plus complete@10 — every tool the task needs is in the top 10 (arXiv 2610.41905 shows a multi-tool
task almost never succeeds without its complete set). Neuronium's search is linear in the library size, so a
stratified sample of tasks is searched (``--per-task``); BM25 runs on all tasks too, to show the sample's bias.
"""
from __future__ import annotations

import json
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .bm25 import BM25
from .common import Timer, engine_env, hf_configs, hf_rows, read_jsonl, save
from .metrics import complete_at_k, mean_ci, ndcg_at_k, paired_diff_ci, recall_at_k

QUERIES = "mangopy/ToolRet-Queries"
TOOLS = "mangopy/ToolRet-Tools"
CATEGORIES = ("code", "customized", "web")


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def tool_fields(row: dict[str, Any]) -> dict[str, str]:
    """A tool's name, description and documentation, whichever of the source datasets' layouts it has."""
    raw = row.get("documentation") or ""
    try:
        doc = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        doc = {"description": raw}
    if not isinstance(doc, dict):
        doc = {"description": _text(doc)}
    name = next((str(doc[k]) for k in ("name", "api_name", "tool_name", "function", "title") if doc.get(k)), "")
    desc = next((_text(doc[k]) for k in ("description", "api_description", "desc", "summary") if doc.get(k)), "")
    rest = {k: v for k, v in doc.items() if k not in ("name", "description")}
    return {"id": row["id"], "name": name or row["id"], "description": desc, "doc": _text(rest), "full": _text(doc)}


def load_tools(category: str) -> list[dict[str, str]]:
    return [tool_fields(r) for r in read_jsonl(hf_rows(TOOLS, category, "tools"))]


def load_queries() -> list[dict[str, Any]]:
    out = []
    for config, split in hf_configs(QUERIES):
        for r in read_jsonl(hf_rows(QUERIES, config, split)):
            labels = json.loads(r["labels"]) if isinstance(r["labels"], str) else r["labels"]
            out.append({"id": r["id"], "task": config, "query": r["query"], "instruction": r.get("instruction") or "",
                        "category": r["category"], "gold": sorted({str(x["id"]) for x in labels
                                                                   if float(x.get("relevance", 1)) > 0})})
    return out


def sample(queries: list[dict[str, Any]], per_task: int, seed: int = 0) -> list[dict[str, Any]]:
    """Up to ``per_task`` queries of each source dataset, drawn with a fixed seed."""
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        by_task.setdefault(q["task"], []).append(q)
    out = []
    for task in sorted(by_task):
        rows = by_task[task]
        out += rows if len(rows) <= per_task else rng.sample(rows, per_task)
    return out


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return (s or "tool")[:60].strip("-") or "tool"


def build_library(tools: list[dict[str, str]], folder: Path):
    """A fresh engine whose skill library holds one skill per tool; returns it and the skill → tool id map."""
    from neuronium import Engine
    from neuronium.skills.ir import SkillGraph

    e = Engine(folder, config={}, env=engine_env())
    names: dict[str, str] = {}
    for t in tools:
        base = slug(t["name"])
        name, i = base, 2
        while name in names:
            name, i = f"{base}-{i}", i + 1
        names[name] = t["id"]
        step = {"id": "call", "kind": "llm", "prompt": t["description"] or t["name"]}
        graph = SkillGraph.from_plan({"steps": [step]})
        e.skills.add(name, graph, description=t["description"] or t["name"], doc=t["doc"], status="confirmed",
                     source="toolret")
    return e, names


def seed_docs(cands: list[Any], *, clip_doc: int | None = 600) -> list[list[str]]:
    """The text SkillRAG.search's BM25 seed ranks each skill by (mirrored here, to rank by it alone)."""
    from neuronium.util import clip, stems

    return [stems(" ".join([s.name.replace("-", " ")] * 2 + [s.description] * 2
                           + [clip(s.doc, clip_doc) if clip_doc else s.doc] + list(s.stats.get("examples") or [])
                           + [str(a.get("text") if isinstance(a, dict) else a)
                              for a in s.stats.get("acceptance") or []]))
            for s in cands]


def ablation(e: Any, names: dict[str, str]) -> Callable[[str], dict[str, list[str]]]:
    """The skill search's seed rankers one at a time: its BM25 (with the doc clipped to 600 characters, as the
    search does, and unclipped), the library's fit (word overlap with the skill, or with a task it solved), and
    the two fused by reciprocal rank — the search before its reliability weight and graph expansion."""
    from neuronium.skills.rag import RRF_K, rrf
    from neuronium.util import BM25Index, stems

    cands = [s for s in e.skills.list() if s.status != "retired"]
    docs, full_docs = BM25Index(seed_docs(cands)), BM25Index(seed_docs(cands, clip_doc=None))

    def top(scores: list[float]) -> list[str]:
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i].name))
        return [names[cands[i].name] for i in order[:10] if scores[i] > 0]

    def rank(task: str) -> dict[str, list[str]]:
        terms = stems(task)
        lexical, fit = docs.scores(terms), [r[0] for r in e.skills.relevances(task, cands)]
        fused, _ = rrf([lexical, fit], k=min(RRF_K, max(2, len(cands) // 2)))
        return {"seed_bm25": top(lexical), "seed_bm25_full_doc": top(full_docs.scores(terms)),
                "seed_fit": top(fit), "seed_fused": top(fused)}

    return rank


def run_category(category: str, queries: list[dict[str, Any]], all_queries: list[dict[str, Any]],
                 ablate: bool = False) -> dict[str, Any]:
    t = Timer()
    tools = load_tools(category)
    bm25 = BM25([f"{x['name']} {x['full']}" for x in tools])
    ids = [x["id"] for x in tools]

    def bm25_rank(text: str) -> list[str]:
        return [ids[i] for i in bm25.top(text, 10)]

    full = [q for q in all_queries if q["category"] == category]
    bm25_full = {"ndcg@10": mean_ci([ndcg_at_k(bm25_rank(q["query"]), set(q["gold"]), 10) for q in full]),
                 "queries": len(full)}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        e, names = build_library(tools, Path(tmp))
        build_s = t.seconds()
        ablated = ablation(e, names) if ablate else None
        for q in queries:
            gold = set(q["gold"])
            t0 = time.perf_counter()
            hits = e.skill_rag.search(q["query"], k=10)
            lat = time.perf_counter() - t0
            ranked = {"bm25": bm25_rank(q["query"]), "neuronium": [names[h.skill.name] for h in hits],
                      **(ablated(q["query"]) if ablated else {})}
            rows.append({"task": q["task"], "latency": lat,
                         **{f"{s}.ndcg": ndcg_at_k(r, gold, 10) for s, r in ranked.items()},
                         **{f"{s}.recall": recall_at_k(r, gold, 10) for s, r in ranked.items()},
                         **{f"{s}.complete": complete_at_k(r, gold, 10) for s, r in ranked.items()},
                         "multi": len(gold) > 1})
    systems = {}
    for s in [k[:-len(".ndcg")] for k in rows[0] if k.endswith(".ndcg")] if rows else []:
        systems[s] = {"ndcg@10": mean_ci([r[f"{s}.ndcg"] for r in rows]),
                      "recall@10": mean_ci([r[f"{s}.recall"] for r in rows]),
                      "complete@10": mean_ci([r[f"{s}.complete"] for r in rows]),
                      "complete@10_multi_tool": mean_ci([r[f"{s}.complete"] for r in rows if r["multi"]])}
    for name in systems:
        if name != "bm25":
            systems[name]["vs_bm25_ndcg@10"] = paired_diff_ci([r["bm25.ndcg"] for r in rows],
                                                              [r[f"{name}.ndcg"] for r in rows])
    lat = sorted(r["latency"] for r in rows)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    return {"category": category, "tools": len(tools), "queries_sampled": len(rows), "library_seconds": build_s,
            "search_ms_p50": round(1000 * lat[len(lat) // 2], 1) if lat else None,
            "search_ms_p90": round(1000 * lat[int(len(lat) * 0.9)], 1) if lat else None,
            "systems": systems, "bm25_all_queries": bm25_full,
            "by_task": {k: {"n": len(v), "bm25": round(sum(r["bm25.ndcg"] for r in v) / len(v), 4),
                            "neuronium": round(sum(r["neuronium.ndcg"] for r in v) / len(v), 4)}
                        for k, v in sorted(by_task.items())},
            "seconds": t.seconds()}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.skills", description=__doc__.splitlines()[0])
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--per-task", type=int, default=30, help="queries sampled per source dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablate", action="store_true", help="also rank by each of the search's seed rankers alone")
    args = ap.parse_args(argv)
    queries = load_queries()
    picked = sample(queries, args.per_task, args.seed)
    results = {}
    for category in args.categories.split(","):
        mine = [q for q in picked if q["category"] == category]
        results[category] = run_category(category, mine, queries, ablate=args.ablate)
        print(category, {s: v["ndcg@10"]["mean"] for s, v in results[category]["systems"].items()}, flush=True)
        save(f"skills-toolret-{category}", {"per_task": args.per_task, "seed": args.seed, "result": results[category]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
