"""Tool shortlist recall on TaskBench: is the planner offered the tools a request needs?

Before it plans, Neuronium's agent offers the model a shortlist of tools (``Agent.tools_for``: by default the 12
most relevant to the request, :meth:`ToolRegistry.select`). A tool left off the list cannot be planned, so the
shortlist's recall bounds the planner's node F1 from above: in the plan pilot, the planner missed a needed tool
mostly when it had not been offered. No model is called, so every request of every TaskBench domain is scored
(arXiv 2311.18760; ``microsoft/Taskbench``: 4,318 / 7,458 / 5,555 requests over 40 / 23 / 40 tools), with the
21 built-in tools competing for the same slots, as they do in a workspace.

Rankers, at k = 5, 8, 12 and 20:

* ``shipped`` — the registry's own ``select``, as the agent calls it (BM25 over each tool's name and
  description since this benchmark: it was chosen on the development split below);
* ``overlap`` — the word-overlap similarity ``select`` used before (shared stemmed words over the square root
  of both lengths), kept here as the baseline.

The requests are split by a hash of their id: a fifth for development (where the ranker was chosen) and four
fifths held out for test, on which the numbers are reported. Metrics: recall@k of the gold tools and
complete@k (every gold tool on the list), by request type and by the number of tools a request needs, with
bootstrap intervals and the paired difference. Also reported: how long the lines of all tools are — the cost
of offering every tool instead of a shortlist.
"""
from __future__ import annotations

import statistics
import tempfile
import time
from typing import Any, Callable

from . import pilot
from .common import CACHE, engine_env, is_dev, save
from .metrics import complete_at_k, mean_ci, paired_diff_ci, recall_at_k

KS = (5, 8, 12, 20)



def overlap_ranking(tools: list[Any], query: str) -> list[str]:
    """The ranking ``ToolRegistry.select`` produced before BM25: word overlap, ties by name."""
    from neuronium.util import similarity

    return [t.name for t in sorted(tools, key=lambda t: (-similarity(query, f"{t.name.replace('_', ' ')} "
                                                                           f"{t.description}"), t.name))]


def offered(ranked: list[str], names: dict[str, str]) -> list[str]:
    """A shortlist as TaskBench ids. A built-in keeps its slot, under a name no gold tool has: it is offered in
    place of a domain tool, so dropping it before the cut at k would overstate the recall."""
    return [names.get(n, f"builtin:{n}") for n in ranked]


def bucket(n: int) -> str:
    return str(n) if n < 4 else "4+"


def run_domain(domain: str, progress: Callable[[str], None] = print) -> dict[str, Any]:
    from neuronium import Engine

    data, tool_desc = pilot.taskbench(domain)
    with tempfile.TemporaryDirectory(prefix=f"shortlist-{domain}-", dir=CACHE) as folder:  # a throwaway workspace
        return _run_domain(Engine(folder, config={}, env=engine_env()), domain, data, tool_desc, progress)


def _run_domain(e: Any, domain: str, data: list[dict[str, Any]], tool_desc: list[dict[str, Any]],
                progress: Callable[[str], None]) -> dict[str, Any]:
    names = pilot.add_taskbench_tools(e, tool_desc)
    tools = e.tools.list()
    rows: list[dict[str, Any]] = []
    seconds: list[float] = []
    for row in data:
        gold = {str(x["task"]) for x in pilot._lit(row["task_nodes"])}
        if not gold:
            continue
        request = str(row["user_request"])
        t0 = time.perf_counter()
        shipped = offered([t.name for t in e.tools.select(request, max(KS))], names)
        seconds.append(time.perf_counter() - t0)
        overlap = offered(overlap_ranking(tools, request)[: max(KS)], names)
        rows.append({"id": str(row["id"]), "type": str(row.get("type")), "n_gold": len(gold),
                     "dev": is_dev(row["id"]), "gold": gold, "shipped": shipped, "overlap": overlap})
    e.close()
    lines = "\n".join(t.line() for t in tools)
    out: dict[str, Any] = {
        "tools": len(tools), "domain_tools": len(names), "requests": len(rows),
        "all_tool_lines_chars": len(lines),
        "mean_line_chars": round(len(lines) / len(tools), 1),
        "select_ms_p50": round(1000 * statistics.median(seconds), 2),
    }
    for part, keep in (("dev", True), ("test", False)):
        mine = [r for r in rows if r["dev"] is keep]
        res: dict[str, Any] = {"n": len(mine), "systems": {}}
        for system in ("shipped", "overlap"):
            res["systems"][system] = {
                f"{m}@{k}": mean_ci([fn(r[system], r["gold"], k) for r in mine])
                for k in KS for m, fn in (("recall", recall_at_k), ("complete", complete_at_k))}
        res["shipped_minus_overlap"] = {
            f"{m}@{k}": paired_diff_ci([fn(r["overlap"], r["gold"], k) for r in mine],
                                       [fn(r["shipped"], r["gold"], k) for r in mine])
            for k in (12,) for m, fn in (("recall", recall_at_k), ("complete", complete_at_k))}
        for key, label in (("type", "by_type"), ("n_gold", "by_tools_needed")):
            groups: dict[str, list[dict[str, Any]]] = {}
            for r in mine:
                groups.setdefault(bucket(r[key]) if key == "n_gold" else r[key], []).append(r)
            res[label] = {g: {"n": len(v), **{f"{s}_complete@12": round(sum(
                complete_at_k(r[s], r["gold"], 12) for r in v) / len(v), 4)
                for s in ("shipped", "overlap")}} for g, v in sorted(groups.items())}
        out[part] = res
        s, o = res["systems"]["shipped"], res["systems"]["overlap"]
        progress(f"{domain} {part}: n={len(mine)} complete@12 shipped={s['complete@12']['mean']:.3f} "
                 f"overlap={o['complete@12']['mean']:.3f}")
    return out


def run(domains: list[str], progress: Callable[[str], None] = print) -> dict[str, Any]:
    return {"k": list(KS), "split": "sha256(id) % 5 == 0 is dev; the rest is test",
            "domains": {d: run_domain(d, progress) for d in domains}}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.shortlist", description=__doc__.splitlines()[0])
    ap.add_argument("--domains", default=",".join(pilot.DOMAINS))
    args = ap.parse_args(argv)
    res = run([d.strip() for d in args.domains.split(",")], progress=lambda m: print(m, flush=True))
    print("wrote", save("shortlist-taskbench", res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
