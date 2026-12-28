"""Agentic GraphRAG over the skill graph: find the methods that fit a task, with what they need and go with.

The skill graph's nodes are skills (their current versions); its edges:

* ``uses``      a ``skill`` operation inside a skill's graph — A runs B;
* ``requires``  declared: A needs what B produces (``requires`` in the skill's meta or its SKILL.md);
* ``co_used``   run together in one run tree, weighted by how often (from the trace);
* ``derived_from`` crystallized while another skill ran.

A skill also declares what it takes and what it gives (``io``: input names → types, an output type); a plan that
calls a skill without an input it needs is sent back to the planner before it runs (the composition check).

Retrieval (after Graph RAG-Tool Fusion, arXiv:2502.07223; Agent-as-a-Graph, arXiv:2511.18194; TGR,
arXiv:2508.05152; SkillDAG, arXiv:2606.03056):

1. **seeds** — three rankers: BM25 over the skill's name, description, doc, the tasks it solved and its
   acceptance criteria; how well the tasks it already solved fit this one, by instruction as the selector
   matches them (a skill that has solved none gets no vote here); dense similarity when an embedding model is
   configured. They are fused by reciprocal rank (RRF, k = 60), so no ranker's scale dominates.
2. **expand** — personalized PageRank from the seeds over uses / requires / co_used: what a method needs and
   what usually goes with it surfaces even when its words do not match the task.
3. **bundle** — the planner sees the best skills that fit a token budget, each with its inputs, its output and
   the skills it needs; a skill brings the skills it requires along.

The gate stays on *relevance* (whether a skill applies at all). ``calibrate`` reads the history of selections
and recommends the lowest threshold at which selected skills succeed, by the Wilson lower bound, at least as
often as a target — a bound, not a ratio, so three lucky runs do not lower it. In the uncertain band below the
threshold a model can be asked whether the best skill fits (``harness.skill_judge``): the agentic step.

The agent can search the graph itself (``skill_search``, ``skill_inspect``) and propose a new skill
(``skill_propose``: validated, deduplicated, read-only tools only, provisional until it proves itself).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable

from .. import prompts
from ..stats import wilson
from ..store import loads
from ..util import BM25Index, clip, estimate_tokens, stems
from .ir import SkillGraph
from .library import Skill

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..runctx import Ctx

RRF_K = 60
EDGE_WEIGHTS = {"uses": (1.0, 0.5), "requires": (1.0, 0.5), "derived_from": (0.3, 0.3)}  # (forward, backward)
GRID = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 … 0.90
DEFAULT_THRESHOLD = 0.55
META_KEY = "skill_threshold.calibrated"


@dataclass
class Hit:
    skill: Skill
    score: float  # the fused score: seed ranks and graph mass
    relevance: float  # the gate's relevance (0 for a skill reached only through the graph)
    why: list[str] = field(default_factory=list)
    via: str = "seed"  # seed | graph

    def to_dict(self) -> dict[str, Any]:
        s = self.skill
        return {"name": s.name, "version": s.version, "status": s.status, "description": s.description,
                "score": round(self.score, 4), "relevance": round(self.relevance, 4), "via": self.via,
                "why": self.why, "io": io_of(s)}


def io_of(skill: Skill) -> dict[str, Any]:
    """What a skill takes and gives: declared ``io`` in its meta, then every input its graph reads (declared or
    only read, like ``{{notes}}`` in a flow file), and a text output."""
    declared = skill.stats.get("io") or {}
    inputs = dict(declared.get("inputs") or {})
    for name in skill.skill_graph().needs():
        inputs.setdefault(name, "text")
    return {"inputs": inputs, "output": str(declared.get("output") or "text")}


def rrf(rankings: Iterable[list[float]], k: int = RRF_K) -> tuple[list[float], list[list[int]]]:
    """Reciprocal-rank fusion of score lists over the same items: an item ranks only where it scores > 0.
    Returns the fused scores and, per ranker, each item's 1-based rank (0 where it did not rank)."""
    rankings = [list(r) for r in rankings]
    size = len(rankings[0]) if rankings else 0
    fused = [0.0] * size
    ranks: list[list[int]] = []
    for scores in rankings:
        order = sorted((i for i in range(size) if scores[i] > 0), key=lambda i: -scores[i])
        r = [0] * size
        for pos, i in enumerate(order, 1):
            r[i] = pos
            fused[i] += 1.0 / (k + pos)
        ranks.append(r)
    return fused, ranks


def ppr(nodes: list[str], adj: dict[str, dict[str, float]], seeds: dict[str, float], *, restart: float = 0.25,
        iters: int = 30) -> dict[str, float]:
    """Personalized PageRank: mass that flows from the seeds along weighted edges and restarts at the seeds."""
    total = sum(seeds.values())
    if not total:
        return {}
    p = {n: seeds.get(n, 0.0) / total for n in nodes}
    r = dict(p)
    for _ in range(iters):
        nxt = {n: restart * p[n] for n in nodes}
        leak = 0.0
        for n in nodes:
            out = adj.get(n) or {}
            w = sum(out.values())
            if not w:
                leak += (1 - restart) * r[n]
                continue
            for m, x in out.items():
                if m in nxt:
                    nxt[m] += (1 - restart) * r[n] * x / w
        for n in nodes:  # a dead end hands its mass back to the seeds
            nxt[n] += leak * p[n]
        r = nxt
    return r


class SkillRAG:
    """Search, expand, bundle and calibrate over one engine's skill library."""

    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self._co: tuple[int, dict[tuple[str, str], int]] | None = None
        self._lex: tuple[list[str], BM25Index] | None = None  # the BM25 seed's index, for the texts it was built on

    # -- the graph --------------------------------------------------------------------------------------------
    def co_use(self) -> dict[tuple[str, str], int]:
        """How often two skills ran in the same run tree (from ``skill.selected`` events), cached until a new one."""
        store = self.engine.store
        stamp = int((store.one("SELECT MAX(id) AS m FROM events WHERE type='skill.selected'") or {}).get("m") or 0)
        if self._co is not None and self._co[0] == stamp:
            return self._co[1]
        rows = store.query("SELECT r.root_id AS root, r.id AS rid, e.data AS data FROM events e "
                           "JOIN runs r ON r.id = e.run_id WHERE e.type='skill.selected'")
        trees: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            name = (loads(row["data"], {}) or {}).get("skill")
            if name:
                trees[row["root"] or row["rid"]].add(str(name))
        pairs: dict[tuple[str, str], int] = Counter()
        for names in trees.values():
            ordered = sorted(names)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    pairs[(a, b)] += 1
        self._co = (stamp, dict(pairs))
        return self._co[1]

    def edges(self, *, names: set[str] | None = None) -> list[dict[str, Any]]:
        """Every edge of the skill graph between current, usable skills: src, dst, kind, weight."""
        lib = self.engine.skills
        live = names if names is not None else set(lib.names())
        out = []
        for e in lib.edges():
            if e["src"] in live and e["dst"] in live and e["src"] != e["dst"] and e["type"] in EDGE_WEIGHTS:
                out.append({"src": e["src"], "dst": e["dst"], "kind": e["type"], "weight": 1.0})
        for (a, b), count in self.co_use().items():
            if a in live and b in live:
                out.append({"src": a, "dst": b, "kind": "co_used", "weight": round(count / (count + 1), 3),
                            "count": count})
        return out

    def adjacency(self, names: set[str]) -> dict[str, dict[str, float]]:
        adj: dict[str, dict[str, float]] = defaultdict(dict)
        for e in self.edges(names=names):
            fwd, back = EDGE_WEIGHTS.get(e["kind"], (e["weight"], e["weight"]))
            adj[e["src"]][e["dst"]] = adj[e["src"]].get(e["dst"], 0.0) + fwd
            adj[e["dst"]][e["src"]] = adj[e["dst"]].get(e["src"], 0.0) + back
        return adj

    def needs(self, name: str) -> list[str]:
        """The skills a skill needs to run: what it uses and what it requires."""
        return sorted({e["dst"] for e in self.engine.skills.edges()
                       if e["src"] == name and e["type"] in ("uses", "requires") and e["dst"] != name})

    # -- search -----------------------------------------------------------------------------------------------
    def search(self, task: str, k: int = 5, *, exclude: Iterable[str] = (), model: str | None = None,
               expand: bool = True) -> list[Hit]:
        """The skills worth knowing about for ``task``: fused seeds first, then what the graph adds."""
        lib = self.engine.skills
        skip = set(exclude)
        cands = [s for s in lib.list() if s.status != "retired" and s.name not in skip]
        if not cands:
            return []
        rel, solved = lib.fits(task, cands)
        lexical = self._index(cands).scores(stems(task))
        # the second seed is the tasks a skill already solved, matched by instruction as the selector matches them.
        # It once ranked every skill by word overlap with its own text: a weaker copy of BM25 that pulled the fused
        # ranking below BM25's alone (ToolRet, benchmarks/skills.py) wherever skills had solved nothing yet
        rankers = [lexical, solved]
        names = ["bm25", "solved"]
        if any(r[2] is not None for r in rel):
            rankers.append([r[2] or 0.0 for r in rel])
            names.append("dense")
        # k = 60 suits long lists; in a small library it would flatten first and third place into a tie
        fused, ranks = rrf(rankers, k=min(RRF_K, max(2, len(cands) // 2)))
        top = max(fused) if any(fused) else 0.0
        if not top:
            return []
        hits: dict[str, Hit] = {}
        for i, s in enumerate(cands):
            if fused[i] <= 0:
                continue
            why = [f"{n} #{ranks[j][i]}" for j, n in enumerate(names) if ranks[j][i]]
            reliability = 0.5 + 0.5 * s.reliability(model)
            hits[s.name] = Hit(s, fused[i] / top * reliability, rel[i][0], why)
        if expand and len(cands) > 1:
            # the graph nudges the seeds' order a little and brings in what they need or run with: a node that
            # only the graph reaches ranks by its share of the seeds' mass, under the best seed that reached it
            by_name = {s.name: s for s in cands}
            seeds = {h.skill.name: h.score for h in sorted(hits.values(), key=lambda h: -h.score)[: max(k, 3)]}
            mass = ppr(list(by_name), self.adjacency(set(by_name)), seeds)
            peak = max(mass.values()) if mass else 0.0
            best = max(seeds.values()) if seeds else 0.0
            for name, m in mass.items():
                if not peak or m <= 0:
                    continue
                graph = m / peak
                if name in hits:
                    hits[name].score = 0.9 * hits[name].score + 0.1 * graph * best
                elif graph >= 0.05:
                    via = self._via(name, set(seeds))
                    hits[name] = Hit(by_name[name], 0.6 * graph * best, 0.0, [f"graph: {via}"] if via else ["graph"],
                                     "graph")
        ranked = sorted(hits.values(), key=lambda h: (-h.score, h.skill.name))
        return ranked[:k]

    def _index(self, cands: list[Skill]) -> BM25Index:
        """The BM25 seed's index over each skill's name, description, doc, solved tasks and acceptance criteria,
        rebuilt only when one of those texts changed: counting every skill's words on every query made a search
        of 3,800 skills take half a second."""
        texts = [" ".join([s.name.replace("-", " ")] * 2 + [s.description] * 2 + [clip(s.doc, 600)]
                          + list(s.stats.get("examples") or [])
                          + [str(a.get("text") if isinstance(a, dict) else a) for a in s.stats.get("acceptance") or []])
                 for s in cands]
        built = self._lex
        if built is None or built[0] != texts:
            built = self._lex = (texts, BM25Index([stems(t) for t in texts]))
        return built[1]

    def _via(self, name: str, seeds: set[str]) -> str:
        """How a graph-only hit hangs on the seeds, in words ("used by x", "goes with y")."""
        for e in self.edges(names=None):
            if e["dst"] == name and e["src"] in seeds:
                return {"uses": f"used by {e['src']}", "requires": f"required by {e['src']}",
                        "co_used": f"runs with {e['src']}"}.get(e["kind"], f"{e['kind']} {e['src']}")
            if e["src"] == name and e["dst"] in seeds:
                return {"uses": f"uses {e['dst']}", "requires": f"requires {e['dst']}",
                        "co_used": f"runs with {e['dst']}"}.get(e["kind"], f"{e['kind']} {e['dst']}")
        return ""

    def bundle(self, task: str, *, budget: int = 1200, k: int = 8, exclude: Iterable[str] = (),
               model: str | None = None) -> tuple[list[Hit], str]:
        """The skills the planner sees: the best hits that fit ``budget`` tokens, each with the skills it needs
        right after it. A small library is shown whole (the planner matches by meaning what words miss)."""
        lib = self.engine.skills
        hits = self.search(task, k=k, exclude=exclude, model=model)
        listed: list[Hit] = []
        seen: set[str] = set(exclude)

        def add(h: Hit) -> bool:
            line = self.line(h)
            if sum(estimate_tokens(self.line(x)) for x in listed) + estimate_tokens(line) > budget:
                return False
            listed.append(h)
            seen.add(h.skill.name)
            return True

        for h in hits:
            if h.skill.name in seen:
                continue
            if not add(h):
                break
            for dep in self.needs(h.skill.name):
                sk = lib.get(dep)
                if dep not in seen and sk is not None and sk.status != "retired":
                    add(Hit(sk, 0.0, 0.0, [f"needed by {h.skill.name}"], "graph"))
        if len(listed) < 5:
            for s in lib.list():
                if s.status != "retired" and s.name not in seen and len(listed) < 5:
                    if not add(Hit(s, 0.0, 0.0, ["the library is small"], "all")):
                        break
        return listed, "\n".join(self.line(h) for h in listed)

    def line(self, h: Hit) -> str:
        s = h.skill
        io = io_of(s)
        ins = ", ".join(n if t == "text" else f"{n}:{t}" for n, t in io["inputs"].items())
        runs, ok = s.stats.get("runs", 0), s.stats.get("ok", 0)
        record = f", {ok}/{runs} ok" if runs else ""
        needs = self.needs(s.name)
        return (f"- {s.name} ({s.status}, v{s.version}{record}): {clip(s.description, 200)} · in: {ins} · "
                f"out: {io['output']}" + (f" · needs: {', '.join(needs)}" if needs else ""))

    def mermaid(self) -> str:
        """The skill graph as Mermaid: current skills, their stored links and how often they run together."""
        skills = [s for s in self.engine.skills.list() if s.status != "retired"]
        alias = {s.name: f"k{i}" for i, s in enumerate(skills)}
        lines = ["graph LR"]
        for s in skills:
            runs, ok = s.stats.get("runs", 0), s.stats.get("ok", 0)
            lines.append(f'  {alias[s.name]}["{s.name} v{s.version} · {s.status} · {ok}/{runs} ok"]')
        for e in self.edges():
            arrow = "-.-" if e["kind"] == "co_used" else "-->"
            label = f"co_used ×{e.get('count')}" if e["kind"] == "co_used" else e["kind"]
            lines.append(f"  {alias[e['src']]} {arrow}|{label}| {alias[e['dst']]}")
        return "\n".join(lines)

    def inspect(self, name: str) -> dict[str, Any] | None:
        """Everything about one skill an agent needs to decide whether to use it."""
        sk = self.engine.skills.get(name)
        if sk is None:
            return None
        runs, ok = sk.stats.get("runs", 0), sk.stats.get("ok", 0)
        lo, hi = wilson(ok, runs)
        rel = {"needs": self.needs(name), "used_by": [], "runs_with": []}
        for e in self.edges():
            if e["dst"] == name and e["kind"] in ("uses", "requires"):
                rel["used_by"].append(e["src"])
            if e["kind"] == "co_used" and name in (e["src"], e["dst"]):
                rel["runs_with"].append(f"{e['dst'] if e['src'] == name else e['src']} ×{e.get('count')}")
        return {"name": sk.name, "version": sk.version, "status": sk.status, "description": sk.description,
                "io": io_of(sk), "record": {"runs": runs, "ok": ok, "lower": round(lo, 3), "upper": round(hi, 3)},
                "acceptance": sk.stats.get("acceptance") or [], "examples": (sk.stats.get("examples") or [])[-5:],
                "doc": clip(sk.doc, 1500), "graph": sk.skill_graph().summary(), "links": rel}

    # -- composition -------------------------------------------------------------------------------------------
    def composition(self, graph: SkillGraph) -> list[str]:
        """Problems of a plan's skill calls: a skill op that does not pass an input the skill needs."""
        problems = []
        for op in graph.every():
            if op.kind != "skill" or not op.skill:
                continue
            sk = self.engine.skills.get(op.skill)
            if sk is None:
                continue
            missing = [n for n in io_of(sk)["inputs"] if n != "task" and n not in (op.inputs or {})]
            if missing:
                problems.append(f"{op.id}: skill {op.skill} needs the input(s) {', '.join(missing)} "
                                f"(pass them in \"inputs\")")
        return problems

    # -- the gate ----------------------------------------------------------------------------------------------
    def threshold(self, ctx: "Ctx") -> float:
        """The relevance a skill needs to be selected: the harness setting, or the calibrated one for "auto"."""
        value = ctx.h("skill_threshold", DEFAULT_THRESHOLD)
        if str(value).lower() == "auto":
            stored = self.engine.store.get_meta(META_KEY)
            return float(stored) if stored else DEFAULT_THRESHOLD
        return float(value)

    def judge(self, task: str, skill: Skill, ctx: "Ctx") -> bool | None:
        """Ask a model whether a skill's method fits the task (the uncertain band only); None without one."""
        if ctx.offline("skill.judge"):
            return None
        try:
            data = ctx.ask_json("skill.judge", *prompts.skill_fit(
                task, skill.name, skill.description, clip(skill.doc, 1500),
                "\n".join(f"- {clip(t, 200)}" for t in (skill.stats.get("examples") or [])[-5:])))
        except ValueError:
            return None
        if not isinstance(data, dict) or "fits" not in data:
            return None
        fits = data.get("fits")
        return fits if isinstance(fits, bool) else str(fits).strip().lower() in ("true", "yes")

    def calibrate(self, *, target: float = 0.7, min_n: int = 8) -> dict[str, Any]:
        """The lowest relevance threshold at which selected skills succeed, by the Wilson lower bound, at least
        ``target`` of the time — from top-level runs that selected a skill and how they ended (a person's later
        verdict included). Never lower than what the evidence covers; None when it does not suffice."""
        store = self.engine.store
        rows = store.query("SELECT e.data AS data, r.id AS rid, r.status AS status, r.score AS score, "
                           "c.outcome AS outcome FROM events e JOIN runs r ON r.id = e.run_id "
                           "LEFT JOIN cases c ON c.run_id = r.id "
                           "WHERE e.type='skill.selected' AND r.depth=0 AND r.kind='agent'")
        points = []
        for row in rows:
            data = loads(row["data"], {}) or {}
            if data.get("relevance") is None:
                continue
            ok = row["outcome"] == "ok" if row["outcome"] else (row["status"] == "ok" and (row["score"] is None
                                                                                          or row["score"] >= 0.5))
            points.append((float(data["relevance"]), bool(ok)))
        curve = []
        recommended = None
        for t in GRID:
            sel = [ok for r, ok in points if r >= t]
            n, k = len(sel), sum(sel)
            lo, hi = wilson(k, n)
            curve.append({"threshold": t, "n": n, "ok": k, "rate": round(k / n, 3) if n else None,
                          "lower": round(lo, 3), "upper": round(hi, 3)})
            if recommended is None and n >= min_n and lo >= target:
                recommended = t
        lowest_seen = min((r for r, _ in points), default=None)
        if recommended is not None and lowest_seen is not None and recommended < lowest_seen:
            recommended = round(math.floor(lowest_seen * 20) / 20, 2)  # no evidence below what was ever tried
        current = store.get_meta(META_KEY)
        return {"points": len(points), "target": target, "min_n": min_n, "recommended": recommended,
                "calibrated": float(current) if current else None, "curve": curve}

    def apply_calibration(self, value: float) -> None:
        self.engine.store.set_meta(META_KEY, str(round(float(value), 3)))
