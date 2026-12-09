"""Agentic GraphRAG: a question is answered by searching, walking the graph and judging the evidence.

One round = hybrid search for each query, then a personalized-PageRank walk from the entities those hits
mention (multi-hop: a fact two documents away is reached through a shared entity). A judge decides whether
the evidence suffices; if not, it names what is missing and the next queries. The answer cites evidence as
[n]; uncited fact sentences and citations to nothing are reported, not hidden.

Offline, the planner is the question itself, the judge is term coverage and the answer is extractive:
the best-matching sentences, each with its citation.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..util import _stem, clip, similarity, tokenize
from .graph import TEXT_TYPES, DataGraph, norm
from .search import Search, hit, rrf

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

_SENT = re.compile(r"(?<=[.!?…\]])\s+(?=[^\s\[a-zа-яё])|\n+")
_CITE = re.compile(r"\[(\d{1,3})\]")
NOT_FOUND_EN = "No answer to this question was found in memory."
NOT_FOUND_RU = "В памяти не найдено ответа на этот вопрос."


def is_russian(text: str) -> bool:
    cyr = sum(1 for ch in text if "Ѐ" <= ch <= "ӿ")
    lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return cyr > lat


class GraphRAG:
    """Evidence comes from documents and notes; the agent's own past episodes are left out by default (they
    are its earlier outputs — useful as experience, not as sources of fact)."""

    def __init__(self, graph: DataGraph, search: Search, types: tuple[str, ...] = ("chunk", "note")) -> None:
        self.graph = graph
        self.search = search
        self.types = tuple(types)

    # -- one retrieval step -----------------------------------------------------------------------------
    def retrieve(self, query: str, *, k: int = 8) -> list[dict[str, Any]]:
        hits = self.search.hybrid(query, k=k)
        seeds: dict[str, float] = {}
        for rank, h in enumerate(hits):
            w = 1.0 / (rank + 1)
            if h["type"] in TEXT_TYPES or h["type"] == "document":
                if h["type"] in TEXT_TYPES and h["type"] not in self.types:
                    continue
                for nb in self.graph.neighbors(h["id"], types=["mentions"], limit=12):
                    seeds[nb["node"]["id"]] = seeds.get(nb["node"]["id"], 0.0) + 0.5 * w
            else:
                seeds[h["id"]] = seeds.get(h["id"], 0.0) + w
        for name in _candidate_names(query):  # entities named in the query itself
            node = self.graph.by_key(f"ent:{norm(name)}")
            if node:
                seeds[node["id"]] = seeds.get(node["id"], 0.0) + 1.0
        walked: list[str] = []
        if seeds:
            rank = self.graph.ppr(seeds)
            text_ids = [nid for nid, _ in sorted(rank.items(), key=lambda x: -x[1])]
            for nid in text_ids:
                node = self.graph.node(nid)
                if node and node["type"] in self.types:
                    walked.append(nid)
                if len(walked) >= k:
                    break
        direct = [h["id"] for h in hits if h["type"] in self.types or
                  (h["text"] and h["type"] not in TEXT_TYPES and h["type"] != "document")]
        order = rrf([direct, walked])
        by_id = {h["id"]: h for h in hits}
        out = []
        for nid in order[:k]:
            if nid in by_id:
                h = dict(by_id[nid])
                h["via"] = h["via"] + ("+graph" if nid in walked else "")
            else:
                node = self.graph.node(nid)
                if not node:
                    continue
                h = hit(node, 0.0, "graph")
            out.append(h)
        return out

    # -- the agentic loop ----------------------------------------------------------------------------------
    def ask(self, question: str, ctx: "Ctx", *, k: int = 8, max_rounds: int | None = None) -> dict[str, Any]:
        online = not ctx.offline("rag.answer")
        rounds = max_rounds or (3 if online else 2)
        queries = [question]
        if online:
            try:
                planned = ctx.ask_json("rag.plan", None, prompts.rag_plan(question))
                queries += [str(q) for q in (planned.get("queries") or []) if str(q).strip()][:3]
            except (ValueError, AttributeError):
                pass
        evidence: dict[str, dict[str, Any]] = {}
        asked: list[str] = []
        sufficient = False
        missing = ""
        for r in range(rounds):
            todo = [q for q in dict.fromkeys(queries) if q not in asked]
            if not todo:
                break
            new = 0
            for q in todo:
                asked.append(q)
                for h in self.retrieve(q, k=k):
                    if h["id"] not in evidence:
                        evidence[h["id"]] = h
                        new += 1
            ctx.emit("rag.round", round=r + 1, queries=todo, new=new, total=len(evidence))
            if not evidence:
                break
            if online:
                try:
                    verdict = ctx.ask_json("rag.judge", None,
                                           prompts.rag_judge(question, render(list(evidence.values())[:12])))
                    sufficient = bool(verdict.get("sufficient"))
                    missing = str(verdict.get("missing") or "")
                    queries = [str(q) for q in (verdict.get("next_queries") or []) if str(q).strip()][:3]
                except (ValueError, AttributeError):
                    sufficient, queries = True, []
            else:
                cover = coverage(question, " ".join(h["name"] + " " + h["text"] for h in evidence.values()))
                sufficient = cover >= 0.7
                missing = "" if sufficient else f"term coverage {cover:.0%}"
                queries = self._offline_next(question, evidence, asked)
            if sufficient or new == 0:
                break
        final = select_evidence(question, list(evidence.values()), max(k, 6))
        if online:
            system, user = prompts.rag_answer(question, render(final))
            answer = ctx.text("rag.answer", system, user)
            mode = "model"
        else:
            answer = extractive(question, final)
            mode = "extractive"
        answer, check = ground(answer, len(final))
        found = answer not in (NOT_FOUND_EN, NOT_FOUND_RU)
        if not found:
            check["grounded"] = 1.0  # nothing is claimed
        ctx.emit("rag.answer", evidence=len(final), grounded=check["grounded"], mode=mode)
        return {"answer": answer, "mode": mode, "found": found, "sufficient": sufficient, "missing": missing, "queries": asked,
                "evidence": [{"n": i + 1, **{k2: h[k2] for k2 in ("id", "type", "name", "source", "via")},
                              "text": clip(h["text"], 700)} for i, h in enumerate(final)],
                **check}

    def _offline_next(self, question: str, evidence: dict[str, dict[str, Any]], asked: list[str]) -> list[str]:
        """Next queries without a model: question terms not covered yet, then names of entities close by."""
        text = " ".join(h["name"] + " " + h["text"] for h in evidence.values())
        have = {_stem(w) for w in tokenize(text)}
        uncovered = [w for w in tokenize(question) if _stem(w) not in have]
        out = [" ".join(uncovered)] if uncovered else []
        for h in list(evidence.values())[:3]:
            for nb in self.graph.neighbors(h["id"], types=["mentions"], limit=3):
                name = nb["node"]["name"]
                if name and name not in asked:
                    out.append(name)
        return [q for q in dict.fromkeys(out) if q and q not in asked][:3]


def select_evidence(question: str, evidence: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The ``n`` items the answer may cite: passages from documents first, then entity descriptions.

    A description is a summary the model wrote at extraction: short and full of names, it outranks a long
    passage on similarity alone, but it is second-hand. So the passages, most similar first, take the slots
    and leave two (or fewer, if there are fewer) for descriptions, which carry the graph's links between them."""
    ranked = sorted((h for h in evidence if h["text"]),
                    key=lambda h: -similarity(question, h["name"] + " " + h["text"]))
    passages = [h for h in ranked if h["type"] in TEXT_TYPES]
    described = [h for h in ranked if h["type"] not in TEXT_TYPES]
    kept = passages[: n - min(2, len(described))]
    return kept + described[: n - len(kept)]


def render(evidence: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{i + 1}] ({h.get('source') or h['type']}: {h['name']})\n{clip(h['text'], 900)}"
                       for i, h in enumerate(evidence))


def coverage(question: str, text: str) -> float:
    q = {_stem(w) for w in tokenize(question)}
    if not q:
        return 1.0
    have = {_stem(w) for w in tokenize(text)}
    return len(q & have) / len(q)


def extractive(question: str, evidence: list[dict[str, Any]], n: int = 3) -> str:
    scored = []
    for i, h in enumerate(evidence):
        for s in _SENT.split(h["text"] or ""):
            s = s.strip(" …")
            if len(s) < 12:
                continue
            scored.append((similarity(question, s), -i, s, i + 1))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    picked, seen = [], set()
    for score, _, s, idx in scored:
        if score <= 0.05 or s in seen:
            continue
        seen.add(s)
        picked.append(f"{s} [{idx}]")
        if len(picked) >= n:
            break
    if not picked:
        return NOT_FOUND_RU if is_russian(question) else NOT_FOUND_EN
    return "\n".join(picked)


def ground(answer: str, n_evidence: int) -> tuple[str, dict[str, Any]]:
    """Drop citations to evidence that does not exist; measure how many fact sentences carry a citation."""
    invalid = sorted({int(m) for m in _CITE.findall(answer) if not 1 <= int(m) <= n_evidence})
    if invalid:
        answer = _CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_evidence else "", answer)
    sentences = [s for s in _SENT.split(answer) if len(tokenize(s)) >= 4]
    cited = [s for s in sentences if _CITE.search(s)]
    grounded = round(len(cited) / len(sentences), 3) if sentences else 1.0
    uncited = [clip(s.strip(), 160) for s in sentences if not _CITE.search(s)][:5]
    return answer.strip(), {"grounded": grounded, "uncited": uncited, "invalid_citations": invalid}


def _candidate_names(text: str) -> list[str]:
    from .ingest import heuristic_entities

    return [name for name, _ in heuristic_entities(text, limit=8)]
