"""Agentic GraphRAG: a question is answered by searching, walking the graph and judging the evidence.

One round = hybrid search for each query, then a personalized-PageRank walk from the entities those hits
mention (multi-hop: a fact two documents away is reached through a shared entity), then links by name: the
documents the question names and those the best passages name (``links.py``) join the ranking. A judge decides whether
the evidence suffices; if not, it names what is missing and the next queries. The answer cites evidence as
[n]; uncited fact sentences and citations to nothing are reported, not hidden.

Offline, the planner is the question itself, the judge is term coverage and the answer is extractive:
the best-matching sentences, each with its citation.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..files import places
from ..util import _stem, clip, similarity, stems, tokenize
from .graph import TEXT_TYPES, DataGraph, norm
from .links import TitleIndex, bridges
from .search import Search, hidden, hit, in_scope, rrf

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx

_SENT = re.compile(r"(?<=[.!?…\]])\s+(?=[^\s\[a-zа-яё])|\n+")
_CITE = re.compile(r"\[(\d{1,3})\]")
# a passage is read whole: ingestion cuts up to 1,200 characters and repeats the previous one's last 150 (the engine
# passes its own ingest sizes); cut at 900, an eighth of the passages lost their tail, facts and all
PASSAGE_CHARS = 1350
NOT_FOUND_EN = "No answer to this question was found in memory."
NOT_FOUND_RU = "В памяти не найдено ответа на этот вопрос."


def is_russian(text: str) -> bool:
    cyr = sum(1 for ch in text if "Ѐ" <= ch <= "ӿ")
    lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return cyr > lat


class GraphRAG:
    """Evidence comes from documents and notes; the agent's own past episodes are left out by default (they
    are its earlier outputs — useful as experience, not as sources of fact)."""

    def __init__(self, graph: DataGraph, search: Search, types: tuple[str, ...] = ("chunk", "note"), *,
                 passage_chars: int = PASSAGE_CHARS, links: bool = True, link_seeds: int = 5) -> None:
        self.graph = graph
        self.search = search
        self.types = tuple(types)
        self.passage_chars = passage_chars  # the most of one item the judge and the answer read
        self.links = links  # follow names: the documents the question and the best passages name by title
        self.link_seeds = link_seeds  # how many of the best passages are read for names
        self.titles = TitleIndex(graph)

    # -- one retrieval step -----------------------------------------------------------------------------
    def retrieve(self, query: str, *, k: int = 8, within: str | None = None, person: str = "") -> list[dict[str, Any]]:
        """One step: the hits, the walk and the names, fused. With ``within`` (a folder of the project), only that
        folder's documents and passages are found, walked to or followed by name (``search.in_scope``)."""
        hits = self.search.hybrid(query, k=k, within=within, person=person)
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
                if node and node["type"] in self.types and in_scope(node, within) and not hidden(node, person):
                    walked.append(nid)
                if len(walked) >= k:
                    break
        direct = [h["id"] for h in hits if h["type"] in self.types or
                  (h["text"] and h["type"] not in TEXT_TYPES and h["type"] != "document")]
        order = rrf([direct, walked])
        named: list[str] = []
        linked: list[str] = []
        if self.links and "chunk" in self.types:
            order, named, linked = self.follow_names(query, order)
            if within:
                order = [nid for nid in order if in_scope(self.graph.node(nid), within)]
        by_id = {h["id"]: h for h in hits}
        out = []
        for nid in order[:k]:
            tag = ("+graph" if nid in walked else "") + ("+title" if nid in named else "") + \
                ("+link" if nid in linked else "")
            if nid in by_id:
                h = dict(by_id[nid])
                h["via"] = h["via"] + tag
            else:
                node = self.graph.node(nid)
                if not node:
                    continue
                h = hit(node, 0.0, tag.lstrip("+") or "graph")
            out.append(h)
        return out

    def follow_names(self, query: str, order: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Links by name (``links.py``): the passages of the documents the question names, and of those the best
        passages name, fused with ``order`` by reciprocal rank — the question's own names count twice. Returns the
        new order, the named passages and the linked ones.

        Only a question that names a document is followed further: a question that names nothing (NQ's "who has
        the oldest team in the nba") gives the names in its top passages no anchor, and following them there cost
        NQ 8 points of recall@5 on the dev fifth; with the guard NQ is unchanged and the multi-hop sets keep their
        gain (benchmarks/RESULTS.md). The walk finds a multi-hop question's second hop but ranks it too low; a
        name in a top passage is the strongest pointer to it there is without a model."""
        index = self.titles
        rank = {nid: r for r, nid in enumerate(order)}

        def best(doc: str) -> str | None:  # the document's passage that ranks best, else its first
            chunks = index.chunks(doc)
            if not chunks:
                return None
            return min(chunks, key=lambda c: (rank.get(c["id"], len(rank)), int(c["id"] not in rank)))["id"]

        named: list[str] = []
        skip: set[str] = set()
        for title in index.named(query, exact=False):
            docs = index.documents(title, exact=False)
            skip.update(docs)
            ids = [c for c in (best(d) for d in docs) if c]
            named += sorted(ids, key=lambda c: rank.get(c, len(rank)))[:2]  # a title several documents share
        named = list(dict.fromkeys(named))
        if not named:  # the question names no document: nothing anchors the names in the passages
            return order, [], []
        seeds = [(self.graph.node(c), 1.0) for c in named]
        seeds += [(self.graph.node(c), 1.0 / (r + 2)) for r, c in enumerate(order[:self.link_seeds])
                  if c not in named]
        seeds = [(n, w) for n, w in seeds if n and n["type"] == "chunk"]
        scored = bridges(query, seeds, index, skip=skip, idf=self.search.idf(stems(query)))
        linked = []
        for doc, _ in sorted(scored.items(), key=lambda kv: -kv[1]):
            c = best(doc)
            if c and c not in linked:
                linked.append(c)
        return rrf([order, named, linked], weights=[1.0, 2.0, 1.0]), named, linked

    # -- the agentic loop ----------------------------------------------------------------------------------
    def ask(self, question: str, ctx: "Ctx", *, k: int = 8, max_rounds: int | None = None,
            within: str | None = None, person: str = "") -> dict[str, Any]:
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
        view: list[str] = []  # what the judge saw last, in its numbering
        relied: list[str] = []  # what it said bears on the answer
        shown: set[str] = set()  # everything it has seen
        sufficient = False
        missing = ""
        for r in range(rounds):
            todo = [q for q in dict.fromkeys(queries) if q not in asked]
            if not todo:
                break
            new, had = 0, len(evidence)
            found: list[list[str]] = []  # each query's hits, best first
            for q in todo:
                asked.append(q)
                ids = []
                for h in self.retrieve(q, k=k, within=within, person=person):
                    if h["id"] not in evidence:
                        evidence[h["id"]] = h
                        new += 1
                    ids.append(h["id"])
                found.append(ids)
            ctx.emit("rag.round", round=r + 1, queries=todo, new=new, total=len(evidence),
                     **_files(ctx, list(evidence.values())[had:], "found"))
            if not evidence:
                break
            if online:
                ahead = judge_view(relied or view, found, evidence)
                if not set(ahead) - shown:
                    break  # nothing the judge has not read: its last verdict stands
                view = ahead
                shown.update(view)
                try:
                    verdict = ctx.ask_json("rag.judge", None,
                                           prompts.rag_judge(question, render([evidence[i] for i in view],
                                                                              self.passage_chars)))
                    sufficient = bool(verdict.get("sufficient"))
                    missing = str(verdict.get("missing") or "")
                    queries = [str(q) for q in (verdict.get("next_queries") or []) if str(q).strip()][:3]
                    relied = [view[n - 1] for n in numbers(verdict.get("relevant"), len(view))]
                except (ValueError, AttributeError):
                    sufficient, queries = True, []
                if sufficient:
                    break
            else:
                cover = coverage(question, " ".join(h["name"] + " " + h["text"] for h in evidence.values()))
                sufficient = cover >= 0.7
                missing = "" if sufficient else f"term coverage {cover:.0%}"
                queries = self._offline_next(question, evidence, asked)
                if sufficient or new == 0:
                    break
        if online:  # the answer reads what the judge read, what it relied on first
            final = [evidence[i] for i in dict.fromkeys(relied + view)]
            system, user = prompts.rag_answer(question, render(final, self.passage_chars))
            answer = ctx.text("rag.answer", system, user)
            mode = "model"
        else:
            final = select_evidence(question, list(evidence.values()), max(k, 6))
            answer = extractive(question, final)
            mode = "extractive"
        answer, check = ground(answer, len(final))
        found = not said_not_found(answer)
        if not found:
            check["grounded"] = 1.0  # nothing is claimed
        ctx.emit("rag.answer", evidence=len(final), grounded=check["grounded"], mode=mode, **_files(ctx, final, "read"))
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
    """The ``n`` items an extractive answer (offline, no judge) may cite: the most similar to the question,
    passages from documents first (:func:`passages_first`)."""
    ranked = sorted((h for h in evidence if h["text"]),
                    key=lambda h: -similarity(question, h["name"] + " " + h["text"]))
    return passages_first(ranked, n)


def passages_first(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """At most ``n`` of ``items``, in their order, passages from documents before entity descriptions.

    A description is a summary the model wrote at extraction: short and full of names, it outranks a long
    passage on similarity alone, but it is second-hand. So the passages take the places and leave two (or
    fewer, if there are fewer) for descriptions, which carry the graph's links between them."""
    passages = [h for h in items if h["type"] in TEXT_TYPES]
    described = [h for h in items if h["type"] not in TEXT_TYPES]
    kept = passages[: max(0, n - min(2, len(described)))]
    return kept + described[: max(0, n - len(kept))]


JUDGE_VIEW = 12  # items the judge reads at once; the answer is written from the same items


def judge_view(carried: list[str], found: list[list[str]], evidence: dict[str, dict[str, Any]],
               cap: int = JUDGE_VIEW) -> list[str]:
    """What the judge reads next: what it kept from before, then this round's hits — each query's best in turn,
    passages before descriptions — with at least half the places left to the hits it has not read.

    The judge used to read the first twelve items gathered. The first round alone gathers up to 32 (the question
    and three planned queries, eight hits each), so the hits of its own follow-up queries never reached it, and
    the answer was then written from items picked again by word overlap — which drops a bridge passage."""
    order: list[str] = []
    for rank in range(max((len(f) for f in found), default=0)):
        for hits in found:
            if rank < len(hits) and hits[rank] not in order:
                order.append(hits[rank])
    fresh = [evidence[i] for i in order if i not in carried and evidence[i].get("text")]
    keep = carried[: cap - min(cap // 2, len(fresh))]
    return keep + [h["id"] for h in passages_first(fresh, cap - len(keep))]


def numbers(value: Any, n: int) -> list[int]:
    """The evidence numbers a judge named (``[2, "3", "[5]"]``), each once, those from 1 to ``n`` only."""
    out: list[int] = []
    for item in value if isinstance(value, list) else []:
        m = re.fullmatch(r"\[?\s*(\d{1,3})\s*\]?", str(item).strip())
        if m and 1 <= int(m.group(1)) <= n and int(m.group(1)) not in out:
            out.append(int(m.group(1)))
    return out


def render(evidence: list[dict[str, Any]], chars: int = PASSAGE_CHARS) -> str:
    return "\n\n".join(f"[{i + 1}] ({h.get('source') or h['type']}: {h['name']})\n{clip(h['text'], chars)}"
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


_NOT_FOUND = re.compile(r"not found in (?:the )?memory|в памяти не найден|не найден\w* в памяти", re.I)


def said_not_found(answer: str) -> bool:
    """Whether an answer says the evidence does not hold it: the engine's own sentence, or a model's answer whose
    first sentence says it was not found in memory (as the answer prompt asks) and cites nothing. Such an answer
    may go on to cite what it did find on the way — a film's director, but not where the director was born. An
    answer that opens with a cited fact and names a missing detail later answered the question."""
    if answer in (NOT_FOUND_EN, NOT_FOUND_RU):
        return True
    first = _SENT.split(answer.strip(), 1)[0]
    return bool(_NOT_FOUND.search(first)) and not _CITE.search(first)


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


def _files(ctx: "Ctx", hits: list[dict[str, Any]], how: str) -> dict[str, Any]:
    """The files and pages passages are from, for the graph of the run (NG-1404)."""
    root = getattr(getattr(getattr(ctx, "engine", None), "tools", None), "root", None)
    found = places(root, (h.get("source") for h in hits), how) if root is not None else []
    return {"files": found} if found else {}


def _candidate_names(text: str) -> list[str]:
    from .ingest import heuristic_entities

    return [name for name, _ in heuristic_entities(text, limit=8)]
