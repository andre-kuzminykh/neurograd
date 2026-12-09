"""Agentic RAG over typed records, as of a date, with an evidence gate.

A business question has a date, said or not: "which invoices are overdue?" means *today*; "who headed Sales on
1 March?" means 1 March. The answer is assembled from the records that held then — as known now, or, with
``known``, as known on the day a decision was made (what that decision could have seen):

1. **Seeds** — BM25 over each record's facts, plus the records the question names by key or name, plus a share
   for every record of a type the question names ("invoices" → INVOICE).
2. **Walk** — personalized PageRank over the links that held at that date (HippoRAG's walk, on the typed
   graph): the contract an invoice bills, the customer it is with, the payments that settle it.
3. **Answer** — a model answers from the numbered records only, citing each fact; offline the answer is the
   records' own facts, each with its citation.
4. **The evidence gate** — the answer passes only if it is grounded (a share of its fact sentences carry a
   citation), every record it relies on is **fresh** (not changed since it was known, not past its type's
   freshness window) and it **agrees with the records** (no status or amount the cited records contradict).
   Leaving out the freshness criterion costs decision accuracy (18.1 points in Risk-aware decisions,
   arXiv:2612.05236, as reported by its author). A failed gate is reported, never hidden.

The checks the gate uses are the schema's answer checks: they raise alarms that people settle, so their
false-alarm rate is measured (``records.alarms``).
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..data.rag import NOT_FOUND_EN, NOT_FOUND_RU, _SENT, ground, is_russian
from ..skills.rag import ppr
from ..util import bm25, clip, stems
from .schema import Schema, instant, parse_number, show

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..runctx import Ctx

_CITE = re.compile(r"\[(\d{1,3})\]")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_AMOUNT = re.compile(r"(?<![\w.,])(\d{1,3}(?:[ ,. ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?![\w])")
CURRENCY = re.compile(r"(eur|euro|euros|€|usd|dollars?|\$|rub|руб\w*|₽|rubles?|roubles?)", re.I)
FRESH = "fresh"
AGREES = "records"


class RecordsRAG:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine

    @property
    def schema(self) -> Schema:
        return self.engine.records.need_schema()

    # -- retrieval ------------------------------------------------------------------------------------------------
    def search(self, question: str, *, at: Any = None, known: Any = None, k: int = 8) -> list[dict[str, Any]]:
        """Records that answer the question as of ``at``: [{"record": version, "score", "via"}], best first."""
        recs = self.engine.records
        schema = self.schema
        pool = recs.find(at=at, known=known, limit=1_000_000)
        if not pool:
            return []
        docs = [stems(f"{recs.line(r, times=False)} {schema.entities[r['type']].get('description', '')}")
                for r in pool]
        scores = bm25(stems(question), docs)
        top = max(scores) if scores and max(scores) > 0 else 1.0
        low = question.lower()
        named = set()
        for i, r in enumerate(pool):
            name = str(r["attrs"].get("name") or "")
            if re.search(rf"(?<![\w-]){re.escape(r['key'].lower())}(?![\w-])", low) or \
                    (len(name) >= 3 and name.lower() in low):
                scores[i] += top + 1.0
                named.add(r["id"])
        for t in schema.mentioned(question):
            for i, r in enumerate(pool):
                if r["type"] == t:
                    scores[i] += 0.25 * top
        order = sorted(range(len(pool)), key=lambda i: -scores[i])
        seeds = {pool[i]["id"]: scores[i] for i in order[:k] if scores[i] > 0}
        if not seeds:
            return []
        by_id = {r["id"]: r for r in pool}
        adj: dict[str, dict[str, float]] = {}
        for ln in recs.links(at=at, known=known):
            if ln["src"] in by_id and ln["dst"] in by_id:
                adj.setdefault(ln["src"], {})[ln["dst"]] = 1.0
                adj.setdefault(ln["dst"], {})[ln["src"]] = 1.0
        mass = ppr(list(by_id), adj, seeds) if adj else {}
        best = max(seeds.values())
        peak = max(mass.values()) if mass else 0.0
        hits = [{"record": by_id[rid], "score": round(s, 4), "via": "named" if rid in named else "match"}
                for rid, s in seeds.items()]
        extra = sorted(((rid, m) for rid, m in mass.items() if rid not in seeds and m > 0), key=lambda x: -x[1])
        for rid, m in extra[: max(2, k // 2)]:
            hits.append({"record": by_id[rid], "score": round(0.5 * best * m / peak, 4) if peak else 0.0,
                         "via": "graph"})
        hits.sort(key=lambda h: -h["score"])
        return hits[: k + max(2, k // 2)]

    # -- the answer ---------------------------------------------------------------------------------------------------
    def ask(self, question: str, ctx: "Ctx | None" = None, *, at: Any = None, known: Any = None,
            k: int | None = None) -> dict[str, Any]:
        e = self.engine
        recs = e.records
        cfg = e.workspace.config.get("records") or {}
        found_date = _DATE.search(question)
        at_ = instant(at if at not in (None, "") else (found_date.group(1) if found_date else None))
        known_ = instant(known)
        hits = self.search(question, at=at_, known=known_, k=int(k or cfg.get("k", 8)))
        evidence = []
        for n, h in enumerate(hits, 1):
            r = h["record"]
            changed = recs.changed_since(r) if known_ < instant() else None
            evidence.append({"n": n, "id": r["id"], "vid": r["vid"], "type": r["type"], "key": r["key"],
                             "attrs": r["attrs"], "valid_from": r["valid_from"], "valid_to": r["valid_to"],
                             "recorded": r["recorded"], "confirmed": r["confirmed"], "source": r.get("source") or "",
                             "via": h["via"], "score": h["score"], "line": recs.line(r),
                             "stale": recs.stale(r, at_),
                             "changed": (f"{r['id']} changed on {show(changed)}, after {show(known_)}"
                                         if changed else None)})
        ids = {x["id"] for x in evidence}
        links = [{"rel": ln["rel"], "src": ln["src"], "dst": ln["dst"]} for ln in recs.links(at=at_, known=known_)
                 if ln["src"] in ids and ln["dst"] in ids]
        online = ctx is not None and not ctx.offline("records.answer")
        if not evidence:
            answer, mode = (NOT_FOUND_RU if is_russian(question) else NOT_FOUND_EN), "none"
        elif online:
            system, user = prompts.records_answer(question, show(at_), render(evidence, links),
                                                  self.schema.describe(sorted({x["type"] for x in evidence})))
            answer, mode = ctx.text("records.answer", system, user), "model"  # type: ignore[union-attr]
        else:
            answer, mode = extractive(question, evidence), "extractive"
        answer, check = ground(answer, len(evidence))
        cited = sorted({int(m) for m in _CITE.findall(answer) if 1 <= int(m) <= len(evidence)})
        used = [evidence[n - 1] for n in cited] or evidence  # nothing cited: everything shown is relied on
        stale = [x["stale"] or x["changed"] for x in used if x["stale"] or x["changed"]]
        alarms = answer_alarms(self.schema, answer, [recs.version(x["vid"]) for x in used])
        reasons = []
        floor = float(cfg.get("min_grounded", 0.8))
        if not evidence:
            reasons.append(f"no record that holds on {show(at_)} answers it")
        elif check["grounded"] < floor:
            reasons.append(f"only {check['grounded']:.0%} of the fact sentences cite a record (at least {floor:.0%})")
        if stale:
            reasons.append("evidence may be out of date: " + "; ".join(stale[:3]))
        if alarms:
            reasons.append("the answer contradicts the records: " + "; ".join(a["detail"] for a in alarms[:3]))
        gate = {"passed": not reasons, "reasons": reasons}
        result = {"answer": answer, "mode": mode, "as_of": at_, "known": known_, "found": bool(evidence),
                  "evidence": [{k2: v for k2, v in x.items() if k2 != "attrs"} for x in evidence], "links": links,
                  "cited": cited, "stale": stale, "alarms": alarms, "gate": gate, **check}
        if ctx is not None:
            for a in alarms:
                e.alarms.raise_alarm(a["check"], kind="answer", record=a["record"], run_id=ctx.run_id,
                                     detail=a["detail"])
            ctx.emit("records.answer", question=clip(question, 300), as_of=at_, known=known_,
                     evidence=[x["id"] for x in evidence], vids=[x["vid"] for x in used], cited=cited, stale=stale,
                     alarms=[a["check"] for a in alarms], gate=gate, grounded=check["grounded"], mode=mode)
        return result

    # -- the run's checklist items -------------------------------------------------------------------------------------
    def used(self, run_id: str) -> list[dict[str, Any]]:
        """What the run's own records answers relied on (the data of its ``records.answer`` events)."""
        rows = self.engine.store.query("SELECT data FROM events WHERE run_id=? AND type='records.answer' ORDER BY id",
                                       [run_id])
        from ..store import loads

        return [loads(r["data"], {}) or {} for r in rows]

    def items(self, used: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Checklist items for a result built on records: the evidence is fresh (must), and the result agrees
        with the records (must, or a want while the answer checks are measured as noisy)."""
        dates = sorted({show(u.get("as_of")) for u in used if u.get("as_of")})
        noisy = any(self.engine.alarms.noisy(c) for c in ("answer-enum", "answer-number"))
        return [
            {"text": f"The records relied on are current as of {', '.join(dates) or 'the date asked'}: none changed "
                     f"since, none past its freshness window", "must": True, "check": {"type": FRESH}},
            {"text": "The result agrees with the records it relies on (statuses and amounts as recorded)",
             "must": not noisy, "check": {"type": AGREES}},
        ]

    def verdict(self, kind: str, run_id: str, text: str) -> tuple[bool | None, str]:
        used = self.used(run_id)
        if not used:
            return None, "the run relied on no records"
        if kind == FRESH:
            stale = [s for u in used for s in (u.get("stale") or [])]
            return (not stale), ("; ".join(stale[:3]) if stale else
                                 f"{sum(len(u.get('vids') or []) for u in used)} record(s), all current")
        versions = [v for u in used for v in (self.engine.records.version(vid) for vid in u.get("vids") or []) if v]
        alarms = answer_alarms(self.schema, text, versions)
        for a in alarms:
            self.engine.alarms.raise_alarm(a["check"], kind="answer", record=a["record"], run_id=run_id,
                                           detail=a["detail"])
        return (not alarms), ("; ".join(a["detail"] for a in alarms[:3]) if alarms else
                              f"agrees with {len(versions)} record(s)")


# -- helpers -------------------------------------------------------------------------------------------------------------
def render(evidence: list[dict[str, Any]], links: list[dict[str, Any]]) -> str:
    lines = []
    for x in evidence:
        flags = [w for w in (("STALE: " + x["stale"]) if x["stale"] else "",
                             ("CHANGED: " + x["changed"]) if x["changed"] else "") if w]
        lines.append(f"[{x['n']}] {x['line']}" + (f"  !! {' | '.join(flags)}" if flags else ""))
    if links:
        lines.append("Links: " + "; ".join(f"{ln['src']} -{ln['rel']}-> {ln['dst']}" for ln in links[:40]))
    return "\n".join(lines)


def extractive(question: str, evidence: list[dict[str, Any]], n: int = 5) -> str:
    """The records' own facts, best first, each with its citation (no model, nothing invented)."""
    out = []
    for x in evidence[:n]:
        line = x["line"].split(" (holds ", 1)[0]
        flag = " (may be out of date)" if x["stale"] or x["changed"] else ""
        out.append(f"{line}{flag} [{x['n']}].")
    return "\n".join(out)


def answer_alarms(schema: Schema, answer: str, versions: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Statuses and amounts an answer states that the records it relies on contradict.

    A sentence is checked against the records it names (by key or name). An enum value it states for a record
    must be the record's; a sum of money it states must be one of the amounts of a record it names. These
    checks fire on negations ("not paid yet") and on figures from elsewhere: their alarms are measured, not
    trusted."""
    recs = [v for v in versions if v]
    out: list[dict[str, Any]] = []
    seen = set()
    for sentence in (s.strip() for s in _SENT.split(answer or "") if s.strip()):
        sentence = _CITE.sub("", sentence).strip()  # a citation marker is not a figure: "EUR [5]"
        low = sentence.lower()
        named = [v for v in recs if _names(v, low)]
        if not named:
            continue
        for v in named:
            spec = schema.attributes(v["type"])
            for a, sp in spec.items():
                if sp["type"] != "enum" or a not in v["attrs"]:
                    continue
                said = [str(val) for val in sp["values"]
                        if re.search(rf"(?<![\w-]){re.escape(str(val).lower())}(?![\w-])", low)]
                others = {str(o["attrs"].get(a)) for o in named if o is not v and o["type"] == v["type"]}
                wrong = [s for s in said if s != str(v["attrs"][a]) and s not in others]
                if said and str(v["attrs"][a]) not in said and wrong:
                    _add(out, seen, f"answer-enum:{v['type']}.{a}", v["id"],
                         f"the answer says {v['key']} is {wrong[0]}; the record says {a} {v['attrs'][a]} "
                         f"(from {show(v['valid_from'])})", sentence)
        amounts = [float(x["attrs"][a]) for x in named for a, sp in schema.attributes(x["type"]).items()
                   if sp.get("unit") == "currency" and isinstance(x["attrs"].get(a), (int, float))]
        if not amounts:
            continue
        for value in _money(sentence):
            if all(abs(value - known) > 0.005 * max(1.0, known) for known in amounts):
                v = next(x for x in named if any(sp.get("unit") == "currency"
                                                  for sp in schema.attributes(x["type"]).values()))
                attr = next(a for a, sp in schema.attributes(v["type"]).items() if sp.get("unit") == "currency")
                _add(out, seen, f"answer-number:{v['type']}.{attr}", v["id"],
                     f"the answer gives {value:g} for {v['key']}; the records it names have "
                     f"{', '.join(f'{x:g}' for x in sorted(set(amounts)))}", sentence)
    return out


def _names(v: dict[str, Any], low: str) -> bool:
    name = str(v["attrs"].get("name") or "")
    return bool(re.search(rf"(?<![\w-]){re.escape(v['key'].lower())}(?![\w-])", low)) or \
        (len(name) >= 3 and name.lower() in low)


def _money(sentence: str) -> list[float]:
    """Sums of money in a sentence: numbers with a currency next to them."""
    out = []
    for m in _AMOUNT.finditer(sentence):
        before, after = sentence[max(0, m.start() - 6):m.start()], sentence[m.end():m.end() + 9]
        if CURRENCY.search(before) or CURRENCY.match(after.strip()):
            try:
                out.append(parse_number(m.group(1)))
            except ValueError:
                continue
    return out


def _add(out: list[dict[str, Any]], seen: set, check: str, record: str, detail: str, sentence: str) -> None:
    if (check, record, detail) in seen:
        return
    seen.add((check, record, detail))
    out.append({"check": check, "record": record, "detail": detail, "sentence": clip(sentence, 200)})
