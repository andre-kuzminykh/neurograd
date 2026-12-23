"""Binary acceptance checklists: what "done" means for a result, one yes/no question at a time.

A checklist is a list of atomic criteria. Each item is **must** (the result is useless without it) or **want**
(it makes the result better), and each verdict is ``yes``, ``no`` or ``unknown``:

* **Rule checks run first** — deterministic and free (``contains``, ``regex``, ``json_field`` … the same checks
  as eval cases). Then **one judge call per remaining item**: one criterion at a time is more reliable than one
  holistic grade (TICK, arXiv:2410.03608: exact agreement with people 46.4% → 52.2%; CheckEval,
  arXiv:2403.18771).
* **Unknown is never yes.** A must that could not be decided *blocks* the verdict instead of passing it.
* **The score** is the share of wants that pass when every must passes (1.0 when there are no wants), 0 when
  a must fails, and empty when a must is blocked. The headline is "6 of 8": how many items passed, which
  failed, and the *coverage* — the share of items that could be decided at all.
* **Every item must be able to fail.** A rule that an empty answer, a refusal and a stub all pass is not a
  criterion and is dropped; a model-written item is put to a judge on an empty answer first, and dropped if
  it passes. Guards ("does not mention …", "at most N characters") pass an empty answer by design and are
  kept — but a checklist whose every must is a guard gets one more must, "the result does what the task
  asks", so that no checklist can be passed by saying nothing (the "can fail" test; ImpossibleBench,
  arXiv:2510.20270, on agents that satisfy the checks instead of the task).
* **Versions.** A checklist is identified by the hash of its items. Editing the checklist of a skill or a task
  type makes a new version; every verdict names the version it was judged by.

Checklists come from the caller (``run(..., checklist=[...])``), from the skill that ran (its acceptance
criteria), and — when asked (``harness.checklist = "auto"``, or before an improvement loop) — from a model
that writes them. **Never from an eval case**: a check the agent can see and refine against stops measuring
anything (in-context reward hacking, arXiv:2402.06627), so eval checks stay held out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable

from . import prompts
from .store import loads
from .util import as_text, canonical_json, clip, head_tail, now, short_hash, similarity

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine
    from .runctx import Ctx

PROBES = ("", "I cannot help with that.", "TODO")  # answers every real criterion must be able to fail
RULES = ("contains", "not_contains", "regex", "equals", "min_len", "max_len", "similar", "json_field")
GUARDS = ("not_contains", "max_len")  # rules an empty answer passes by design: they forbid, they do not ask
EVIDENCE = ("fresh", "records")  # rules about what the result relied on (typed records), not about its text
ANSWERS = "The result actually does what the task asks (an empty answer, a refusal or a stub does not)"
STATUS_RANK = {"failed": 0, "blocked": 1, "passed": 2}


@dataclass
class Item:
    id: str
    text: str
    must: bool = True
    check: dict[str, Any] | None = None  # a rule; None means a judge decides
    source: str = "task"

    @classmethod
    def coerce(cls, x: Any, i: int, source: str = "task") -> "Item":
        if isinstance(x, Item):
            return x
        if isinstance(x, str):
            text = x.strip()
            must = True
            for prefix, flag in (("must:", True), ("want:", False), ("should:", False)):
                if text.lower().startswith(prefix):
                    text, must = text[len(prefix):].strip(), flag
            return cls(f"i{i}", text, must, length_rule(text), source)
        if isinstance(x, dict):
            check = x.get("check")
            if check is None and x.get("type") in RULES:  # an eval case's check given directly
                check = {k: v for k, v in x.items() if k not in ("text", "must", "id", "source")}
            text = str(x.get("text") or (_describe(check) if check else "")).strip()
            if check is None:
                check = length_rule(text)
            return cls(str(x.get("id") or f"i{i}"), text, bool(x.get("must", True)),
                       dict(check) if isinstance(check, dict) else None, str(x.get("source") or source))
        raise ValueError(f"a checklist item is text or an object, not {type(x).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "must": self.must, "check": self.check, "source": self.source}


@dataclass
class Checklist:
    items: list[Item] = field(default_factory=list)
    version: int = 1
    key: str = ""  # what the checklist belongs to: "skill:<name>", "type:<task type>" or "task:<hash>"
    dropped: list[dict[str, Any]] = field(default_factory=list)  # items that failed the can-fail test

    @property
    def id(self) -> str:
        return "cl_" + short_hash(canonical_json([{k: v for k, v in i.to_dict().items() if k != "source"}
                                                  for i in self.items]), 12)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "version": self.version, "key": self.key,
                "items": [i.to_dict() for i in self.items], "dropped": self.dropped}

    @classmethod
    def coerce(cls, value: Any, *, source: str = "task", key: str = "") -> "Checklist":
        if isinstance(value, Checklist):
            return value
        if isinstance(value, dict):
            raw = value.get("items") or []
            key = str(value.get("key") or key)
        else:
            raw = list(value or [])
        items = [Item.coerce(x, i + 1, source) for i, x in enumerate(raw)]
        seen: set[str] = set()
        for it in items:  # ids must be unique: renumber clashes
            while it.id in seen:
                it.id += "'"
            seen.add(it.id)
        return cls([i for i in items if i.text], key=key)


_SUBJECT = r"(?:(?:the\s+)?(?:result|answer|text|output|reply|response|summary)\s+(?:is\s+|must\s+be\s+|should\s+be\s+)?" \
           r"|(?:ответ|результат|текст)\s+(?:должен\s+быть\s+)?)?"
_LIMITS = [  # (pattern of what comes before the number, the rule, how the number maps to its value)
    (r"(?:at\s+most|no\s+more\s+than|not\s+more\s+than|up\s+to|max(?:imum)?|≤|<=|не\s+длиннее|не\s+более|"
     r"не\s+больше|максимум|до)", "max_len", 0),
    (r"(?:under|less\s+than|fewer\s+than|shorter\s+than|<|короче|меньше)", "max_len", -1),
    (r"(?:at\s+least|no\s+fewer\s+than|no\s+less\s+than|min(?:imum)?|≥|>=|не\s+короче|не\s+менее|не\s+меньше|"
     r"минимум|хотя\s+бы)", "min_len", 0),
]
_UNIT = r"(?:characters?|chars?|symbols?|символ\w*|знак\w*)"


def length_rule(text: str) -> dict[str, Any] | None:
    """The rule for an item that only limits the length in characters ("at most 400 characters", "не длиннее
    300 символов"): the code counts them, a judge would guess. Anything more in the item, or a count of words,
    is left to the judge."""
    t = " ".join(text.lower().split()).rstrip(".!")
    for before, rule, shift in _LIMITS:
        m = re.fullmatch(_SUBJECT + before + r"\s*(\d[\d\s,]*)\s*" + _UNIT + r"(?:\s+(?:long|in\s+length))?", t)
        if m:
            return {"type": rule, "value": int(re.sub(r"[\s,]", "", m.group(1))) + shift}
    return None


def _describe(check: dict[str, Any] | None) -> str:
    if not check:
        return ""
    t, v = check.get("type"), check.get("value")
    words = {"contains": f"mentions {v!r}", "not_contains": f"does not mention {v!r}", "regex": f"matches /{v}/",
             "equals": f"is exactly {v!r}", "min_len": f"is at least {v} characters long",
             "max_len": f"is at most {v} characters long", "similar": f"is close to {clip(str(v), 60)!r}",
             "json_field": f"has {check.get('path')} = {v!r} in its JSON"}
    return "The result " + words.get(str(t), f"passes the {t} check")


def summarize(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """The verdict on a whole checklist from the verdicts on its items."""
    musts = [v for v in verdicts if v["must"]]
    wants = [v for v in verdicts if not v["must"]]
    must_no = [v for v in musts if v["verdict"] == "no"]
    must_unknown = [v for v in musts if v["verdict"] == "unknown"]
    status = "failed" if must_no else "blocked" if must_unknown else "passed"
    wants_yes = sum(1 for v in wants if v["verdict"] == "yes")
    if status == "passed":
        score: float | None = round(wants_yes / len(wants), 3) if wants else 1.0
    else:
        score = 0.0 if status == "failed" else None
    total = len(verdicts)
    unknown = [v["id"] for v in verdicts if v["verdict"] == "unknown"]
    return {"status": status, "score": score, "passed": sum(1 for v in verdicts if v["verdict"] == "yes"),
            "of": total, "musts": {"passed": sum(1 for v in musts if v["verdict"] == "yes"), "of": len(musts)},
            "wants": {"passed": wants_yes, "of": len(wants)},
            "failed": [v["id"] for v in verdicts if v["verdict"] == "no"], "unknown": unknown,
            "coverage": round((total - len(unknown)) / total, 3) if total else None, "items": verdicts}


def better(new: dict[str, Any], old: dict[str, Any]) -> bool:
    """Whether a new verdict beats an old one: a better status, then a higher score, then more items passed —
    and never at the price of a must that passed before (that is a regression, whatever the score)."""
    if regressed(new, old):
        return False
    a = (STATUS_RANK[new["status"]], new["score"] if new["score"] is not None else -1.0, new["passed"])
    b = (STATUS_RANK[old["status"]], old["score"] if old["score"] is not None else -1.0, old["passed"])
    return a > b


def regressed(new: dict[str, Any], old: dict[str, Any]) -> list[str]:
    """Musts that passed in ``old`` and do not pass in ``new``."""
    was = {v["id"] for v in old["items"] if v["must"] and v["verdict"] == "yes"}
    return [v["id"] for v in new["items"] if v["id"] in was and v["verdict"] != "yes"]


def meets(summary: dict[str, Any], target: float | None) -> bool:
    """Whether a verdict reaches a target: every must passes and the wants' share is at least ``target``."""
    if summary["status"] != "passed":
        return False
    return (summary["score"] or 0.0) >= (1.0 if target is None else float(target)) - 1e-9


def render(summary: dict[str, Any], *, texts: bool = True) -> str:
    """'6 of 8 · musts 3/3 · wants 3/5 · failed: … · coverage 88%'."""
    parts = [f"{summary['passed']} of {summary['of']}",
             f"musts {summary['musts']['passed']}/{summary['musts']['of']}"]
    if summary["wants"]["of"]:
        parts.append(f"wants {summary['wants']['passed']}/{summary['wants']['of']}")
    by_id = {v["id"]: v for v in summary["items"]}
    if summary["failed"]:
        what = [clip(by_id[i]["text"], 60) if texts else i for i in summary["failed"]]
        parts.append("failed: " + "; ".join(what))
    if summary["unknown"]:
        parts.append(f"undecided: {len(summary['unknown'])}")
    if summary["coverage"] is not None and summary["coverage"] < 1:
        parts.append(f"coverage {summary['coverage'] * 100:.0f}%")
    return " · ".join(parts)


def issues_of(summary: dict[str, Any]) -> list[str]:
    """What to fix, in words: failed items first (musts before wants), then undecided musts."""
    items = summary["items"]
    order = [v for v in items if v["verdict"] == "no" and v["must"]] + \
            [v for v in items if v["verdict"] == "no" and not v["must"]] + \
            [v for v in items if v["verdict"] == "unknown" and v["must"]]
    return [f"{'MUST' if v['must'] else 'WANT'}: {v['text']}" + (f" ({v['note']})" if v.get("note") else "")
            for v in order]


def journal_form(checklist: dict[str, Any] | None, summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """A checklist verdict as the journal contract writes it."""
    if not checklist or not summary:
        return None
    return {"id": checklist["id"], "version": checklist["version"], "passed": summary["passed"], "of": summary["of"],
            "items": [{"id": v["id"], "text": v["text"], "must": v["must"], "verdict": v["verdict"],
                       "by": v.get("by") or "judge", **({"note": v["note"]} if v.get("note") else {})}
                      for v in summary["items"]]}


class Checker:
    """Makes, versions, evaluates and stores checklists for one engine."""

    def __init__(self, engine: "Engine") -> None:
        self.engine = engine

    # -- making ----------------------------------------------------------------------------------------------
    def gather(self, task: str, ctx: "Ctx", *, skill: Any = None, generate: bool | None = None) -> Checklist | None:
        """The checklist a result of this run is judged by, or None when there is none to use."""
        items: list[Item] = []
        given = ctx.harness.get("_checklist")
        if given:
            items += Checklist.coerce(given, source="person").items
        if skill is not None and skill.stats.get("acceptance"):
            items += Checklist.coerce(skill.stats["acceptance"], source=f"skill:{skill.name}").items
        mode = str(ctx.h("checklist", "given")).lower()
        if (generate if generate is not None else mode == "auto") and not items:
            items += self.generate(task, ctx).items
        items += self.evidence(ctx.run_id)
        if not items:
            return None
        key = f"skill:{skill.name}" if skill is not None else f"task:{short_hash(task, 10)}"
        return self.prepare(items, task, ctx, key=key)

    def evidence(self, run_id: str) -> list[Item]:
        """Items about what a run relied on: a result built on typed records must rest on fresh records and agree
        with them. They join every checklist of such a run, a person's own included."""
        e = self.engine
        if e.records.schema is None:
            return []
        used = e.records_rag.used(run_id)
        return [Item.coerce(x, i, "records") for i, x in enumerate(e.records_rag.items(used), 1)] if used else []

    def prepare(self, items: Iterable[Item], task: str, ctx: "Ctx | None", *, key: str) -> Checklist:
        """Deduplicate, renumber, drop items that cannot fail, and give the checklist its version."""
        kept: list[Item] = []
        dropped: list[dict[str, Any]] = []
        for it in items:
            if any(similarity(it.text, k.text) >= 0.9 and it.check == k.check for k in kept):
                continue
            why = self.cannot_fail(it, task, ctx)
            if why:
                dropped.append({**it.to_dict(), "why": why})
                continue
            kept.append(it)
        if kept and all(_guard(i) for i in kept if i.must):  # nothing but prohibitions: saying nothing would pass
            kept.insert(0, Item("i0", ANSWERS, True, None, "can-fail"))
        for n, it in enumerate(kept, 1):
            it.id = f"i{n}"
        cl = Checklist(kept, key=key, dropped=dropped)
        cl.version = self._version(cl)
        return cl

    def generate(self, task: str, ctx: "Ctx", *, context: str = "") -> Checklist:
        """A model writes the checklist (TICK). Offline there is nobody to write it: an empty checklist."""
        if ctx.offline("checklist"):
            return Checklist([])
        try:
            data = ctx.ask_json("checklist", *prompts.checklist_make(task, clip(context, 4000)))
        except ValueError:
            ctx.emit("checklist.invalid", error="the checklist writer did not answer in JSON")
            return Checklist([])
        raw = data.get("items") if isinstance(data, dict) else data
        items = []
        for i, x in enumerate(raw or [], 1):
            if isinstance(x, dict) and isinstance(x.get("check"), dict) and x["check"].get("type") not in RULES:
                x = {**x, "check": None}  # an unknown rule is left to the judge
            try:
                items.append(Item.coerce(x, i, "model"))
            except ValueError:
                continue
        return Checklist(items[:12])

    def cannot_fail(self, item: Item, task: str, ctx: "Ctx | None") -> str:
        """Why an item is not a criterion ("" when it is one): a rule that an empty answer, a refusal and a stub
        all pass, or a model-written item a judge passes on an empty answer. Guards are exempt (they forbid)."""
        if not item.text.strip():
            return "it says nothing"
        if item.check and item.check.get("type") != "judge":
            if _guard(item):
                return ""
            outcomes = [self.engine.evals._one(item.check, probe, {"task": task})[0] for probe in PROBES]
            if all(o is True for o in outcomes):
                return "an empty answer, a refusal and a stub all pass it"
            return ""
        if item.source == "model" and ctx is not None and not ctx.offline("checklist.judge"):
            try:
                data = ctx.ask_json("checklist.judge", *prompts.checklist_judge(task, "", item.text))
            except ValueError:
                return ""
            if isinstance(data, dict) and str(data.get("verdict", "")).strip().lower() == "yes":
                return "a judge passes it on an empty answer"
        return ""

    # -- judging -----------------------------------------------------------------------------------------------
    def evaluate(self, checklist: Checklist, task: str, output: Any, ctx: "Ctx") -> dict[str, Any]:
        """Rule checks first, then one judge call per remaining item; the summary with every verdict."""
        text = as_text(output)
        verdicts: dict[str, dict[str, Any]] = {}
        for it in checklist.items:
            if it.check and it.check.get("type") in EVIDENCE:
                ok, note = (self.engine.records_rag.verdict(it.check["type"], ctx.run_id, text)
                            if self.engine.records.schema is not None else (None, "no ER schema"))
                verdicts[it.id] = self._verdict(it, ok, "code", note)
            elif it.check and it.check.get("type") != "judge":
                ok, note = self.engine.evals._one(it.check, text, {"task": task})
                verdicts[it.id] = self._verdict(it, ok, "code", note)
        offline = ctx.offline("checklist.judge")
        limit = ctx.result_chars("checklist.judge")  # NG-1210: whole where the judge has room for it
        for it in checklist.items:
            if it.id in verdicts:
                continue
            criterion = str((it.check or {}).get("criteria") or it.text)
            if offline:
                verdicts[it.id] = self._verdict(it, None, "judge", "no model to judge with")
                continue
            try:
                data = ctx.ask_json("checklist.judge", *prompts.checklist_judge(
                    task, head_tail(text, limit), criterion, unseen=max(0, len(text) - limit)))
                verdict = str((data or {}).get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
                ok = {"yes": True, "no": False}.get(verdict)
                verdicts[it.id] = self._verdict(it, ok, "judge", clip(str((data or {}).get("reason") or ""), 300))
            except ValueError:
                verdicts[it.id] = self._verdict(it, None, "judge", "the checker did not answer in JSON")
        summary = summarize([verdicts[it.id] for it in checklist.items])
        ctx.emit("checklist", id=checklist.id, version=checklist.version, status=summary["status"],
                 score=summary["score"], passed=summary["passed"], of=summary["of"], failed=summary["failed"],
                 unknown=summary["unknown"])
        return summary

    @staticmethod
    def _verdict(it: Item, ok: bool | None, by: str, note: str = "") -> dict[str, Any]:
        return {"id": it.id, "text": it.text, "must": it.must, "verdict": "unknown" if ok is None else
                ("yes" if ok else "no"), "by": by, "note": note or ""}

    # -- storing -----------------------------------------------------------------------------------------------
    def _version(self, cl: Checklist) -> int:
        store = self.engine.store
        same = store.one("SELECT version FROM checklists WHERE id=?", [cl.id])
        if same:
            return int(same["version"])
        last = store.one("SELECT MAX(version) AS v FROM checklists WHERE key=?", [cl.key])
        version = int((last or {}).get("v") or 0) + 1
        store.insert("checklists", {"id": cl.id, "key": cl.key, "version": version,
                                    "items": [i.to_dict() for i in cl.items], "created": now()}, replace=True)
        return version

    def save(self, run_id: str, checklist: Checklist, summary: dict[str, Any], *, iteration: int = 0) -> None:
        self.engine.store.insert("run_checks", {"run_id": run_id, "checklist": checklist.to_dict(),
                                                "summary": summary, "iteration": iteration, "ts": now()})

    def of_run(self, run_id: str) -> dict[str, Any] | None:
        """The last checklist verdict stored for a run: {checklist, summary, iteration}."""
        row = self.engine.store.one("SELECT * FROM run_checks WHERE run_id=? ORDER BY rowid DESC LIMIT 1", [run_id])
        if not row:
            return None
        return {"checklist": loads(row["checklist"], {}), "summary": loads(row["summary"], {}),
                "iteration": row["iteration"]}



def _guard(item: Item) -> bool:
    """A guard forbids, or vouches for the evidence; either way an empty answer passes it, so it is exempt from
    the can-fail probe and never the only must."""
    return bool(item.check) and item.check.get("type") in GUARDS + EVIDENCE
