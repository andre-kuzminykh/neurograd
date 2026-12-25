"""How each person likes answers (NG-1340…1345): short lines in their own words, each with where it came from and when.

A line is kept when the person says it ("always give me prices with VAT"), with a word back and a way to undo it, or
when they accept one proposed from their own repeated corrections. A wish about one answer ("shorter, please") is not
kept, and nothing is ever kept silently.

It is strictly the person's own. Every function here takes the person who acts and works on their lines alone: there is
no way to name somebody else, so no surface can show or change another person's by mistake. The lines go into the prompt
of an answer that person gets, after the work's rules (``prompts.person_preferences``); they give no right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Iterable

from .. import prompts
from ..prompts import WISH_KINDS
from ..store import loads
from ..util import clip, new_id, now, similarity
from .access import Person
from .staff import Staff

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

MOST, LONGEST = 30, 300  # lines a person may keep, characters of one
READ = 700  # characters: a longer message is a task or a document, not a wish
AFTER = 2  # remarks that point the same way before something is proposed
RECENT_DAYS, RECENT = 60, 12  # which remarks are read together

# words by which a message may hold a standing wish: only such a message costs a call to the model
CUE = re.compile(
    r"\b(?:always|never|from now on|in (?:the )?future|every time|by default|going forward|i(?:'d| would)? (?:prefer|like|"
    r"rather)|i (?:do not|don't) (?:like|want|need)|(?:answer|reply|respond|write|talk|speak|explain)(?: to)? me|"
    r"(?:keep|make) (?:your|the) (?:answers|replies)|(?:your|the) (?:answers|replies)|give me|call me|address me|"
    r"stop (?:using|adding|writing)|remember that i)\b"
    r"|\b(?:всегда|никогда|впредь|отныне|каждый раз|по умолчанию|с этого (?:момента|дня)|в дальнейшем|предпочита\w+|"
    r"мне (?:нравится|удобнее|удобно|не нравится|привычнее)|я (?:люблю|не люблю|хочу|не хочу)|отвечай\w*|пиши(?:те)?|"
    r"говори(?:те)?|объясняй\w*|обращайся|обращайтесь|присылай\w*|давай(?:те)? мне|называй\w*|твои ответы|ваши ответы|"
    r"не пиши\w*|не используй\w*|запомни\w*)\b", re.I)
# the rules used without a model, on one sentence. They are narrow: a task taken for a wish would not be done.
# LASTING: an order how to answer that lasts ("never use emoji", "give me prices with VAT from now on");
# MANNER: a short one that lasts by itself when it is about the form of answers ("answer me shorter")
_ALWAYS = r"(?:always|never|from now on|in (?:the )?future|going forward)"
_ALWAYS_RU = r"(?:всегда|никогда|впредь|отныне|в дальнейшем|с этого (?:момента|дня))"
_VERB_RU = (r"(?:отвечай|пиши|говори|объясняй|давай|показывай|указывай|используй|добавляй|называй|обращайся|присылай|"
            r"начинай|заканчивай|округляй|ставь|приводи|делай|обращайтесь|упоминай|предлагай)(?:те)?\b")
LASTING = re.compile(
    rf"(?:please,? )?{_ALWAYS},? (?:please,? )?(?:(?:always|never|do not|don't) )?(?:answer|reply|respond|write|talk|speak|"
    r"explain|give|show|tell|call|address|use|include|add|put|mention|suggest|cite|quote|round|start|begin|end|keep|avoid|"
    r"skip|be)\b"
    r"|(?:please,? )?(?:do not |don't )?(?:answer|reply|respond|talk|speak|write|explain|give|show|tell|call|address)(?: to)?"
    rf" me\b.*\b{_ALWAYS}\b"
    rf"|(?:пожалуйста,? )?{_ALWAYS_RU},? (?:пожалуйста,? )?(?:всегда |никогда )?(?:не )?{_VERB_RU}"
    rf"|(?:пожалуйста,? )?(?:не )?{_VERB_RU}.*\b{_ALWAYS_RU}\b", re.I)
MANNER = re.compile(
    r"(?:please,? )?(?:answer|reply(?: to)?|respond to|talk to|speak to|write to|explain (?:it |things )?to) me"
    r"(?: (?:in|as|with) an?)?(?: (?!(?:what|who|whom|why|how|when|where|which|whether|if|that|the|an?|about)\b)[\w'-]+){1,4}"
    r"|i(?:'d| would)? prefer(?: (?!(?:the|this|that|these|those)\b)[\w'-]+){1,8}"
    r"|(?:пожалуйста,? )?(?:отвечай|пиши|говори|объясняй|обращайся|обращайтесь)(?:те)?(?: мне| ко мне| со мной)?"
    r"(?: (?!(?:что|кто|кому|почему|зачем|как|когда|где|куда|сколько|какой|какая|какие|письм\w*|отч[её]т\w*|текст\w*|"
    r"стать\w*|сообщени\w*|пост\w*|план\w*)\b)[\w-]+){1,4}"
    r"|(?:я )?предпочитаю(?: (?!(?:эт\w+|тот|та|те)\b)[\w-]+){1,8}", re.I)
FORM = ("language", "length", "units", "format", "tone")  # kinds that are about how an answer looks and sounds
SHORT = 12  # words: a longer line that holds a wish is done as a task too
# what is about one answer, and what kind a wish is
ONCE = re.compile(
    r"\b(?:this time|this once|just (?:now|once|this)|this (?:one|answer|table|letter|text|report|time)|here)\b"
    r"|\b(?:в этот раз|на этот раз|сейчас|только (?:здесь|тут|сейчас)|эт(?:от|у|о|и)(?: раз)? (?:ответ|таблиц\w*|письмо|"
    r"текст|отч[её]т)|здесь|тут)\b", re.I)
KIND_WORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("language", re.compile(r"\bin (?:english|russian|german|french|spanish)\b|по-(?:русски|английски|немецки)|"
                            r"на (?:русском|английском|немецком|французском)", re.I)),
    ("length", re.compile(r"\b(?:short\w*|brief\w*|concise\w*|long\w*|detail\w*)\b|корот\w+|короч\w+|кратк\w+|"
                          r"кратко|подробн\w+|длинн\w+", re.I)),
    ("units", re.compile(r"\b(?:vat|euros?|dollars?|metric|miles|km|celsius|units?)\b|\bндс\b|рубл\w+|евро|"
                         r"доллар\w+|градус\w+|единиц\w+", re.I)),
    ("format", re.compile(r"\b(?:tables?|lists?|bullets?|emoji\w*|headings?)\b|таблиц\w+|списк\w+|эмодзи|"
                          r"заголов\w+", re.I)),
    ("tone", re.compile(r"\b(?:formal\w*|informal\w*|friendly|polite\w*)\b|официальн\w+|на (?:ты|вы)\b|вежлив\w+|"
                        r"дружелюбн\w+", re.I)),
    ("never", re.compile(r"\b(?:never|don't|do not|stop|avoid)\b|\b(?:никогда|не (?:пиши\w*|используй\w*|"
                         r"предлагай\w*|упоминай\w*|добавляй\w*|показывай\w*|надо|нужно))\b", re.I)),
    ("always", re.compile(r"\balways\b|\bвсегда\b", re.I)),
)
# what remarks on answers say most often, and the wish each points to: found without a model
REMARKS: tuple[tuple[str, re.Pattern[str], str, str, str], ...] = (
    ("shorter", re.compile(r"\btoo long|\bshort(?:er|en)\b|\bwordy|\bverbose|\bbrief|слишком длинн|длинно\b|короче|"
                           r"многословн|много (?:воды|слов|текста)|покороче|кратко", re.I),
     "length", "Answer shorter: the main point first, then only what is needed",
     "Отвечать короче: сначала главное, дальше только нужное"),
    ("longer", re.compile(r"\btoo short|\bmore detail|\bin more depth|слишком коротк|подробнее|мало подробностей|"
                          r"не хватает деталей", re.I),
     "length", "Answer in more detail: reasons, numbers and examples",
     "Отвечать подробнее: с причинами, цифрами и примерами"),
    ("sources", re.compile(r"\b(?:sources?|links?|where (?:is|does) (?:this|it) (?:from|come))\b|источник|ссылк|"
                           r"откуда (?:это|данные|цифр)", re.I),
     "always", "Always say where the facts are from, with links", "Всегда указывать, откуда факты, со ссылками"),
    ("table", re.compile(r"\b(?:as|in|make|need|want) (?:a )?tables?\b|(?:в виде|нужн\w+|сделай\w*|лучше) таблиц", re.I),
     "format", "Show figures and comparisons as a table", "Показывать цифры и сравнения таблицей"),
    ("no table", re.compile(r"\bno tables?\b|without (?:a )?tables?|без таблиц|не (?:надо|нужн\w+) таблиц", re.I),
     "format", "No tables: plain text and lists", "Без таблиц: обычный текст и списки"),
    ("simpler", re.compile(r"\b(?:simpl(?:er|y)|plain (?:words|language)|jargon)\b|проще|простыми словами|"
                           r"непонятн|сложно написано", re.I),
     "tone", "Use plain words, no jargon", "Писать простыми словами, без терминов"),
    ("russian", re.compile(r"\bin russian\b|по-русски|на русском", re.I),
     "language", "Answer in Russian", "Отвечать по-русски"),
    ("english", re.compile(r"\bin english\b|по-английски|на английском", re.I),
     "language", "Answer in English", "Отвечать по-английски"),
)


@dataclass
class Wish:
    """What a message says about answers. ``only``: it asks for nothing else, so there is no task to do."""

    wishes: list[dict[str, str]]
    only: bool = False
    drop: list[str] = field(default_factory=list)  # ids of the lines it takes back or replaces


class Preferences(Staff):
    # -- the lines ----------------------------------------------------------------------------------------------------
    def preferences(self, who: Person) -> list[dict[str, Any]]:
        """The person's own lines, oldest first: {id, kind, text, origin, said, surface, created}. ``origin``:
        ``said`` (in chat), ``written`` (by the command line or the API) or ``proposed`` (from their corrections, and
        accepted)."""
        return self.db.query("SELECT id, kind, text, origin, said, surface, created FROM preferences WHERE person=? AND "
                             "ended IS NULL ORDER BY created, rowid", [who.id])

    def wishes(self, who: Person) -> list[str]:
        """The lines as a prompt has them."""
        return [p["text"] for p in self.preferences(who)]

    def keep_preference(self, who: Person, text: str, *, kind: str = "other", origin: str = "written", said: str = "",
                        surface: str = "", drop: Iterable[str] = ()) -> dict[str, Any]:
        """Keeps a line, in place of those in ``drop``. The same line again is the line there is."""
        text = " ".join(str(text or "").split())
        if not text:
            raise ValueError("say in a few words how you like answers")
        if len(text) > LONGEST:
            raise ValueError(f"a wish is one short line: {len(text)} characters, {LONGEST} at most")
        kind = kind if kind in WISH_KINDS else "other"
        dropped = [str(d) for d in drop]
        have = self.preferences(who)
        same = next((p for p in have if p["text"].casefold() == text.casefold()), None)
        if same is not None:
            return {**same, "replaced": []}
        if len([p for p in have if p["id"] not in dropped]) >= MOST:
            raise ValueError(f"{MOST} wishes are kept at most: take one back first")
        row = {"id": new_id("pref"), "person": who.id, "kind": kind, "text": text, "origin": origin,
               "said": clip(said, LONGEST), "surface": surface, "created": now(), "ended": None}
        with self.db.transaction():
            for pid in dropped:  # which line it stands in for: an undo brings those back
                self.db.execute("UPDATE preferences SET ended=? WHERE id=? AND person=? AND ended IS NULL",
                                [f"by {row['id']}", pid, who.id])
            self.db.insert("preferences", row)
        self.record(who, "preference.kept", row["id"], surface=surface, data={"kind": kind, "origin": origin})
        return {k: v for k, v in row.items() if k not in ("person", "ended")} | {
            "replaced": [p["id"] for p in have if p["id"] in dropped]}

    def change_preference(self, who: Person, pref_id: str, text: str, *, surface: str = "") -> dict[str, Any]:
        """Puts other words in place of a line."""
        old = self._own(who, pref_id)
        return self.keep_preference(who, text, kind=old["kind"], origin="written", surface=surface, drop=[pref_id])

    def undo_preference(self, who: Person, pref_id: str, *, surface: str = "") -> dict[str, Any]:
        """Takes back a line, and brings back those it had replaced."""
        old = self._own(who, pref_id)
        with self.db.transaction():
            self.db.execute("UPDATE preferences SET ended=? WHERE id=? AND person=?", [now(), pref_id, who.id])
            self.db.execute("UPDATE preferences SET ended=NULL WHERE ended=? AND person=?", [f"by {pref_id}", who.id])
        self.record(who, "preference.undone", pref_id, surface=surface)
        return old

    def drop_preference(self, who: Person, pref_id: str, *, surface: str = "") -> dict[str, Any]:
        """Deletes a line, with every earlier one it stood in for."""
        old = self._own(who, pref_id)
        todo = [pref_id]
        while todo:
            pid = todo.pop()
            todo += [r["id"] for r in self.db.query("SELECT id FROM preferences WHERE ended=? AND person=?",
                                                    [f"by {pid}", who.id])]
            self.db.execute("DELETE FROM preferences WHERE id=? AND person=?", [pid, who.id])
        self.record(who, "preference.deleted", pref_id, surface=surface)
        return old

    def forget_preferences(self, who: Person, *, surface: str = "") -> int:
        """Deletes everything kept here about how a person likes answers: the lines (those taken back too), the remarks
        they came from and what was proposed."""
        n = len(self.preferences(who))
        with self.db.transaction():
            for table in ("preferences", "corrections", "proposals"):
                self.db.execute(f"DELETE FROM {table} WHERE person=?", [who.id])
        self.record(who, "preference.forgotten", surface=surface, data={"lines": n})
        return n

    def _own(self, who: Person, pref_id: str) -> dict[str, Any]:
        found = next((p for p in self.preferences(who) if p["id"] == str(pref_id)), None)
        if found is None:  # somebody else's is not told apart from none
            raise KeyError(f"no wish {pref_id!r} of yours")
        return found

    # -- said in chat ---------------------------------------------------------------------------------------------------
    def wish_in(self, engine: "Engine", who: Person, message: str) -> Wish | None:
        """The standing wish a message holds, or None. A message with no word of one costs nothing; else a model reads
        it (one short call), and without a model, or when it does not answer in JSON, plain rules do."""
        text = " ".join(str(message or "").split())
        if not a_wish(text):
            return None
        have = self.preferences(who)
        answer = self.small_ask(engine, who, "preference", *prompts.wish(text, [p["text"] for p in have]))
        if answer is None:
            return by_rules(text)
        if answer.get("lasting") is not True:
            return None
        found = []
        for w in answer.get("wishes") if isinstance(answer.get("wishes"), list) else []:
            line = " ".join(str((w or {}).get("text") or "").split()) if isinstance(w, dict) else ""
            if line:
                kind = str(w.get("kind") or "other")
                found.append({"kind": kind if kind in WISH_KINDS else "other", "text": clip(line, LONGEST)})
        drop = [have[n - 1]["id"] for n in answer.get("drop") or [] if isinstance(n, int) and 0 < n <= len(have)] \
            if isinstance(answer.get("drop"), list) else []
        return Wish(found[:3], bool(answer.get("only")), drop) if found or drop else None

    def small_ask(self, engine: "Engine", who: Person, purpose: str, system: str, user: str) -> dict[str, Any] | None:
        """One small question to a model for a person, counted as theirs; None when there is no model or no JSON."""
        ctx = engine.open_run(purpose, kind="learn", record=False)
        try:
            answer = None if ctx.offline(purpose) else ctx.ask_json(purpose, system, user)
        except Exception as exc:  # noqa: BLE001 - a wish that was not understood never stops the answer itself
            ctx.emit("preference.failed", error=clip(f"{type(exc).__name__}: {exc}", 200))
            answer = None
        finally:
            engine.close_run(ctx, "ok", output=purpose)
        self.count_tokens(who, ctx.run_id, ctx.budget.tokens)  # (0 too: its trace holds their words, NG-1345)
        return answer if isinstance(answer, dict) else None

    def count_tokens(self, who: Person, run_id: str, tokens: int) -> None:
        """What a small question cost, in the person's day (``Company`` keeps the days)."""

    # -- proposed from corrections ------------------------------------------------------------------------------------
    def corrected(self, engine: "Engine", who: Person, text: str, *, employee: str = "", run_id: str = "",
                  language: str = "en") -> dict[str, Any] | None:
        """A remark a person made on an answer (why 👎, or how they changed it). What their remarks point to together
        comes back as a proposal, for the person to accept or decline; nothing is kept by itself."""
        text = " ".join(str(text or "").split())
        if not text:
            return None
        self.db.insert("corrections", {"id": new_id("cor"), "person": who.id, "employee": employee, "run_id": run_id,
                                       "text": clip(text, 600), "created": now(), "used": None})
        since = (datetime.now(timezone.utc) - timedelta(days=RECENT_DAYS)).replace(microsecond=0).isoformat()
        recent = self.db.query("SELECT id, text FROM corrections WHERE person=? AND used IS NULL AND created >= ? "
                               "ORDER BY created DESC, rowid DESC LIMIT ?", [who.id, since, RECENT])[::-1]
        if len(recent) < AFTER or self.proposals(who):  # one proposal at a time
            return None
        found = remark_rule(recent, language)
        if found is None and len(recent) > AFTER:
            answer = self.small_ask(engine, who, "preference.propose", *prompts.wish_from_corrections(
                [c["text"] for c in recent], self.wishes(who))) or {}
            nums = [n for n in answer.get("from") or [] if isinstance(n, int) and 0 < n <= len(recent)] \
                if isinstance(answer.get("from"), list) else []
            line = " ".join(str(answer.get("text") or "").split())
            if line and len(set(nums)) >= AFTER:
                found = (str(answer.get("kind") or "other"), clip(line, LONGEST),
                         [recent[n - 1] for n in dict.fromkeys(nums)])
        if found is None:
            return None
        kind, line, evidence = found
        before = [p["text"] for p in self.preferences(who)] + [r["text"] for r in self.db.query(
            "SELECT text FROM proposals WHERE person=? AND status='declined'", [who.id])]
        if any(similarity(line, b) >= 0.6 for b in before):  # kept already, or they said no to it
            self._used(evidence)
            return None
        row = {"id": new_id("prop"), "person": who.id, "kind": kind if kind in WISH_KINDS else "other", "text": line,
               "evidence": [{"id": c["id"], "text": c["text"]} for c in evidence], "status": "waiting",
               "created": now(), "decided": None}
        self.db.insert("proposals", row)
        return {k: v for k, v in row.items() if k != "person"}

    def _used(self, corrections: Iterable[dict[str, Any]]) -> None:
        for c in corrections:
            self.db.execute("UPDATE corrections SET used=? WHERE id=?", [now(), c["id"]])

    def proposals(self, who: Person) -> list[dict[str, Any]]:
        """What waits for the person's word."""
        rows = self.db.query("SELECT id, kind, text, evidence, status, created FROM proposals WHERE person=? AND "
                             "status='waiting' ORDER BY created", [who.id])
        return [{**r, "evidence": loads(r["evidence"], []) or []} for r in rows]

    def answer_proposal(self, who: Person, proposal_id: str, yes: bool, *, surface: str = "") -> dict[str, Any] | None:
        """The person's word on a proposal: the line that is kept now, or None when they declined."""
        row = next((p for p in self.proposals(who) if p["id"] == proposal_id), None)
        if row is None or self.db.execute(
                "UPDATE proposals SET status=?, decided=? WHERE id=? AND person=? AND status='waiting'",
                ["accepted" if yes else "declined", now(), proposal_id, who.id]).rowcount != 1:
            raise KeyError(f"no proposal {proposal_id!r} waits for you")
        self._used(row["evidence"])
        self.record(who, "preference.accepted" if yes else "preference.declined", proposal_id, surface=surface,
                    data={"kind": row["kind"]})
        return self.keep_preference(who, row["text"], kind=row["kind"], origin="proposed", surface=surface,
                                    said="; ".join(e["text"] for e in row["evidence"])) if yes else None


def a_wish(message: str) -> bool:
    """Whether a message may hold a standing wish at all, by its words. Free: it only says what is worth reading for one."""
    text = " ".join(str(message or "").split())
    return bool(text) and len(text) <= READ and bool(CUE.search(text))


def by_rules(text: str) -> Wish | None:
    """A standing wish found by rules alone: said of all answers, and not of this one."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    said = [s for s in sentences if _stands(s.strip().rstrip(".!"))] if not ONCE.search(text) else []
    if not said:
        return None
    line = " ".join(said).rstrip(".")
    return Wish([{"kind": _kind(line), "text": clip(line, LONGEST)}],
                len(said) == len(sentences) and len(line.split()) <= SHORT)


def _kind(text: str) -> str:
    return next((k for k, rx in KIND_WORDS if rx.search(text)), "other")


def _stands(sentence: str) -> bool:
    return bool(LASTING.match(sentence) or (MANNER.fullmatch(sentence) and _kind(sentence) in FORM)) \
        and not sentence.endswith("?")


def remark_rule(recent: list[dict[str, Any]], language: str) -> tuple[str, str, list[dict[str, Any]]] | None:
    """The wish at least ``AFTER`` remarks point to, by ``REMARKS``: (kind, line, those remarks)."""
    for _, rx, kind, english, russian in REMARKS:
        same = [c for c in recent if rx.search(c["text"])]
        if len(same) >= AFTER:
            return kind, russian if language == "ru" else english, same
    return None
