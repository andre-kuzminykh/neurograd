"""The persona-time prompt: a persona as of one moment, assembled from its core, Human, Self and Social.

    PTP(t) = core(t) + Human(t) + Self(t) + Social(t) + how to use it

* **core** — who, how old, the epoch of life (Ryzhov) and the motivation that leads in it, the crisis that closes
  it, the traits text, the Big Five as of the date (for an assistant: since when it works, and its own stage);
* **Human** — the layers of appearance, voice and style that hold at the date (their files are counted, never
  inlined);
* **Self** — the facts in force (how things stand: where the person lives, their work) and the stated preferences;
  the defining moments of the life (its most salient records); the life so far as a pyramid of summaries, from the
  whole life down to yesterday, and today's records as they are (``periods``, ``summaries``) — or, with
  ``history="epochs"``, the life epoch by epoch (``Selfhood.by_epoch``); given a question, the memories that bear
  on it (``Selfhood.search``);
* **Social** — the people around the persona at the date, closest first, with the role and closeness as of the
  date and the last time they were together.

**The pyramid.** Each closed period shows the summary in force as of the moment: the latest one written by then
(a consolidation, or a later reflection), from ``summaries`` when given; a period with records and nothing
written gets the reference summary, made on the spot. A prompt never asks a model for anything. The records that
matter most (``summaries.HIGHLIGHT``) are shown as they are: the ``k_defining`` most salient of the life before
today as its defining moments, above the pyramid, and the others under their period's summary. A summary keeps the
shape of a period; a fact, a preference or a defining moment is kept whole, however long ago it was.

**Scope.** ``scope`` narrows the persona to what may be shown (``Persona.view``): an assistant speaking with one
user is shown with ``self``, and nothing it shared with another user is in its prompt.

It is assembled anew for every moment and never stored: the persona as of another date is another prompt, which
is the point. Nothing that begins at or after the moment is in it. The same persona, date and options give the
same text and the same SHA-256, and the result lists every record that went in, so a prompt can be traced and
journaled.

**Third person.** The prompt is written about the persona, like its records; quoted words are the persona's own.
Its last section says how to use it: ``observe`` (reason about the person) or ``embody`` (speak as the person, in
the first person, as of the date). One prompt serves both: only that section changes.

**Budget.** ``max_chars`` bounds the text. Lines are dropped from the least needed up (further memories of an
epoch, facts beyond the first eight and preferences beyond the first five, years of the current epoch; then defining
moments beyond the fifth, further people and memories, months and weeks, the oldest first; then the first five
defining moments, the days, the Big Five and traits); the core and the use section are never dropped, and if they
alone exceed the budget the result says ``over_budget``. A prompt is a summary as of a date, not the person,
and it says so.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from typing import Any

from ._text import clip
from ._time import When, stamp
from .human import HUMAN_KINDS
from .periods import Period, pyramid
from .persona import Persona
from .selfhood import Selfhood, _brief
from .stages import RYZHOV_EPOCHS
from .summaries import HIGHLIGHT, Summaries, Summary, Timeline, in_force

PTP_FORMAT = "pygmalion.ptp/0"
MODES = ("observe", "embody")
LANGS = ("en", "ru")
HISTORIES = ("pyramid", "epochs")
_RU_EPOCH = {e.number: e.name_ru for e in RYZHOV_EPOCHS}

_T: dict[str, dict[str, Any]] = {
    "en": {
        "title": "# Persona-time prompt: {who}, as of {as_of}",
        "synthetic": "A synthetic persona: made up, not a real person. A summary as of the date, not the person.",
        "assistant": "An AI assistant, not a person. A summary as of the date, not the assistant itself.",
        "started": "Started {born}; {age} years in service as of {as_of}.",
        "own_stage": "Stage: {stage}.",
        "real": "Built from records about a real person, with their consent of {at} for: {scope}. A summary as of "
                "the date, not the person.",
        "core": "## Core",
        "born": "Born {born}; aged {age} as of {as_of}.",
        "epoch": "Epoch {number}, {name} (from {a}{to}), in the era of {era} ({phase}); leading motivation: "
                 "{motivation} — {sense}. Ryzhov's systemic periodization, 2012.",
        "to": " to {b}",
        "crisis": "The epoch closes with {crisis}, in {left}.",
        "stage": "Stage in the persona's own periodization: {stage}.",
        "traits": "Traits: {traits}",
        "big5": "Big Five (0–1; a mean age drift and the shifts of events): {values}.",
        "big5_assistant": "Big Five (0–1; as set, with the shifts of events): {values}.",
        "human": "## Human", "kinds": {"appearance": "appearance", "voice": "voice", "style": "style"},
        "files": " ({n} file(s))", "no_human": "- Nothing recorded about how the persona looks, sounds or behaves.",
        "facts": "## Current facts", "fact": "- {topic}: {value} (since {since})",
        "prefs": "## Stated preferences", "pref": "- {topic}: {value} (since {since})",
        "defining": "## Defining moments",
        "life": "## Life by epochs (Ryzhov, 2012)",
        "block": "{number}. {name}, from {a}{to}{now} ({count})", "now": " — now",
        "count": "{n} remembered", "none": "nothing remembered",
        "pyramid": "## Life so far, from the whole down to yesterday",
        "life_line": "Life", "era": "Epoch {key}, {name} ({a}{to})", "era_to": "–{b}", "stage_era": "Stage {name}",
        "week": "Week {label} ({first}–{last})", "nothing": "nothing recorded",
        "reflected": " [looking back from {written}]",
        "today": "## Today so far ({day})",
        "question": "## Bearing on: {query}", "no_question": "- Nothing remembered bears on it.",
        "circle": "## People around",
        "person": "- {id} — {role}, since {since}, closeness {closeness}",
        "last": "; last together {when}: {text}", "no_circle": "- Nobody recorded.",
        "use": "## How to use",
        "observe": "Reason about this person in the third person. Everything above holds as of {as_of}; the person "
                   "knows nothing later. Records are in the third person; quoted words are the person's own.",
        "embody": "Speak as this person, in the first person, as of {as_of}. You know nothing that happened later. "
                  "The records above are in the third person: they are your memories. Quoted words are your own "
                  "words from that time.",
        "observe_assistant": "Reason about this assistant in the third person. Everything above holds as of {as_of}; "
                             "it knows nothing later. Records are in the third person; quoted words are its own.",
        "embody_assistant": "Speak as this assistant, in the first person, as of {as_of}. You know nothing that "
                            "happened later. The records above are in the third person: they are your memories. "
                            "Quoted words are your own words from that time. You are an AI assistant, not a person, "
                            "and you say so when it matters.",
        "until": " to {until}", "ongoing": ", ongoing", "quote": " — “{quote}”", "source": " [source: {source}]",
        "with": " (with {people})",
    },
    "ru": {
        "title": "# Persona-time prompt: {who}, на {as_of}",
        "synthetic": "Синтетическая персона: придумана, это не реальный человек. Сводка на дату, а не сам человек.",
        "assistant": "ИИ-ассистент, не человек. Сводка на дату, а не сам ассистент.",
        "started": "Работает с {born}; на {as_of} — {age} г.",
        "own_stage": "Этап: {stage}.",
        "real": "Собрано из записей о реальном человеке, с его согласия от {at} на: {scope}. Сводка на дату, а не "
                "сам человек.",
        "core": "## Ядро",
        "born": "Дата рождения: {born}; возраст на {as_of}: {age}.",
        "epoch": "Эпоха {number}, {name} (с {a}{to} лет), {era} ({phase}); ведущая мотивация — {motivation}: "
                 "{sense}. Системная периодизация Рыжова, 2012.",
        "to": " до {b}",
        "crisis": "Эпоху завершает {crisis}; до него {left}",  # {left} ends with its abbreviation's dot
        "stage": "Стадия в собственной периодизации персоны: {stage}.",
        "traits": "Черты: {traits}",
        "big5": "Большая пятёрка (0–1; средний возрастной дрейф и сдвиги событий): {values}.",
        "big5_assistant": "Большая пятёрка (0–1; как задана, со сдвигами событий): {values}.",
        "human": "## Облик", "kinds": {"appearance": "внешность", "voice": "голос", "style": "стиль"},
        "files": " (файлов: {n})", "no_human": "- О внешности, голосе и манере ничего не записано.",
        "facts": "## Как обстоят дела", "fact": "- {topic}: {value} (с {since})",
        "prefs": "## Высказанные предпочтения", "pref": "- {topic}: {value} (с {since})",
        "defining": "## Главные события жизни",
        "life": "## Жизнь по эпохам (Рыжов, 2012)",
        "block": "{number}. {name}, с {a}{to} лет{now} ({count})", "now": " — сейчас",
        "count": "запомнено: {n}", "none": "ничего не запомнено",
        "pyramid": "## Жизнь до сегодняшнего дня: от целого к вчерашнему",
        "life_line": "Вся жизнь", "era": "Эпоха {key}, {name} ({a}{to} лет)", "era_to": "–{b}", "stage_era": "Этап {name}",
        "week": "Неделя {label} ({first}–{last})", "nothing": "ничего не записано",
        "reflected": " [взгляд из {written}]",
        "today": "## Сегодня ({day})",
        "question": "## К вопросу: {query}", "no_question": "- Ничего из запомненного к этому не относится.",
        "circle": "## Круг общения",
        "person": "- {id} — {role}, с {since}, близость {closeness}",
        "last": "; последний раз вместе {when}: {text}", "no_circle": "- Никто не записан.",
        "use": "## Как использовать",
        "observe": "Рассуждайте об этом человеке в третьем лице. Всё выше верно на {as_of}; ничего позже человек не "
                   "знает. Записи — в третьем лице; в кавычках — собственные слова человека.",
        "embody": "Говорите от лица этого человека, в первом лице, как на {as_of}. Ничего, что случилось позже, вы "
                  "не знаете. Записи выше — в третьем лице: это ваши воспоминания. В кавычках — ваши собственные "
                  "слова того времени.",
        "observe_assistant": "Рассуждайте об этом ассистенте в третьем лице. Всё выше верно на {as_of}; ничего позже "
                             "он не знает. Записи — в третьем лице; в кавычках — его собственные слова.",
        "embody_assistant": "Говорите от лица этого ассистента, в первом лице, как на {as_of}. Ничего, что случилось "
                            "позже, вы не знаете. Записи выше — в третьем лице: это ваши воспоминания. В кавычках — "
                            "ваши собственные слова того времени. Вы ИИ-ассистент, а не человек, и говорите об этом, "
                            "когда это важно.",
        "until": " — {until}", "ongoing": ", продолжается", "quote": " — «{quote}»", "source": " [источник: {source}]",
        "with": " (с: {people})",
    },
}
_SECTIONS = ("title", "core", "human", "facts", "prefs", "defining", "life", "pyramid", "today", "question", "circle",
             "use")
_FACTS_FIRST = 8  # facts kept before the pyramid's details; the rest go with the further preferences


def persona_time_prompt(persona: Persona, as_of: When, *, query: str = "", mode: str = "observe", lang: str = "en",
                        selfhood: Selfhood | None = None, k_epoch: int = 2, k_query: int = 5, k_circle: int = 8,
                        k_today: int = 12, k_defining: int = 10, motivation_boost: float = 0.0, max_chars: int = 6000,
                        history: str = "pyramid", summaries: Summaries | None = None,
                        scope: str = "all", retriever: Any = None) -> dict[str, Any]:
    """The persona as of ``as_of``, as a prompt: ``{"format", "persona", "as_of", "mode", "lang", "query", "scope",
    "history", "text", "sha256", "chars", "epoch", "used": {"events", "layers", "relations", "summaries"},
    "assets", "dropped", "over_budget"}``.

    ``history`` is ``pyramid`` (the ``k_defining`` defining moments, the life from the whole down to yesterday,
    and today's records; at most ``k_today`` of them) or ``epochs`` (``k_epoch`` memories per epoch of life). ``summaries`` holds the summaries written so
    far. ``query`` adds the memories that bear on it (at most ``k_query``); ``k_circle`` people are shown at most.
    ``selfhood`` brings an embedder for the search (lexical without one); ``retriever`` (a ``retrieval.Index``) has
    the host search too, within the scope; ``motivation_boost`` is passed to the search (see ``Persona.recall``).
    ``scope`` narrows the persona (``Persona.view``)."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    if lang not in LANGS:
        raise ValueError(f"lang is one of {', '.join(LANGS)}, not {lang!r}")
    if history not in HISTORIES:
        raise ValueError(f"history is one of {', '.join(HISTORIES)}, not {history!r}")
    if min(k_epoch, k_query, k_circle, k_today, k_defining) < 0 or max_chars < 1:
        raise ValueError("the k's must not be negative and max_chars must be positive")
    t = _T[lang]
    full = persona
    p = persona.view(scope)
    if selfhood is not None and retriever is not None:
        raise ValueError("give the retriever to the Self or to the prompt, not to both")
    me = selfhood if selfhood is not None else Selfhood(p, retriever=retriever, groups=Persona.groups(scope))
    if me.persona is full and p is not full:
        me = Selfhood(p, me.embedder, min_similarity=me.min_similarity, retriever=me.retriever,
                      groups=Persona.groups(scope))
    elif me.persona is not p:
        raise ValueError("the Self given belongs to another persona")
    moment = p.moment(as_of)
    day = str(as_of)
    ep = p.epoch(moment)
    assistant = p.kind == "assistant"
    lines: list[dict[str, Any]] = []
    shown: list[dict[str, Any]] = []

    def add(priority: int, section: str, text: str, *refs: tuple[str, str], drop: float | None = None) -> None:
        lines.append({"p": priority, "s": section, "t": text, "refs": list(refs), "k": drop})

    # -- core
    add(0, "title", t["title"].format(who=p.name or p.id, as_of=day))
    consent = p.consent or {}
    if assistant:
        add(0, "title", t["assistant"])
        add(0, "core", t["started"].format(born=p.born, age=f"{p.age(moment):.1f}", as_of=day))
        if p.periodization is not None:
            add(0, "core", t["own_stage"].format(stage=p.stage(moment)))
    else:
        add(0, "title", t["synthetic"] if p.synthetic else t["real"].format(at=consent.get("at"),
                                                                           scope=consent.get("scope")))
        add(0, "core", t["born"].format(born=p.born, age=f"{p.age(moment):.1f}", as_of=day))
    if ep is not None:
        _core_epoch(add, t, ep, lang, p.age(moment))
    if p.periodization is not None and not assistant:
        add(1, "core", t["stage"].format(stage=p.stage(moment)))
    if p.traits.strip():
        add(1, "core", t["traits"].format(traits=" ".join(p.traits.split())))
    big5 = " · ".join(f"{k} {v:.2f}" for k, v in p.big5(moment).items())
    add(1, "core", t["big5_assistant" if assistant else "big5"].format(values=big5))

    # -- Human
    _human(add, t, p, moment)

    # -- Self: facts, preferences, the life so far, the question
    for i, fact in enumerate(p.facts(moment).values()):
        add(1 if i < _FACTS_FIRST else 3, "facts",
            t["fact"].format(topic=fact["topic"], value=fact["value"], since=fact["since"]), ("events", fact["event"]))
    for i, pref in enumerate(p.preferences(moment).values()):
        add(1 if i < 5 else 3, "prefs", t["pref"].format(topic=pref["topic"], value=pref["value"], since=pref["since"]),
            ("events", pref["event"]))
    if history == "epochs":
        _epochs(add, t, me, moment, k_epoch, lang)
    else:
        shown = _pyramid(add, t, full, p, scope, moment, summaries, k_today, k_defining, lang)
    if query.strip():
        found = me.search(moment, query, k_query, motivation_boost=motivation_boost)
        for j, m in enumerate(found):
            add(1 if j < 3 else 2, "question", _memory(m, t), ("events", m["event"]))
        if not found:
            add(1, "question", t["no_question"])

    # -- Social
    circle = p.circle(moment)[:k_circle]
    for j, c in enumerate(circle):
        line = t["person"].format(id=c["id"], role=c["role"], since=c["since"], closeness=f"{c['closeness']:.2f}")
        refs = [("relations", c["id"])]
        if c["last"]:
            line += t["last"].format(when=c["last"]["when"], text=clip(c["last"]["text"], 120))
            refs.append(("events", c["last"]["event"]))  # its text goes in, so it is used
        if c["text"]:
            line += f". {c['text']}"
        add(1 if j < 3 else 2, "circle", line, *refs)
    if not circle:
        add(2, "circle", t["no_circle"])

    add(0, "use", t[f"{mode}_assistant" if assistant else mode].format(as_of=day))
    return _finish(lines, t, p, query, mode, lang, scope, history, day, ep, shown, max_chars)


def _core_epoch(add: Any, t: dict[str, Any], ep: dict[str, Any], lang: str, age: float) -> None:
    name = ep["name"] if lang == "en" else ep["name_ru"]
    add(0, "core", t["epoch"].format(
        number=ep["number"], name=name, a=_n(ep["from_age"]),
        to=t["to"].format(b=_n(ep["until_age"])) if ep["until_age"] is not None else "",
        era=ep["era"] if lang == "en" else ep["era_ru"], phase=ep["phase"] if lang == "en" else ep["phase_ru"],
        motivation=ep["motivation_name"] if lang == "en" else ep["motivation_ru"],
        sense=ep["sense"] if lang == "en" else ep["sense_ru"]))
    if ep["crisis"]:
        add(0, "core", t["crisis"].format(crisis=ep["crisis"] if lang == "en" else ep["crisis_ru"],
                                          left=_left(ep["until_age"] - age, lang)))


def _left(years: float, lang: str) -> str:
    """The time left until an age: years from one up, then months, then days (never "0.0 years")."""
    if years >= 1:
        return f"{years:.1f} years" if lang == "en" else f"{years:.1f} г."
    months = int(years * 12)
    if months >= 1:
        return (f"{months} month{'s' if months > 1 else ''}" if lang == "en" else f"{months} мес.")
    days = max(1, math.ceil(years * 365.25))
    return f"{days} day{'s' if days > 1 else ''}" if lang == "en" else f"{days} дн."


def _human(add: Any, t: dict[str, Any], p: Persona, moment: datetime) -> None:
    look = p.look(moment)
    if any(look.values()):
        for kind in HUMAN_KINDS:
            if look[kind]:
                files = sum(len(x["assets"]) for x in look[kind])
                add(1, "human", f"- {t['kinds'][kind]}: " + "; ".join(x["text"] for x in look[kind])
                    + (t["files"].format(n=files) if files else ""), *[("layers", x["layer"]) for x in look[kind]])
    else:
        add(2, "human", t["no_human"])


def _epochs(add: Any, t: dict[str, Any], me: Selfhood, moment: datetime, k_epoch: int, lang: str) -> None:
    for block in me.by_epoch(moment, k=k_epoch):
        name = block["name"] if lang == "en" else block["name_ru"]
        count = t["count"].format(n=block["remembered"]) if block["remembered"] else t["none"]
        add(1 if block["current"] else 2, "life", t["block"].format(
            number=block["number"], name=name, a=_n(block["from_age"]),
            to=t["to"].format(b=_n(block["until_age"])) if block["until_age"] is not None else "",
            now=t["now"] if block["current"] else "", count=count))
        for j, m in enumerate(block["memories"]):
            add(2 if j == 0 else 3, "life", "  " + _memory(m, t), ("events", m["event"]))


_LEVEL_PRIORITY = {"day": 1, "week": 2, "month": 2, "era": 2, "year": 3}


def _pyramid(add: Any, t: dict[str, Any], full: Persona, p: Persona, scope: str, moment: datetime,
             summaries: Summaries | None, k_today: int, k_defining: int, lang: str) -> list[Summary]:
    """The defining moments, the life from the whole down to yesterday, and today's records. Returns the summaries
    shown."""
    pyr = pyramid(p, moment)
    events = {e.id: e for e in p.events}
    defining = defining_moments(p, moment, k_defining, before=pyr.today.start)
    for pos, e in enumerate(defining):
        # kept over the pyramid's weeks, months and years; under a tight budget they go before the question's
        # answers, today's records, the facts and the preferences (a drop key above any line's position)
        add(1 if pos < 5 else 2, "defining", _memory(_brief(e, moment), t), ("events", e.id), drop=1e6 - pos)
    told = {e.id for e in defining}
    shown: list[Summary] = []
    timeline = Timeline(full, full.scope_key(scope))  # the persona viewed and sorted once for every period
    life = (in_force(full, summaries, pyr.life, moment, scope=scope, lang=lang, timeline=timeline)
            if pyr.life.start < moment else None)
    if life is not None:
        add(1, "pyramid", f"- {t['life_line']}: {life.text}{_reflected(t, life)}", ("summaries", _ref(life)))
        shown.append(life)
    for pos, period in enumerate(pyr.parts):
        summary = in_force(full, summaries, period, moment, scope=scope, lang=lang, timeline=timeline)
        label = _period_label(t, period, p, lang)
        drop = -(pos + 1.0)  # within a priority, the oldest periods go first, after the other sections' lines
        if summary is None:
            if period.level == "era":
                add(3, "pyramid", f"- {label}: {t['nothing']}", drop=drop)
            continue
        add(_LEVEL_PRIORITY[period.level], "pyramid", f"- {label}: {summary.text}{_reflected(t, summary)}",
            ("summaries", _ref(summary)), drop=drop)
        shown.append(summary)
        for eid in summary.highlights:
            e = events.get(eid)
            if e is not None and eid not in told and clip(e.text, 90) not in summary.text:
                add(2, "pyramid", "  " + _memory(_brief(e, moment), t), ("events", eid), drop=drop + 0.5)
    today = [e for e in p.known(moment) if e.begins >= pyr.today.start][-k_today:] if k_today else []
    for j, e in enumerate(today):
        add(1 if len(today) - j <= 8 else 2, "today", _memory(_brief(e, moment), t), ("events", e.id))
    return shown


def defining_moments(p: Persona, moment: datetime, k: int = 10, *, before: datetime | None = None) -> list[Any]:
    """The ``k`` most salient records of a life before ``before`` (else ``moment``), each of salience
    ``HIGHLIGHT`` or more, oldest first: the few memories a life story is told by (self-defining memories, Singer
    et al., 2013). Ties go to the later record."""
    end = min(moment, before) if before is not None else moment
    salient = [e for e in p.known(end) if e.salience >= HIGHLIGHT]
    chosen = sorted(salient, key=lambda e: (-e.salience, -e.begins.timestamp(), e.id))[:k]
    return sorted(chosen, key=lambda e: (e.begins, e.id))


def _period_label(t: dict[str, Any], period: Period, p: Persona, lang: str) -> str:
    if period.level == "era":
        if p.kind != "human":
            return t["stage_era"].format(name=period.name)
        eras = p.eras()
        i = next(k for k, era in enumerate(eras) if era[0] == period.label)
        b = eras[i + 1][2] if i + 1 < len(eras) else None
        name = period.name if lang == "en" else _RU_EPOCH.get(period.label, period.name)
        return t["era"].format(key=period.label, name=name, a=_n(eras[i][2]),
                               to=t["era_to"].format(b=_n(b)) if b is not None else "")
    if period.level == "week":
        last = (period.end - timedelta(microseconds=1)).date().isoformat()
        return t["week"].format(label=period.label, first=period.start.date().isoformat(), last=last)
    return period.label


def _reflected(t: dict[str, Any], s: Summary) -> str:
    return t["reflected"].format(written=s.written) if s.reflection else ""


def _ref(s: Summary) -> str:
    return f"{s.key}@{s.written}"


def _finish(lines: list[dict[str, Any]], t: dict[str, Any], p: Persona, query: str, mode: str, lang: str, scope: str,
            history: str, day: str, ep: dict[str, Any] | None, shown: list[Summary], max_chars: int) -> dict[str, Any]:
    """The budget, then the result."""
    heads = {"question": t["question"].format(query=clip(query, 80)),
             "today": t["today"].format(day=p.moment(day).date().isoformat())}
    # Drop the least needed lines, the latest of them first (the oldest periods first in the pyramid), until the
    # text fits. Each drop only shortens the text, so the fewest drops that fit are found by bisection.
    order = sorted((i for i, line in enumerate(lines) if line["p"] > 0),
                   key=lambda i: (lines[i]["p"], lines[i]["k"] if lines[i]["k"] is not None else i), reverse=True)

    def without(n: int) -> list[dict[str, Any]]:
        gone = set(order[:n])
        return [line for i, line in enumerate(lines) if i not in gone]

    dropped = 0
    if len(_render(lines, t, heads)) > max_chars:
        low, high = 1, len(order)
        if len(_render(without(high), t, heads)) > max_chars:
            low = high
        while low < high:
            mid = (low + high) // 2
            if len(_render(without(mid), t, heads)) <= max_chars:
                high = mid
            else:
                low = mid + 1
        dropped = low
    kept = without(dropped)
    text = _render(kept, t, heads)

    used: dict[str, list[str]] = {"events": [], "layers": [], "relations": [], "summaries": []}
    for line in kept:
        for kind, rid in line["refs"]:
            if rid not in used[kind]:
                used[kind].append(rid)
    assets = [dict(a) for layer in p.human if layer.id in used["layers"] for a in layer.assets]
    summaries = [{"key": s.key, "written": s.written, "by": s.by, "reflection": s.reflection, "covers": list(s.covers)}
                 for s in shown if _ref(s) in used["summaries"]]
    return {"format": PTP_FORMAT, "persona": p.id, "as_of": day, "mode": mode, "lang": lang, "query": query,
            "scope": scope, "history": history, "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text), "epoch": ep,
            "used": used, "summaries": summaries, "assets": assets, "dropped": dropped,
            "over_budget": len(text) > max_chars}


def _render(lines: list[dict[str, Any]], t: dict[str, Any], heads: dict[str, str]) -> str:
    out: list[str] = []
    for section in _SECTIONS:
        body = [line["t"] for line in lines if line["s"] == section]
        if not body:
            continue
        if section != "title":
            out.append("")
            out.append(heads.get(section, t[section]))
        out.extend(body)
    return "\n".join(out)


def _memory(m: dict[str, Any], t: dict[str, Any]) -> str:
    span = t["until"].format(until=m["until"]) if m.get("until") else t["ongoing"] if m.get("ongoing") else ""
    line = f"- {m['when']}{span} · {m['kind']}: {m['text']}"
    if m.get("quote"):
        line += t["quote"].format(quote=m["quote"])
    if m.get("source"):
        line += t["source"].format(source=m["source"])
    if m.get("people"):
        line += t["with"].format(people=", ".join(m["people"]))
    return line


def _n(age: float | None) -> str:
    """An age as the source writes it: whole years without a decimal point."""
    if age is None:
        return ""
    return str(int(age)) if float(age).is_integer() else f"{age:.1f}"
