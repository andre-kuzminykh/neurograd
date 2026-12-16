"""The persona-time prompt: a persona as of one moment, assembled from its core, Human, Self and Social.

    PTP(t) = core(t) + Human(t) + Self(t) + Social(t) + how to use it

* **core** — who, how old, the epoch of life (Ryzhov) and the motivation that leads in it, the crisis that closes
  it, the traits text, the Big Five as of the date;
* **Human** — the layers of appearance, voice and style that hold at the date (their files are counted, never
  inlined);
* **Self** — the stated preferences in force, the life so far epoch by epoch (``Selfhood.by_epoch``) and, given a
  question, the memories that bear on it (``Selfhood.search``);
* **Social** — the people around the persona at the date, closest first, with the last time they were together.

It is assembled anew for every moment and never stored: the persona as of another date is another prompt, which
is the point. Nothing that begins at or after the moment is in it. The same persona, date and options give the
same text and the same SHA-256, and the result lists every record that went in, so a prompt can be traced and
journaled.

**Third person.** The prompt is written about the persona, like its records; quoted words are the persona's own.
Its last section says how to use it: ``observe`` (reason about the person) or ``embody`` (speak as the person, in
the first person, as of the date). One prompt serves both: only that section changes.

**Budget.** ``max_chars`` bounds the text. Lines are dropped from the least needed up (further memories of an
epoch and preferences beyond the first five, then further people and memories, then the Big Five and traits); the core and the use section are never
dropped, and if they alone exceed the budget the result says ``over_budget``. A prompt is a summary as of a date,
not the person, and it says so.
"""
from __future__ import annotations

import hashlib
from typing import Any

from ._text import clip
from ._time import When
from .human import HUMAN_KINDS
from .persona import Persona
from .selfhood import Selfhood

PTP_FORMAT = "pygmalion.ptp/0"
MODES = ("observe", "embody")
LANGS = ("en", "ru")

_T: dict[str, dict[str, Any]] = {
    "en": {
        "title": "# Persona-time prompt: {who}, as of {as_of}",
        "synthetic": "A synthetic persona: made up, not a real person. A summary as of the date, not the person.",
        "real": "Built from records about a real person, with their consent of {at} for: {scope}. A summary as of "
                "the date, not the person.",
        "core": "## Core",
        "born": "Born {born}; aged {age} as of {as_of}.",
        "epoch": "Epoch {number}, {name} (from {a}{to}), in the era of {era} ({phase}); leading motivation: "
                 "{motivation} — {sense}. Ryzhov's systemic periodization, 2012.",
        "to": " to {b}",
        "crisis": "The epoch closes with {crisis}, in {left} years.",
        "stage": "Stage in the persona's own periodization: {stage}.",
        "traits": "Traits: {traits}",
        "big5": "Big Five (0–1; a mean age drift and the shifts of events): {values}.",
        "human": "## Human", "kinds": {"appearance": "appearance", "voice": "voice", "style": "style"},
        "files": " ({n} file(s))", "no_human": "- Nothing recorded about how the persona looks, sounds or behaves.",
        "prefs": "## Stated preferences", "pref": "- {topic}: {value} (since {since})",
        "life": "## Life by epochs (Ryzhov, 2012)",
        "block": "{number}. {name}, from {a}{to}{now} ({count})", "now": " — now",
        "count": "{n} remembered", "none": "nothing remembered",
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
        "until": " to {until}", "ongoing": ", ongoing", "quote": " — “{quote}”", "source": " [source: {source}]",
        "with": " (with {people})",
    },
    "ru": {
        "title": "# Persona-time prompt: {who}, на {as_of}",
        "synthetic": "Синтетическая персона: придумана, это не реальный человек. Сводка на дату, а не сам человек.",
        "real": "Собрано из записей о реальном человеке, с его согласия от {at} на: {scope}. Сводка на дату, а не "
                "сам человек.",
        "core": "## Ядро",
        "born": "Дата рождения: {born}; возраст на {as_of}: {age}.",
        "epoch": "Эпоха {number}, {name} (с {a}{to} лет), {era} ({phase}); ведущая мотивация — {motivation}: "
                 "{sense}. Системная периодизация Рыжова, 2012.",
        "to": " до {b}",
        "crisis": "Эпоху завершает {crisis}; до него {left} г.",
        "stage": "Стадия в собственной периодизации персоны: {stage}.",
        "traits": "Черты: {traits}",
        "big5": "Большая пятёрка (0–1; средний возрастной дрейф и сдвиги событий): {values}.",
        "human": "## Облик", "kinds": {"appearance": "внешность", "voice": "голос", "style": "стиль"},
        "files": " (файлов: {n})", "no_human": "- О внешности, голосе и манере ничего не записано.",
        "prefs": "## Высказанные предпочтения", "pref": "- {topic}: {value} (с {since})",
        "life": "## Жизнь по эпохам (Рыжов, 2012)",
        "block": "{number}. {name}, с {a}{to} лет{now} ({count})", "now": " — сейчас",
        "count": "запомнено: {n}", "none": "ничего не запомнено",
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
        "until": " — {until}", "ongoing": ", продолжается", "quote": " — «{quote}»", "source": " [источник: {source}]",
        "with": " (с: {people})",
    },
}
_SECTIONS = ("title", "core", "human", "prefs", "life", "question", "circle", "use")


def persona_time_prompt(persona: Persona, as_of: When, *, query: str = "", mode: str = "observe", lang: str = "en",
                        selfhood: Selfhood | None = None, k_epoch: int = 2, k_query: int = 5, k_circle: int = 8,
                        motivation_boost: float = 0.0, max_chars: int = 6000) -> dict[str, Any]:
    """The persona as of ``as_of``, as a prompt: ``{"format", "persona", "as_of", "mode", "lang", "query", "text",
    "sha256", "chars", "epoch", "used": {"events", "layers", "relations"}, "assets", "dropped", "over_budget"}``.

    ``query`` adds the memories that bear on it (at most ``k_query``); ``k_epoch`` memories per epoch of life and
    ``k_circle`` people are shown at most. ``selfhood`` brings an embedder for the search (lexical without one);
    ``motivation_boost`` is passed to it (see ``Persona.recall``)."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}, not {mode!r}")
    if lang not in LANGS:
        raise ValueError(f"lang is one of {', '.join(LANGS)}, not {lang!r}")
    if min(k_epoch, k_query, k_circle) < 0 or max_chars < 1:
        raise ValueError("the k's must not be negative and max_chars must be positive")
    t = _T[lang]
    p = persona
    me = selfhood if selfhood is not None else Selfhood(p)
    if me.persona is not p:
        raise ValueError("the Self given belongs to another persona")
    moment = p.moment(as_of)
    day = str(as_of)
    ep = p.epoch(moment)
    lines: list[dict[str, Any]] = []

    def add(priority: int, section: str, text: str, *refs: tuple[str, str]) -> None:
        lines.append({"p": priority, "s": section, "t": text, "refs": list(refs)})

    # -- core
    add(0, "title", t["title"].format(who=p.name or p.id, as_of=day))
    consent = p.consent or {}
    add(0, "title", t["synthetic"] if p.synthetic else t["real"].format(at=consent.get("at"), scope=consent.get("scope")))
    add(0, "core", t["born"].format(born=p.born, age=f"{p.age(moment):.1f}", as_of=day))
    name = ep["name"] if lang == "en" else ep["name_ru"]
    add(0, "core", t["epoch"].format(
        number=ep["number"], name=name, a=_n(ep["from_age"]),
        to=t["to"].format(b=_n(ep["until_age"])) if ep["until_age"] is not None else "",
        era=ep["era"] if lang == "en" else ep["era_ru"], phase=ep["phase"] if lang == "en" else ep["phase_ru"],
        motivation=ep["motivation_name"] if lang == "en" else ep["motivation_ru"],
        sense=ep["sense"] if lang == "en" else ep["sense_ru"]))
    if ep["crisis"]:
        add(0, "core", t["crisis"].format(crisis=ep["crisis"] if lang == "en" else ep["crisis_ru"],
                                          left=f"{ep['years_left']:.1f}"))
    if p.periodization is not None:
        add(1, "core", t["stage"].format(stage=p.stage(moment)))
    if p.traits.strip():
        add(1, "core", t["traits"].format(traits=" ".join(p.traits.split())))
    add(1, "core", t["big5"].format(values=" · ".join(f"{k} {v:.2f}" for k, v in p.big5(moment).items())))

    # -- Human
    look = p.look(moment)
    if any(look.values()):
        for kind in HUMAN_KINDS:
            if look[kind]:
                files = sum(len(x["assets"]) for x in look[kind])
                add(1, "human", f"- {t['kinds'][kind]}: " + "; ".join(x["text"] for x in look[kind])
                    + (t["files"].format(n=files) if files else ""), *[("layers", x["layer"]) for x in look[kind]])
    else:
        add(2, "human", t["no_human"])

    # -- Self: preferences, the life by epochs, the question
    for i, pref in enumerate(p.preferences(moment).values()):
        add(1 if i < 5 else 3, "prefs", t["pref"].format(topic=pref["topic"], value=pref["value"], since=pref["since"]),
            ("events", pref["event"]))
    for block in me.by_epoch(moment, k=k_epoch):
        name = block["name"] if lang == "en" else block["name_ru"]
        count = t["count"].format(n=block["remembered"]) if block["remembered"] else t["none"]
        add(1 if block["current"] else 2, "life", t["block"].format(
            number=block["number"], name=name, a=_n(block["from_age"]),
            to=t["to"].format(b=_n(block["until_age"])) if block["until_age"] is not None else "",
            now=t["now"] if block["current"] else "", count=count))
        for j, m in enumerate(block["memories"]):
            add(2 if j == 0 else 3, "life", "  " + _memory(m, t), ("events", m["event"]))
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

    add(0, "use", t[mode].format(as_of=day))

    # -- the budget: drop the least needed lines, the latest of them first, until the text fits. Each drop only
    # shortens the text, so the fewest drops that fit are found by bisection, not by rendering after every one.
    order = sorted((i for i, line in enumerate(lines) if line["p"] > 0), key=lambda i: (lines[i]["p"], i),
                   reverse=True)

    def without(n: int) -> list[dict[str, Any]]:
        gone = set(order[:n])
        return [line for i, line in enumerate(lines) if i not in gone]

    dropped = 0
    if len(_render(lines, t, query)) > max_chars:
        low, high = 1, len(order)
        if len(_render(without(high), t, query)) > max_chars:
            low = high
        while low < high:
            mid = (low + high) // 2
            if len(_render(without(mid), t, query)) <= max_chars:
                high = mid
            else:
                low = mid + 1
        dropped = low
    lines = without(dropped)
    text = _render(lines, t, query)

    used: dict[str, list[str]] = {"events": [], "layers": [], "relations": []}
    for line in lines:
        for kind, rid in line["refs"]:
            if rid not in used[kind]:
                used[kind].append(rid)
    assets = [dict(a) for layer in p.human if layer.id in used["layers"] for a in layer.assets]
    return {"format": PTP_FORMAT, "persona": p.id, "as_of": day, "mode": mode, "lang": lang, "query": query,
            "text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text),
            "epoch": ep, "used": used, "assets": assets, "dropped": dropped, "over_budget": len(text) > max_chars}


def _render(lines: list[dict[str, Any]], t: dict[str, Any], query: str) -> str:
    out: list[str] = []
    for section in _SECTIONS:
        body = [line["t"] for line in lines if line["s"] == section]
        if not body:
            continue
        if section != "title":
            out.append("")
            out.append(t[section].format(query=clip(query, 80)) if section == "question" else t[section])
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
