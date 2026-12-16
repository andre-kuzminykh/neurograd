"""The memory of an AI assistant: the assistant itself, its users, the relations between them — as of any date.

The assistant is a persona (``kind="assistant"``) with a Self, a look and voice, and a circle of its own; each
user is a persona too: what the assistant knows of them, as of a date. A relation on each side links to the other
persona (``Relation.persona``), so for any moment both sides can be read — how the assistant stood with the user,
and how the user stood with it — and both persona-time prompts can be assembled as of that moment. An interaction
is recorded on both sides under one id (``interact``). The summaries of every period, as consolidated and as
reflected on later, are kept beside them (``summaries``).

``context(speaker, listener, as_of)`` is what an assistant needs to talk with one user: its own persona-time prompt
to speak from, narrowed to itself (nothing it shared with another user), the user's as the assistant knows them,
and their relationship — both sides as of the date, and the pyramid of what they did together.

**Privacy.** A user's persona is built from a real person's records: it is ``synthetic: false`` and carries their
consent. Nothing one user shared reaches another: the speaker is shown in the ``self`` scope, the listener in
``self+<speaker>``, the relationship in ``with:<listener>`` (``Persona.view``). ``forget`` removes a persona with
everything about it held elsewhere — the relations to it, the interactions with it on the other side, and every
summary written from them — and ``forget_events`` removes single records with their other side. What was removed is
gone from this memory; copies outside it (backups, logs, prompts already sent) are not Pygmalion's to reach.

A memory is saved as one JSON file in Pygmalion's own format, ``pygmalion.memory/1``: ``{"format", "personas":
[...as in pygmalion.personas/1...], "summaries": [...]}``. Everything stays offline: a model writes a summary only
through a ``ModelSummarizer`` the host gives to ``consolidate`` or ``reflect``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from ._time import When, parse_time, stamp
from .periods import Period, pyramid
from .persona import Event, Persona
from .prompt import _T as _PROMPT_T
from .prompt import _period_label, _reflected, persona_time_prompt
from .social import Relation
from .summaries import Summaries, Summarizer, Summary, Timeline, consolidate, in_force, reflect

MEMORY_FORMAT = "pygmalion.memory/1"
CONTEXT_FORMAT = "pygmalion.context/0"
_SHARES = {"speaker": 0.4, "listener": 0.35, "relationship": 0.25}  # of a context's budget
_T = {
    "en": {"title": "# Context: {speaker} speaking with {listener}, as of {as_of}",
           "relationship": "## The relationship as of {as_of}",
           "side": "- {a} → {b}: {role}, since {since}, closeness {closeness}",
           "changed": "  - {at}: {what}", "closeness": "closeness {value}", "role": "role {value}",
           "none": "- {a} → {b}: no relation recorded", "count": "- Together {n} time(s) before {as_of}",
           "history": "## What they did together, from the whole down to yesterday",
           "today": "## Together today ({day})", "life": "All"},
    "ru": {"title": "# Контекст: {speaker} говорит с {listener}, на {as_of}",
           "relationship": "## Отношения на {as_of}",
           "side": "- {a} → {b}: {role}, с {since}, близость {closeness}",
           "changed": "  - {at}: {what}", "closeness": "близость {value}", "role": "роль {value}",
           "none": "- {a} → {b}: отношение не записано", "count": "- Вместе до {as_of}: {n} раз(а)",
           "history": "## Что было вместе: от целого к вчерашнему",
           "today": "## Вместе сегодня ({day})", "life": "Всё"},
}


class Reading:
    """Reading a memory as of a date: the pyramid of a persona, a relationship, an assistant's context. How the
    personas and the summaries are fetched is the memory's: ``Memory`` holds them all, a ``Store`` reads one scope
    of one persona at a time. Either way the text is the same."""

    summaries: Any
    index: Any = None  # a retrieval.Index: the host's search, given to every persona-time prompt of a context

    def _scoped(self, persona_id: str, scope: str, *, end: datetime | None = None) -> Persona:
        """A persona whose view in ``scope`` — and, for ``self+<id>``, in ``self`` and ``with:<id>`` too — and whose
        scope keys there are the whole persona's; for ``core``, one with the core alone. With ``end``, records that
        begin at or after it may be left out (nothing as of ``end`` shows them)."""
        raise NotImplementedError

    def _linked(self, persona_id: str, other: str) -> bool:
        """Whether a relation of ``persona_id`` links to ``other``."""
        raise NotImplementedError

    # -- reading as of a date -------------------------------------------------------------------------------------
    def pyramid(self, persona_id: str, as_of: When, *, scope: str = "all", lang: str = "en") -> list[dict[str, Any]]:
        """The pyramid of a persona as of a date, with the summary in force for each period (``None`` where nothing
        is in it), and today's records."""
        p = self._scoped(persona_id, scope)
        view = p.view(scope)
        moment = p.moment(as_of)
        pyr = pyramid(view, moment)
        out = []
        timeline = Timeline(p, p.scope_key(scope))
        for period in [pyr.life, *pyr.parts]:
            s = (in_force(p, self.summaries, period, moment, scope=scope, lang=lang, timeline=timeline)
                 if period.start < moment else None)
            out.append({**period.to_dict(), "summary": s.to_dict() if s else None})
        out.append({**pyr.today.to_dict(), "events": [e.id for e in view.known(moment) if e.begins >= pyr.today.start]})
        return out

    def relationship(self, a: str, b: str, as_of: When) -> dict[str, Any]:
        """Both sides of the relation between ``a`` and ``b`` as of a date — role, closeness, since when, the
        changes so far — and how many times they were together before it, and the last."""
        pa = self._scoped(a, f"with:{b}" if self._linked(a, b) else "core")
        pb = self._scoped(b, f"with:{a}" if self._linked(b, a) else "core")
        return self._relationship(pa, pb, as_of)

    @staticmethod
    def _relationship(pa: Persona, pb: Persona, as_of: When) -> dict[str, Any]:
        a, b = pa.id, pb.id
        moment = max(pa.moment(as_of), pb.moment(as_of))

        def side(p: Persona, other: str) -> dict[str, Any] | None:
            r = next((r for r in p.relations if r.persona == other), None)
            if r is None or not r.begun(moment, p.birth):
                return None
            return {"persona": p.id, "relation": r.id, "role": r.role_at(moment), "closeness": r.closeness_at(moment),
                    "since": r.start or p.born, "until": r.end if r.ended_before(moment) else None,
                    "changes": r.changes_before(moment), "text": r.text}

        together = pa.view(f"with:{b}").known(moment) if b in pa.linked().values() else []
        last = together[-1] if together else None
        return {"as_of": stamp(moment), "a": side(pa, b), "b": side(pb, a), "together": len(together),
                "last": {"event": last.id, "when": last.when, "text": last.text} if last else None}

    def context(self, speaker: str, listener: str, as_of: When, *, query: str = "", lang: str = "en",
                max_chars: int = 9000, **options: Any) -> dict[str, Any]:
        """What ``speaker`` (an assistant) needs to talk with ``listener`` (a user) as of a date: its own
        persona-time prompt to speak from (``embody``, scope ``self``), the user's as it knows them (``observe``,
        scope ``self+<speaker>``) and their relationship (both sides, and the pyramid of ``with:<listener>``).
        Nothing shared with anyone else is in it. ``options`` go to ``persona_time_prompt``. Of ``max_chars``, the
        speaker's prompt gets up to 40%, the listener's 35% and the relationship 25%, and what one part leaves
        unused goes to the next (the speaker's to the listener's, then to the relationship); ``over_budget`` says
        when the parts that are never dropped (each prompt's core, the two sides of the relation) do not fit."""
        if not self._linked(speaker, listener):
            raise ValueError(f"{speaker!r} has no relation linked to {listener!r}: they have not met")
        scope_l = f"self+{speaker}" if self._linked(listener, speaker) else "self"
        until = parse_time(as_of)  # records from then on are not known as of then: a store need not read them
        ps, pl = self._scoped(speaker, f"self+{listener}", end=until), self._scoped(listener, scope_l, end=until)
        moment = max(ps.moment(as_of), pl.moment(as_of))
        day = str(as_of)
        t = _T[lang]
        if self.index is not None and "selfhood" not in options:
            options.setdefault("retriever", self.index)
        title = t["title"].format(speaker=ps.name or ps.id, listener=pl.name or pl.id, as_of=day)
        room = max_chars - len(title) - 6  # the title, and the blank lines between the parts

        def fit(who: Persona, mode: str, scope: str, share: int) -> dict[str, Any]:
            """A prompt that fits ``share`` once its headings go a level down inside the context."""
            def build(n: int) -> dict[str, Any]:
                return persona_time_prompt(who, as_of, query=query, mode=mode, lang=lang, summaries=self.summaries,
                                           scope=scope, max_chars=max(1, n), **options)
            out = build(share)
            extra = sum(line.startswith("#") for line in out["text"].splitlines())
            return build(share - extra) if out["chars"] + extra > share else out

        share = int(room * _SHARES["speaker"])
        mine = fit(ps, "embody", "self", share)
        share = int(room * _SHARES["listener"]) + max(0, share - len(_demote(mine["text"])))
        theirs = fit(pl, "observe", scope_l, share)
        share = int(room * _SHARES["relationship"]) + max(0, share - len(_demote(theirs["text"])))
        rel = self._relationship(ps, pl, as_of)
        rel_lines, rel_used = self._relationship_lines(ps, listener, rel, moment, day, lang, max(1, share))
        text = "\n".join([title, "", _demote(mine["text"]), "", _demote(theirs["text"]), "", *rel_lines])
        return {"format": CONTEXT_FORMAT, "speaker": speaker, "listener": listener, "as_of": day, "lang": lang,
                "query": query, "text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "chars": len(text), "over_budget": len(text) > max_chars, "speaker_prompt": mine,
                "listener_prompt": theirs, "relationship": rel,
                "used": {speaker: mine["used"], listener: theirs["used"], "relationship": rel_used}}

    def _relationship_lines(self, ps: Persona, listener: str, rel: dict[str, Any], moment: Any, day: str, lang: str,
                            budget: int) -> tuple[list[str], dict[str, list[str]]]:
        t = _T[lang]
        lines = [t["relationship"].format(as_of=day)]
        for key, a, b in (("a", ps.id, listener), ("b", listener, ps.id)):
            side = rel[key]
            if side is None:
                lines.append(t["none"].format(a=a, b=b))
                continue
            lines.append(t["side"].format(a=a, b=b, role=side["role"], since=side["since"],
                                          closeness=f"{side['closeness']:.2f}"))
            for c in side["changes"]:
                what = ", ".join(t[k].format(value=c[k]) for k in ("closeness", "role") if k in c)
                lines.append(t["changed"].format(at=c["at"], what=what + (f" — {c['note']}" if c.get("note") else "")))
        lines.append(t["count"].format(n=rel["together"], as_of=day))
        scope = f"with:{listener}"
        view = ps.view(scope)
        pyr = pyramid(view, moment)
        history: list[tuple[str, str]] = []  # (line, the summary's ref); the life first, then oldest to newest
        timeline = Timeline(ps, ps.scope_key(scope))
        for period in [pyr.life, *pyr.parts]:
            if not period.start < moment:
                continue
            s = in_force(ps, self.summaries, period, moment, scope=scope, lang=lang, timeline=timeline)
            if s is not None:
                label = t["life"] if period.level == "life" else _period_label(_PROMPT_T[lang], period, ps, lang)
                history.append((f"- {label}: {s.text}{_reflected(_PROMPT_T[lang], s)}", f"{s.key}@{s.written}"))
        today = [e for e in view.known(moment) if e.begins >= pyr.today.start]

        def build() -> list[str]:
            told = ["", t["history"], *[line for line, _ in history]] if history else []
            now = (["", t["today"].format(day=moment.date().isoformat())]
                   + [f"- {e.when} · {e.kind}: {e.text}" for e in today]) if today else []
            return lines + told + now

        # Over the budget, the oldest periods go first and the whole life last; then today's earliest exchanges.
        # The latest exchange and the two sides of the relation always stay.
        while history and len("\n".join(build())) > budget:
            history.pop(1 if len(history) > 1 else 0)
        while len(today) > 1 and len("\n".join(build())) > budget:
            today.pop(0)
        return build(), {"events": [e.id for e in today], "summaries": [ref for _, ref in history]}


class Memory(Reading):
    """Personas and the summaries of their lives, kept together so that links between them hold."""

    def __init__(self, personas: Iterable[Persona] = (), summaries: Iterable[Summary] = ()) -> None:
        self.personas: dict[str, Persona] = {}
        for p in personas:
            if p.id in self.personas:
                raise ValueError(f"persona {p.id!r} appears twice")
            self.personas[p.id] = p
        self.summaries = Summaries(summaries)
        # interaction id -> (the moment it happened, the personas that recorded it)
        self._interactions: dict[str, tuple[Any, frozenset[str]]] = {}
        self._check()

    # -- personas, relations, records -----------------------------------------------------------------------------
    def persona(self, persona_id: str) -> Persona:
        try:
            return self.personas[persona_id]
        except KeyError:
            raise KeyError(f"no persona {persona_id!r} in this memory") from None

    def _scoped(self, persona_id: str, scope: str, *, end: datetime | None = None) -> Persona:
        return self.persona(persona_id)  # the whole persona: each of its views is its own

    def _linked(self, persona_id: str, other: str) -> bool:
        return other in self.persona(persona_id).linked().values()

    def add(self, persona: Persona) -> Persona:
        """Add a persona; a relation in it may link only to personas already here (or added later with ``meet``)."""
        if persona.id in self.personas:
            raise ValueError(f"persona {persona.id!r} is already in this memory")
        self.personas[persona.id] = persona
        try:
            self._check(persona)
        except ValueError:
            del self.personas[persona.id]
            raise
        return persona

    def meet(self, a: str, b: str, *, at: When, role_a: str, role_b: str, closeness_a: float = 0.5,
             closeness_b: float = 0.5, text_a: str = "", text_b: str = "") -> tuple[Relation, Relation]:
        """Link two personas from ``at``: ``a`` sees ``b`` as ``role_a`` and ``b`` sees ``a`` as ``role_b``. Each
        side's relation has the other's id as its own."""
        start = stamp(max(self.persona(a).moment(at), self.persona(b).moment(at)))
        ra = Relation(id=b, role=role_a, text=text_a, start=start, closeness=closeness_a, persona=b)
        rb = Relation(id=a, role=role_b, text=text_b, start=start, closeness=closeness_b, persona=a)
        before = self.persona(a)
        self._replace(a, relations=before.relations + [ra])
        try:
            self._replace(b, relations=self.persona(b).relations + [rb])
        except ValueError:
            self.personas[a] = before  # both sides, or neither
            raise
        return ra, rb

    def change(self, persona_id: str, relation_id: str, *, at: When, closeness: float | None = None,
               role: str | None = None, note: str | None = None) -> Relation:
        """Record that a relation changed at ``at``: its closeness, its role, or both."""
        p = self.persona(persona_id)
        relation = next((r for r in p.relations if r.id == relation_id), None)
        if relation is None:
            raise KeyError(f"persona {persona_id!r} has no relation {relation_id!r}")
        change: dict[str, Any] = {"at": stamp(p.moment(at))}
        if closeness is not None:
            change["closeness"] = closeness
        if role is not None:
            change["role"] = role
        if note is not None:
            change["note"] = note
        changed = dataclasses.replace(relation, history=list(relation.history) + [change])
        self._replace(persona_id, relations=[changed if r.id == relation_id else r for r in p.relations])
        return changed

    def record(self, persona_id: str, event: Event | Mapping[str, Any]) -> Event:
        """Add a record to a persona's timeline."""
        p = self.persona(persona_id)
        e = event if isinstance(event, Event) else Event.from_dict(event, f"e{len(p.events) + 1}")
        self._replace(persona_id, events=p.events + [e])
        return e

    def interact(self, a: str, b: str, *, at: When, kind: str, text_a: str, text_b: str, interaction: str | None = None,
                 salience: float = 0.5, valence_a: float = 0.0, valence_b: float = 0.0, quote_a: str | None = None,
                 quote_b: str | None = None, source: str | None = None,
                 facts_a: Iterable[Mapping[str, Any]] = (), facts_b: Iterable[Mapping[str, Any]] = (),
                 preferences_a: Iterable[Mapping[str, Any]] = (),
                 preferences_b: Iterable[Mapping[str, Any]] = ()) -> tuple[Event, Event]:
        """Record one interaction on both sides under one id: ``text_a`` in ``a``'s timeline, ``text_b`` in
        ``b``'s, each naming the other. They must have met (``meet``). ``facts_b`` and ``preferences_b`` are what
        ``b`` said of themselves then (``Event.facts``, ``Event.preferences``), kept on ``b``'s side; likewise
        ``facts_a`` and ``preferences_a``."""
        pa, pb = self.persona(a), self.persona(b)
        rel_a = next((r for r in pa.relations if r.persona == b), None)
        rel_b = next((r for r in pb.relations if r.persona == a), None)
        if rel_a is None or rel_b is None:
            raise ValueError(f"{a!r} and {b!r} have not met: link them first (meet)")
        when = stamp(pa.moment(at))
        used = self._interactions
        if interaction is None:
            ids_a, ids_b = {e.id for e in pa.events}, {e.id for e in pb.events}
            n = len(used) + 1
            while f"i{n}" in used or f"i{n}" in ids_a or f"i{n}" in ids_b:
                n += 1
            interaction = f"i{n}"
        elif interaction in used:
            raise ValueError(f"interaction {interaction!r} is already recorded")
        ea = Event(id=interaction, kind=kind, text=text_a, at=when, salience=salience, valence=valence_a,
                   quote=quote_a, people=[rel_a.id], interaction=interaction, source=source,
                   facts=[dict(f) for f in facts_a], preferences=[dict(x) for x in preferences_a])
        eb = Event(id=interaction, kind=kind, text=text_b, at=when, salience=salience, valence=valence_b,
                   quote=quote_b, people=[rel_b.id], interaction=interaction, source=source,
                   facts=[dict(f) for f in facts_b], preferences=[dict(x) for x in preferences_b])
        self._replace(a, events=pa.events + [ea])
        try:
            self._replace(b, events=pb.events + [eb])
        except ValueError:
            self._replace(a, events=pa.events)
            self._interactions.pop(interaction, None)  # it was new: refused above otherwise
            raise
        return ea, eb

    # -- consolidation and reflection -----------------------------------------------------------------------------
    def scopes(self, persona_id: str) -> list[str]:
        """The scopes a persona's summaries are kept in: ``all`` for a persona linked to nobody; otherwise ``self``
        and ``with:<id>`` for each linked persona, and ``all`` too when there is only one."""
        links = sorted(self.persona(persona_id).linked().values())
        if not links:
            return ["all"]
        return ["self", *[f"with:{x}" for x in links], *(["all"] if len(links) == 1 else [])]

    def consolidate(self, until: When, *, summarizer: Summarizer | None = None, lang: str = "en",
                    personas: Iterable[str] | None = None) -> list[Summary]:
        """Write the summaries of every period that has closed by ``until``, for each persona in each of its scopes
        (``scopes``). Periods already summarized are left as they are."""
        out: list[Summary] = []
        chosen = list(personas or self.personas)
        for pid in chosen:
            self.persona(pid).moment(until)  # every persona is born by then, or nothing is written
        for pid in chosen:
            for scope in self.scopes(pid):
                out += consolidate(self.persona(pid), self.summaries, until, summarizer=summarizer, scope=scope,
                                   lang=lang)
        return out

    def reflect(self, persona_id: str, at: When, *, period: Period | None = None, scope: str = "all",
                summarizer: Summarizer | None = None, lang: str = "en") -> Summary:
        """Look back from ``at`` at a closed period of a persona (the whole life when none is given) and keep the
        new summary beside the old ones."""
        return reflect(self.persona(persona_id), self.summaries, at, period=period, summarizer=summarizer,
                       scope=scope, lang=lang)

    # -- forgetting -----------------------------------------------------------------------------------------------
    def forget(self, persona_id: str) -> dict[str, int]:
        """Remove a persona and everything about it held elsewhere: the relations linked to it, the records of
        interactions with it on the other side, and every summary of it, in a scope with it, or covering a removed
        record. Returns how many of each went."""
        self.persona(persona_id)
        gone_events: dict[str, set[str]] = {persona_id: {e.id for e in self.personas[persona_id].events}}
        interactions = {e.interaction for e in self.personas[persona_id].events if e.interaction}
        counts = {"personas": 1, "relations": 0, "events": len(gone_events[persona_id]), "summaries": 0}
        del self.personas[persona_id]
        for pid, p in list(self.personas.items()):
            rels = {r.id for r in p.relations if r.persona == persona_id}
            events = [e for e in p.events if (set(e.people) & rels) or (e.interaction in interactions)]
            if not rels and not events:
                continue
            gone_events[pid] = {e.id for e in events}
            counts["relations"] += len(rels)
            counts["events"] += len(events)
            self.personas[pid] = dataclasses.replace(
                p, events=[e for e in p.events if e.id not in gone_events[pid]],
                relations=[r for r in p.relations if r.id not in rels])
        counts["summaries"] = self.summaries.remove(
            lambda s: s.persona == persona_id or s.scope in (f"with:{persona_id}", f"self+{persona_id}")
            or bool(set(s.covers) & gone_events.get(s.persona, set())))
        self._check()  # rebuilds the index of interactions
        return counts

    def forget_events(self, persona_id: str, event_ids: Iterable[str]) -> dict[str, int]:
        """Remove records of a persona, with the other side of each interaction among them and every summary
        covering any of them. Returns how many of each went."""
        p = self.persona(persona_id)
        ids = set(event_ids)
        unknown = ids - {e.id for e in p.events}
        if unknown:
            raise KeyError(f"persona {persona_id!r} has no record(s) {sorted(unknown)}")
        interactions = {e.interaction for e in p.events if e.id in ids and e.interaction}
        gone: dict[str, set[str]] = {}
        for pid, q in list(self.personas.items()):
            drop = {e.id for e in q.events if (pid == persona_id and e.id in ids) or e.interaction in interactions}
            if drop:
                gone[pid] = drop
                self.personas[pid] = dataclasses.replace(q, events=[e for e in q.events if e.id not in drop])
        n = self.summaries.remove(lambda s: bool(set(s.covers) & gone.get(s.persona, set())))
        self._check()  # rebuilds the index of interactions
        return {"events": sum(len(v) for v in gone.values()), "summaries": n}

    # -- the file ---------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"format": MEMORY_FORMAT, "personas": [p.to_dict() for p in self.personas.values()],
                "summaries": [s.to_dict() for s in self.summaries]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Memory":
        if data.get("format") != MEMORY_FORMAT:
            raise ValueError(f"not a memory file: format {data.get('format')!r}, expected {MEMORY_FORMAT}")
        return cls([Persona.from_dict(p) for p in data.get("personas") or []],
                   [Summary.from_dict(s) for s in data.get("summaries") or []])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- integrity --------------------------------------------------------------------------------------------------
    def _replace(self, persona_id: str, **changes: Any) -> Persona:
        before = self.persona(persona_id)
        old = {id(e) for e in before.events}
        fresh = [e for e in changes.get("events", ()) if id(e) not in old]  # only new records need checking
        self.personas[persona_id] = dataclasses.replace(before, **changes)
        try:
            self._check(self.personas[persona_id], fresh)
        except ValueError:
            self.personas[persona_id] = before
            raise
        return self.personas[persona_id]

    def _check(self, only: Persona | None = None, fresh: Iterable[Event] | None = None) -> None:
        """Links resolve to personas here, and an interaction is recorded once per persona and at one moment. With
        ``only`` (a persona just added or changed) only it is checked — only its ``fresh`` records, if given —
        against the index of interactions; without, everything is, and the index is rebuilt. Nothing is changed
        unless all of it holds."""
        index = self._interactions if only is not None else {}
        new: dict[str, tuple[Any, frozenset[str]]] = {}
        for p in [only] if only is not None else list(self.personas.values()):
            for r in p.relations:
                if r.persona is not None and r.persona not in self.personas:
                    raise ValueError(f"persona {p.id!r}: relation {r.id!r} links to {r.persona!r}, not in this memory")
            for e in p.events if fresh is None or only is None else fresh:
                if not e.interaction:
                    continue
                when, holders = new.get(e.interaction) or index.get(e.interaction) or (None, frozenset())
                if p.id in holders:
                    raise ValueError(f"persona {p.id!r}: an interaction is recorded twice")
                if when is not None and when != e.begins:
                    raise ValueError(f"interaction {e.interaction!r} is recorded at two different moments")
                new[e.interaction] = (e.begins, holders | {p.id})
        if only is None:
            for s in self.summaries:
                if s.persona not in self.personas:
                    raise ValueError(f"a summary belongs to {s.persona!r}, not in this memory")
            self._interactions = new
        else:
            self._interactions.update(new)


def _demote(text: str) -> str:
    """Headings one level down, so that a persona-time prompt sits inside a context."""
    return "\n".join("#" + line if line.startswith("#") else line for line in text.splitlines())
