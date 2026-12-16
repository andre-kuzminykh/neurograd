"""The memory at scale: what ``Memory`` holds, kept in one SQLite file and read one scope at a time.

``Memory`` holds every persona in RAM and copies a persona's whole timeline on every write. An assistant with a
million users cannot work that way. ``Store`` keeps the same personas, relations, records and summaries in SQLite
(the standard library's), and each read takes from the file only the scope it needs: a context for one user reads
the assistant's own records and its records with that user, the user's own and theirs with the assistant —
nothing of any other user, however many there are. Its methods are ``Memory``'s, and so is every text it gives:
the pyramid, the relationship and the context are assembled by the same code (``Reading``) from the same records,
and the tests compare them.

**Scopes, by row.** Each record keeps who it was shared with (``Persona.group_of``: the linked personas, sorted
and comma-joined; empty for the persona's own), so a scope is a condition on an index: ``self`` is the empty group,
``with:<id>`` that one persona, ``self+<id>`` both. A persona read for a scope carries its core, its relations to
people who are not personas, the relation of the scope, and one more linked relation when the whole persona has
one — so its view and its scope keys there are the whole persona's.

**Consolidation as it falls due.** Every record queues its day, in each scope it is consolidated in
(``Memory.scopes``), with the moment the first of its periods closes; ``consolidate(until)`` takes the days that
are due, writes the summaries of their periods (the day, its week, month, year and era) that have closed by then
and have none, and reads each scope only across those periods — not every record again. A day leaves the queue
when the largest of its periods has closed. A late record, a summary forgotten, a persona meeting its first person
or its second, or losing one: the queue follows each.

**Forgetting.** ``forget`` and ``forget_events`` remove what ``Memory``'s do, by index: the persona, the relations
to it, the records of interactions with it on the other side, and every summary written from a removed record
(a summary is found by the scope and the time it covers). With a host's search (``retriever``), its passages go
too. SQLite marks the freed pages for reuse; ``vacuum()`` rewrites the file without them.

**The host's search.** With a ``retriever`` (any object with the family's Retriever methods, Neuronium's or
another), every record is indexed as a passage there under ``namespace`` when it is written, removed when it is
forgotten, and searched — within the scope — when a persona-time prompt has a question (``retrieval``).
"""
from __future__ import annotations

import dataclasses
import json
from collections import OrderedDict
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from ._time import When, parse_time, stamp
from .memory import MEMORY_FORMAT, Memory, Reading
from .periods import LEVELS, Period, chain
from .persona import Event, Persona, stored_records
from .retrieval import NAMESPACE, Index
from .social import Relation
from .summaries import Extractive, Summarizer, Summary, Timeline, _write, reflect

_QUEUE = ("INSERT INTO pending (persona, scope, day, due) VALUES (?,?,?,?) "
          "ON CONFLICT (persona, scope, day) DO UPDATE SET due = min(due, excluded.due)")
_CACHE = 4096  # personas' cores kept parsed
_RECORDS = 100_000  # records kept parsed: a record's row never changes once written (it is added, or deleted)

STORE_FORMAT = "pygmalion.store/1"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS personas (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, born TEXT NOT NULL,
    links INTEGER NOT NULL DEFAULT 0, core TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS relations (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, persona TEXT NOT NULL, id TEXT NOT NULL, other TEXT,
    data TEXT NOT NULL, UNIQUE (persona, id));
CREATE UNIQUE INDEX IF NOT EXISTS relations_link ON relations(persona, other) WHERE other IS NOT NULL;
CREATE INDEX IF NOT EXISTS relations_other ON relations(other) WHERE other IS NOT NULL;
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, persona TEXT NOT NULL, id TEXT NOT NULL, grp TEXT NOT NULL,
    at TEXT NOT NULL, interaction TEXT, data TEXT NOT NULL, UNIQUE (persona, id));
CREATE INDEX IF NOT EXISTS events_scope ON events(persona, grp, at);
CREATE INDEX IF NOT EXISTS events_interaction ON events(interaction) WHERE interaction IS NOT NULL;
CREATE TABLE IF NOT EXISTS event_links (
    other TEXT NOT NULL, persona TEXT NOT NULL, event TEXT NOT NULL, PRIMARY KEY (other, persona, event)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS interactions (id TEXT PRIMARY KEY, at TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS counts (name TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS summaries (
    persona TEXT NOT NULL, scope TEXT NOT NULL, key TEXT NOT NULL, level TEXT NOT NULL, start TEXT NOT NULL,
    written TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (persona, scope, key, written));
CREATE INDEX IF NOT EXISTS summaries_life ON summaries(persona, scope, level, written);
CREATE INDEX IF NOT EXISTS summaries_time ON summaries(persona, scope, start);
CREATE INDEX IF NOT EXISTS summaries_scope ON summaries(scope);
CREATE TABLE IF NOT EXISTS pending (
    persona TEXT NOT NULL, scope TEXT NOT NULL, day TEXT NOT NULL, due TEXT NOT NULL,
    PRIMARY KEY (persona, scope, day)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS pending_due ON pending(due);
"""


def _ts(moment: datetime) -> str:
    """A moment as sortable text: naive UTC with microseconds."""
    return moment.isoformat(timespec="microseconds")


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _core(persona: Persona) -> dict[str, Any]:
    d = persona.to_dict()
    d.pop("events", None)
    d.pop("relations", None)
    return d


def _scope_order(scope: str) -> tuple[int, str]:
    """The order ``Memory.scopes`` lists them in: self, then with:<id> by id, then all."""
    return (0, "") if scope == "self" else (2, "") if scope == "all" else (1, scope)


class _Summaries:
    """The summaries in the file, read one period at a time: what ``Summaries`` offers ``in_force``,
    ``request_for``, ``consolidate`` and ``reflect``."""

    def __init__(self, store: "Store") -> None:
        self._store = store

    def add(self, summary: Summary) -> Summary:
        try:
            self._store._db.execute(
                "INSERT INTO summaries (persona, scope, key, level, start, written, data) VALUES (?,?,?,?,?,?,?)",
                (summary.persona, summary.scope, summary.key, summary.level, _ts(summary.begins), _ts(summary.at),
                 _dump(summary.to_dict())))
        except sqlite3.IntegrityError:
            raise ValueError(f"a summary of {summary.persona!r} {summary.level} {summary.label!r} in scope "
                             f"{summary.scope!r} was already written at {summary.written}") from None
        return summary

    def latest(self, persona: str, scope: str, key: str, as_of: datetime) -> Summary | None:
        row = self._store._db.execute(
            "SELECT data FROM summaries WHERE persona=? AND scope=? AND key=? AND written<=? "
            "ORDER BY written DESC LIMIT 1", (persona, scope, key, _ts(as_of))).fetchone()
        return Summary.from_dict(json.loads(row[0])) if row else None

    def latest_life(self, persona: str, scope: str, as_of: datetime) -> Summary | None:
        row = self._store._db.execute(
            "SELECT data FROM summaries WHERE persona=? AND scope=? AND level='life' AND written<=? "
            "ORDER BY written DESC LIMIT 1", (persona, scope, _ts(as_of))).fetchone()
        return Summary.from_dict(json.loads(row[0])) if row else None

    def versions(self, persona: str, scope: str, key: str) -> list[Summary]:
        rows = self._store._db.execute(
            "SELECT data FROM summaries WHERE persona=? AND scope=? AND key=? ORDER BY written",
            (persona, scope, key)).fetchall()
        return [Summary.from_dict(json.loads(r[0])) for r in rows]

    def of(self, persona: str) -> list[Summary]:
        rows = self._store._db.execute("SELECT data FROM summaries WHERE persona=? ORDER BY scope, key, written",
                                       (persona,)).fetchall()
        return [Summary.from_dict(json.loads(r[0])) for r in rows]

    def __iter__(self) -> Iterator[Summary]:
        rows = self._store._db.execute(
            "SELECT s.data FROM summaries s JOIN personas p ON p.id = s.persona "
            "ORDER BY p.seq, s.scope, s.key, s.written").fetchall()
        for r in rows:
            yield Summary.from_dict(json.loads(r[0]))

    def __len__(self) -> int:
        return int(self._store._db.execute("SELECT count(*) FROM summaries").fetchone()[0])


class Store(Reading):
    """Personas, their relations, records and summaries in one SQLite file (``path``; ``:memory:`` keeps it in RAM).
    ``retriever``: a host's search, kept in step under ``namespace``."""

    def __init__(self, path: str | Path = ":memory:", *, retriever: Any = None, namespace: str = NAMESPACE) -> None:
        self.path = str(path)
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA foreign_keys=OFF")
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.RLock()
        self._db.executescript(_SCHEMA)
        found = self._db.execute("SELECT value FROM meta WHERE key='format'").fetchone()
        if found is None:
            self._db.execute("INSERT INTO meta (key, value) VALUES ('format', ?)", (STORE_FORMAT,))
            self._db.execute("INSERT INTO counts (name, n) VALUES ('interactions', 0)")  # count(*) reads every row
        elif found[0] != STORE_FORMAT:
            raise ValueError(f"not a Pygmalion store: format {found[0]!r}, expected {STORE_FORMAT}")
        self.summaries = _Summaries(self)
        self.index = Index(retriever, namespace) if retriever is not None else None
        self._cores: OrderedDict[str, tuple[dict[str, Any], Persona]] = OrderedDict()  # a core never changes
        self._records: OrderedDict[int, Event] = OrderedDict()  # by row: parsed once, while it stays

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """One write, all or nothing; writes are serialized."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                self._cores.clear()  # nothing read inside a write that did not happen stays
                self._records.clear()  # and a row number it took may be taken again
                raise
            self._db.execute("COMMIT")

    @contextmanager
    def _snapshot(self) -> Iterator[None]:
        """One read, from one state of the file: no write lands halfway through a context."""
        with self._lock:
            if self._db.in_transaction:
                yield
                return
            self._db.execute("BEGIN")
            try:
                yield
            finally:
                self._db.execute("COMMIT")

    def pyramid(self, persona_id: str, as_of: When, *, scope: str = "all", lang: str = "en") -> list[dict[str, Any]]:
        with self._snapshot():
            return super().pyramid(persona_id, as_of, scope=scope, lang=lang)

    def relationship(self, a: str, b: str, as_of: When) -> dict[str, Any]:
        with self._snapshot():
            return super().relationship(a, b, as_of)

    def context(self, speaker: str, listener: str, as_of: When, **options: Any) -> dict[str, Any]:
        with self._snapshot():
            return super().context(speaker, listener, as_of, **options)

    # -- reading ---------------------------------------------------------------------------------------------------
    def ids(self) -> list[str]:
        """The personas' ids, in the order they were added."""
        return [r[0] for r in self._db.execute("SELECT id FROM personas ORDER BY seq")]

    def __len__(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM personas").fetchone()[0])

    def __contains__(self, persona_id: object) -> bool:
        return self._db.execute("SELECT 1 FROM personas WHERE id=?", (persona_id,)).fetchone() is not None

    def persona(self, persona_id: str, scope: str = "all") -> Persona:
        """The persona — whole, or as read for a scope (its view there is the whole persona's)."""
        return self._scoped(persona_id, scope)

    def _core_of(self, persona_id: str) -> tuple[dict[str, Any], Persona]:
        """The persona's core, as stored and as a persona with nothing else (no relations, no records)."""
        found = self._cores.get(persona_id)
        if found is not None:
            self._cores.move_to_end(persona_id)
            return found
        row = self._db.execute("SELECT core FROM personas WHERE id=?", (persona_id,)).fetchone()
        if row is None:
            raise KeyError(f"no persona {persona_id!r} in this memory")
        core = json.loads(row[0])
        found = self._cores[persona_id] = (core, Persona.from_dict(core))
        if len(self._cores) > _CACHE:
            self._cores.popitem(last=False)
        return found

    def _links(self, persona_id: str) -> int:
        """How many personas this one's relations link to."""
        row = self._db.execute("SELECT links FROM personas WHERE id=?", (persona_id,)).fetchone()
        if row is None:
            raise KeyError(f"no persona {persona_id!r} in this memory")
        return int(row[0])

    def _linked(self, persona_id: str, other: str) -> bool:
        self._core_of(persona_id)
        return self._db.execute("SELECT 1 FROM relations WHERE persona=? AND other=?",
                                (persona_id, other)).fetchone() is not None

    def _scoped(self, persona_id: str, scope: str, *, start: datetime | None = None,
                end: datetime | None = None) -> Persona:
        core, _ = self._core_of(persona_id)
        links = self._links(persona_id) if scope not in ("all", "core") else 0
        db = self._db
        rel_sql = "SELECT data FROM relations WHERE persona=? AND other IS NULL"
        rel_args: list[Any] = [persona_id]
        witness: str | None = None  # a linked relation kept so that the scope keys stay the whole persona's
        if scope == "all":
            rel_sql, groups = "SELECT data FROM relations WHERE persona=?", None
        elif scope == "core":
            groups = []
        else:
            groups = Persona.groups(scope)
            other = scope.split(":", 1)[1] if scope.startswith("with:") else (
                scope[len("self+"):] if scope.startswith("self+") else None)
            if other is not None:
                rel_sql += " OR (persona=? AND other=?)"
                rel_args += [persona_id, other]
            if scope != f"with:{other}" and links:
                found = db.execute("SELECT seq FROM relations WHERE persona=? AND other IS NOT NULL AND other IS NOT ? "
                                   "ORDER BY seq LIMIT 1", (persona_id, other)).fetchone()
                witness = None if found is None else str(found[0])
            if witness is not None:
                rel_sql += " OR seq=?"
                rel_args.append(int(witness))
        relations = [json.loads(r[0]) for r in db.execute(rel_sql + " ORDER BY seq", rel_args)]
        events: list[dict[str, Any]] = []
        if groups != []:
            sql, args = "SELECT data FROM events WHERE persona=?", [persona_id]
            if groups is not None:
                sql += f" AND grp IN ({','.join('?' * len(groups))})"
                args += groups
            if start is not None:
                sql += " AND at>=?"
                args.append(_ts(start))
            if end is not None:
                sql += " AND at<?"
                args.append(_ts(end))
            events = self._parsed(db.execute(sql.replace("SELECT data", "SELECT seq, data", 1) + " ORDER BY seq",
                                             args))
        with stored_records():  # checked when they were written
            return Persona.from_dict({**core, "relations": relations, "events": events})

    def _parsed(self, rows: Iterable[tuple[int, str]]) -> list[Event]:
        """The records of these rows, parsed once and kept (``_RECORDS`` at most, the least recently read go)."""
        out: list[Event] = []
        with self._lock, stored_records():
            kept = self._records
            for seq, data in rows:
                e = kept.get(seq)
                if e is None:
                    e = kept[seq] = Event.from_dict(json.loads(data))
                else:
                    kept.move_to_end(seq)
                out.append(e)
            while len(kept) > _RECORDS:
                kept.popitem(last=False)
        return out

    def scopes(self, persona_id: str) -> list[str]:
        """As ``Memory.scopes``: the scopes a persona's summaries are kept in."""
        self._core_of(persona_id)
        links = [r[0] for r in self._db.execute(
            "SELECT other FROM relations WHERE persona=? AND other IS NOT NULL ORDER BY other", (persona_id,))]
        if not links:
            return ["all"]
        return ["self", *[f"with:{x}" for x in links], *(["all"] if len(links) == 1 else [])]

    # -- writing ---------------------------------------------------------------------------------------------------
    def add(self, persona: Persona) -> Persona:
        """Add a persona with its relations and records; a relation may link only to personas already here."""
        with self._tx():
            if persona.id in self:
                raise ValueError(f"persona {persona.id!r} is already in this memory")
            for r in persona.relations:
                if r.persona is not None and r.persona not in self:
                    raise ValueError(f"persona {persona.id!r}: relation {r.id!r} links to {r.persona!r}, "
                                     f"not in this memory")
            self._check_interactions(persona, persona.events)
            links = len(persona.linked())
            self._db.execute("INSERT INTO personas (id, born, links, core) VALUES (?,?,?,?)",
                             (persona.id, _ts(persona.birth), links, _dump(_core(persona))))
            self._db.executemany("INSERT INTO relations (persona, id, other, data) VALUES (?,?,?,?)",
                                 [(persona.id, r.id, r.persona, _dump(r.to_dict())) for r in persona.relations])
            self._insert_events(persona, [(e, persona.group_of(e)) for e in persona.events], links)
            if self.index is not None:
                self.index.add(persona, persona.events)
        return persona

    def meet(self, a: str, b: str, *, at: When, role_a: str, role_b: str, closeness_a: float = 0.5,
             closeness_b: float = 0.5, text_a: str = "", text_b: str = "") -> tuple[Relation, Relation]:
        """As ``Memory.meet``: link two personas from ``at``, each side's relation under the other's id."""
        pa, pb = self._core_of(a)[1], self._core_of(b)[1]
        start = stamp(max(pa.moment(at), pb.moment(at)))
        ra = Relation(id=b, role=role_a, text=text_a, start=start, closeness=closeness_a, persona=b)
        rb = Relation(id=a, role=role_b, text=text_b, start=start, closeness=closeness_b, persona=a)
        with self._tx():
            for p, r in ((pa, ra), (pb, rb)):
                if r.persona == p.id:
                    raise ValueError(f"persona {p.id!r}: a relation links to the persona itself")
                if self._db.execute("SELECT 1 FROM relations WHERE persona=? AND id=?", (p.id, r.id)).fetchone():
                    raise ValueError(f"persona {p.id!r}: relation ids repeat")
                if self._db.execute("SELECT 1 FROM relations WHERE persona=? AND other=?",
                                    (p.id, r.persona)).fetchone():
                    raise ValueError(f"persona {p.id!r}: two relations link to the same persona")
                self._db.execute("INSERT INTO relations (persona, id, other, data) VALUES (?,?,?,?)",
                                 (p.id, r.id, r.persona, _dump(r.to_dict())))
                self._relink(p.id, +1)
        return ra, rb

    def change(self, persona_id: str, relation_id: str, *, at: When, closeness: float | None = None,
               role: str | None = None, note: str | None = None) -> Relation:
        """As ``Memory.change``: record that a relation changed at ``at``."""
        p = self._core_of(persona_id)[1]
        row = self._db.execute("SELECT data FROM relations WHERE persona=? AND id=?",
                               (persona_id, relation_id)).fetchone()
        if row is None:
            raise KeyError(f"persona {persona_id!r} has no relation {relation_id!r}")
        relation = Relation.from_dict(json.loads(row[0]))
        change: dict[str, Any] = {"at": stamp(p.moment(at))}
        if closeness is not None:
            change["closeness"] = closeness
        if role is not None:
            change["role"] = role
        if note is not None:
            change["note"] = note
        changed = dataclasses.replace(relation, history=list(relation.history) + [change])
        with self._tx():
            self._db.execute("UPDATE relations SET data=? WHERE persona=? AND id=?",
                             (_dump(changed.to_dict()), persona_id, relation_id))
        return changed

    def record(self, persona_id: str, event: Event | Mapping[str, Any]) -> Event:
        """As ``Memory.record``: add a record to a persona's timeline."""
        with self._tx():
            count = int(self._db.execute("SELECT count(*) FROM events WHERE persona=?", (persona_id,)).fetchone()[0])
            e = event if isinstance(event, Event) else Event.from_dict(event, f"e{count + 1}")
            p = self._fresh(persona_id, [e])
            self._check_interactions(p, [e])
            self._insert_events(p, [(e, p.group_of(e))], self._links(persona_id))
            if self.index is not None:
                self.index.add(p, [e])
        return e

    def interact(self, a: str, b: str, *, at: When, kind: str, text_a: str, text_b: str, interaction: str | None = None,
                 salience: float = 0.5, valence_a: float = 0.0, valence_b: float = 0.0, quote_a: str | None = None,
                 quote_b: str | None = None, source: str | None = None,
                 facts_a: Iterable[Mapping[str, Any]] = (), facts_b: Iterable[Mapping[str, Any]] = (),
                 preferences_a: Iterable[Mapping[str, Any]] = (),
                 preferences_b: Iterable[Mapping[str, Any]] = ()) -> tuple[Event, Event]:
        """As ``Memory.interact``: one interaction, recorded on both sides under one id."""
        with self._tx():
            rel_a, rel_b = self._link_row(a, b), self._link_row(b, a)
            if rel_a is None or rel_b is None:
                raise ValueError(f"{a!r} and {b!r} have not met: link them first (meet)")
            ca, cb = self._core_of(a)[1], self._core_of(b)[1]
            when = stamp(ca.moment(at))
            db = self._db
            if interaction is None:
                n = int(db.execute("SELECT n FROM counts WHERE name='interactions'").fetchone()[0]) + 1
                while (db.execute("SELECT 1 FROM interactions WHERE id=?", (f"i{n}",)).fetchone()
                       or db.execute("SELECT 1 FROM events WHERE persona IN (?,?) AND id=?",
                                     (a, b, f"i{n}")).fetchone()):
                    n += 1
                interaction = f"i{n}"
            elif db.execute("SELECT 1 FROM interactions WHERE id=?", (interaction,)).fetchone():
                raise ValueError(f"interaction {interaction!r} is already recorded")
            ea = Event(id=interaction, kind=kind, text=text_a, at=when, salience=salience, valence=valence_a,
                       quote=quote_a, people=[rel_a], interaction=interaction, source=source,
                       facts=[dict(f) for f in facts_a], preferences=[dict(x) for x in preferences_a])
            eb = Event(id=interaction, kind=kind, text=text_b, at=when, salience=salience, valence=valence_b,
                       quote=quote_b, people=[rel_b], interaction=interaction, source=source,
                       facts=[dict(f) for f in facts_b], preferences=[dict(x) for x in preferences_b])
            # what Persona checks of a new record, side by side; the interaction is new, so no one holds it yet
            for pid, core, e in ((a, ca, ea), (b, cb, eb)):
                if db.execute("SELECT 1 FROM events WHERE persona=? AND id=?", (pid, e.id)).fetchone():
                    raise ValueError(f"persona {pid!r}: event ids repeat")
                if e.begins < core.birth:
                    raise ValueError(f"persona {pid!r}: event {e.id!r} begins before the persona is born")
            self._insert_events(ca, [(ea, b)], self._links(a))
            self._insert_events(cb, [(eb, a)], self._links(b))
            if self.index is not None:
                self.index.add(ca, [ea], group=b)
                self.index.add(cb, [eb], group=a)
        return ea, eb

    def _link_row(self, persona_id: str, other: str) -> str | None:
        self._core_of(persona_id)
        row = self._db.execute("SELECT id FROM relations WHERE persona=? AND other=?", (persona_id, other)).fetchone()
        return None if row is None else str(row[0])

    def _fresh(self, persona_id: str, events: list[Event]) -> Persona:
        """The persona's core and relations with ``events``, checked as ``Persona`` checks its records; refuses an
        id it already has."""
        core, _ = self._core_of(persona_id)
        people = sorted({x for e in events for x in e.people})
        rows = self._db.execute(
            f"SELECT data FROM relations WHERE persona=? AND (other IS NULL OR id IN ({','.join('?' * len(people))})) "
            "ORDER BY seq", [persona_id, *people]).fetchall() if people else self._db.execute(
            "SELECT data FROM relations WHERE persona=? AND other IS NULL ORDER BY seq", (persona_id,)).fetchall()
        for e in events:
            if self._db.execute("SELECT 1 FROM events WHERE persona=? AND id=?", (persona_id, e.id)).fetchone():
                raise ValueError(f"persona {persona_id!r}: event ids repeat")
        return Persona.from_dict({**core, "relations": [json.loads(r[0]) for r in rows],
                                  "events": [e.to_dict() for e in events]})

    def _check_interactions(self, p: Persona, events: Iterable[Event]) -> None:
        """As ``Memory._check``: an interaction is recorded once per persona, and at one moment."""
        seen: dict[str, datetime] = {}
        for e in events:
            if not e.interaction:
                continue
            row = self._db.execute("SELECT at FROM interactions WHERE id=?", (e.interaction,)).fetchone()
            when = seen.get(e.interaction) or (parse_time(row[0]) if row else None)
            if e.interaction in seen or self._db.execute(
                    "SELECT 1 FROM events WHERE persona=? AND interaction=?", (p.id, e.interaction)).fetchone():
                raise ValueError(f"persona {p.id!r}: an interaction is recorded twice")
            if when is not None and when != e.begins:
                raise ValueError(f"interaction {e.interaction!r} is recorded at two different moments")
            seen[e.interaction] = e.begins

    def _insert_events(self, p: Persona, entries: list[tuple[Event, str]], links: int) -> None:
        """Write records, each with its group (``Persona.group_of``), and queue their days."""
        db = self._db
        rows, link_rows = [], []
        for e, grp in entries:
            rows.append((p.id, e.id, grp, _ts(e.begins), e.interaction, _dump(e.to_dict())))
            link_rows += [(other, p.id, e.id) for other in grp.split(",") if other]
            if e.interaction:
                if db.execute("INSERT OR IGNORE INTO interactions (id, at) VALUES (?,?)",
                              (e.interaction, _ts(e.begins))).rowcount:
                    db.execute("UPDATE counts SET n=n+1 WHERE name='interactions'")
        try:
            db.executemany("INSERT INTO events (persona, id, grp, at, interaction, data) VALUES (?,?,?,?,?,?)", rows)
        except sqlite3.IntegrityError:
            raise ValueError(f"persona {p.id!r}: event ids repeat") from None
        db.executemany("INSERT INTO event_links (other, persona, event) VALUES (?,?,?)", link_rows)
        self._queue(p, entries, _consolidated(links))

    # -- the queue of days to consolidate -----------------------------------------------------------------------
    def _queue(self, p: Persona, entries: list[tuple[Event, str]], scopes: tuple[bool, bool],
               only: str | None = None) -> None:
        """Queue the days of ``entries`` (records with their groups) in the scopes they are consolidated in:
        ``self`` and ``all`` as ``scopes`` says the persona consolidates them, and ``with:<id>``. ``only`` keeps one
        scope. A day queued already is due again from its own end, if that is earlier."""
        has_self, has_all = scopes
        rows: dict[tuple[str, str], str] = {}
        periods: list[Period] = []
        for e, grp in sorted(entries, key=lambda x: x[0].begins):
            targets = []
            if has_all:
                targets.append("all")
            if grp == "" and has_self:
                targets.append("self")
            elif grp and "," not in grp:
                targets.append(f"with:{grp}")
            if only is not None:
                targets = [x for x in targets if x == only]
            if not targets:
                continue
            if not (periods and periods[-1].holds(e.begins)):
                periods = chain(p, e.begins)
            day = periods[-1]
            for scope in targets:
                rows[(scope, _ts(day.start))] = _ts(day.end)
        self._db.executemany(_QUEUE, [(p.id, scope, day, due) for (scope, day), due in rows.items()])

    def _relink(self, persona_id: str, delta: int, gone: str | None = None) -> None:
        """A persona gained (``+1``) or lost (``-1``, ``gone``) a linked persona: its scopes follow (``scopes``)."""
        links = self._links(persona_id)
        before, after = _consolidated(links), _consolidated(links + delta)
        self._db.execute("UPDATE personas SET links=? WHERE id=?", (links + delta, persona_id))
        if gone is not None:
            self._db.execute("DELETE FROM pending WHERE persona=? AND scope=?", (persona_id, f"with:{gone}"))
        for i, scope in enumerate(("self", "all")):
            if before[i] and not after[i]:
                self._db.execute("DELETE FROM pending WHERE persona=? AND scope=?", (persona_id, scope))
            elif after[i] and not before[i]:
                p = self._scoped(persona_id, "all")
                self._queue(p, [(e, p.group_of(e)) for e in p.events], after, only=scope)

    def consolidate(self, until: When, *, summarizer: Summarizer | None = None, lang: str = "en",
                    personas: Iterable[str] | None = None) -> list[Summary]:
        """As ``Memory.consolidate``: write the summary of every queued period that has closed by ``until`` and has
        none yet, for each persona in each of its scopes. Each scope is read only across those periods."""
        moment = parse_time(until)
        chosen = list(personas or [])
        for pid in chosen:
            self._core_of(pid)
        sql, args = "SELECT id FROM personas WHERE born>?", [_ts(moment)]
        if chosen:
            sql += f" AND id IN ({','.join('?' * len(chosen))})"
            args += chosen
        unborn = self._db.execute(sql + " LIMIT 1", args).fetchone()
        if unborn is not None:
            raise ValueError(f"as of {until} persona {unborn[0]!r} is not born yet")
        summarizer = summarizer or Extractive()
        sql = "SELECT q.persona, q.scope, q.day FROM pending q JOIN personas p ON p.id = q.persona WHERE q.due<=?"
        args = [_ts(moment)]
        if chosen:
            sql += f" AND q.persona IN ({','.join('?' * len(chosen))})"
            args += chosen
        groups: dict[tuple[str, str], list[str]] = {}
        rank = {pid: i for i, pid in reversed(list(enumerate(chosen)))}  # as given; else in the order added
        for pid, scope, day in self._db.execute(sql + " ORDER BY p.seq", args).fetchall():
            groups.setdefault((pid, scope), []).append(day)
            rank.setdefault(pid, len(rank))
        written: list[Summary] = []
        for pid, scope in sorted(groups, key=lambda g: (rank[g[0]], _scope_order(g[1]))):
            core = self._core_of(pid)[1]
            chains = {day: chain(core, parse_time(day)) for day in groups[(pid, scope)]}
            due = {x.key: x for periods in chains.values() for x in periods if x.end <= moment}
            with self._tx():
                if due:
                    p = self._scoped(pid, scope, start=min(x.start for x in due.values()),
                                     end=max(x.end for x in due.values()))
                    timeline, key = Timeline(p, p.scope_key(scope)), p.scope_key(scope)
                    for period in sorted(due.values(), key=lambda x: (-LEVELS.index(x.level), x.start)):
                        # due while a record of the scope is in it (a record can have been forgotten since)
                        if timeline.between(period.start, period.end) and not self.summaries.versions(
                                pid, key, period.key):
                            written.append(_write(p, scope, period, period.end, summarizer, self.summaries,
                                                  reflection=False, lang=lang, max_chars=400, timeline=timeline))
                later = [(min((x.end for x in periods if x.end > moment), default=None), day)
                         for day, periods in chains.items()]
                self._db.executemany("UPDATE pending SET due=? WHERE persona=? AND scope=? AND day=?",
                                     [(_ts(nxt), pid, scope, day) for nxt, day in later if nxt is not None])
                self._db.executemany("DELETE FROM pending WHERE persona=? AND scope=? AND day=?",
                                     [(pid, scope, day) for nxt, day in later if nxt is None])
        return written

    def reflect(self, persona_id: str, at: When, *, period: Period | None = None, scope: str = "all",
                summarizer: Summarizer | None = None, lang: str = "en") -> Summary:
        """As ``Memory.reflect``: look back from ``at`` and keep the new summary beside the old ones."""
        moment = self._core_of(persona_id)[1].moment(at)
        p = self._scoped(persona_id, scope, end=moment)
        with self._tx():
            return reflect(p, self.summaries, at, period=period, summarizer=summarizer, scope=scope, lang=lang)

    # -- forgetting ------------------------------------------------------------------------------------------------
    def forget(self, persona_id: str) -> dict[str, int]:
        """As ``Memory.forget``: remove a persona and everything about it held elsewhere. Returns how many of each
        went."""
        db = self._db
        with self._tx():
            self._core_of(persona_id)
            mine = [r[0] for r in db.execute("SELECT id FROM events WHERE persona=?", (persona_id,))]
            interactions = [r[0] for r in db.execute(
                "SELECT DISTINCT interaction FROM events WHERE persona=? AND interaction IS NOT NULL", (persona_id,))]
            gone: dict[str, set[str]] = {}
            for q, event in db.execute("SELECT persona, event FROM event_links WHERE other=?", (persona_id,)):
                if q != persona_id:
                    gone.setdefault(q, set()).add(event)
            for chunk in _chunks(interactions):
                for q, event in db.execute(f"SELECT persona, id FROM events WHERE interaction IN "
                                           f"({','.join('?' * len(chunk))}) AND persona!=?", [*chunk, persona_id]):
                    gone.setdefault(q, set()).add(event)
            holders = [r[0] for r in db.execute("SELECT persona FROM relations WHERE other=?", (persona_id,))]
            counts = {"personas": 1, "relations": len(holders), "events": len(mine) + sum(map(len, gone.values())),
                      "summaries": 0}
            removed = self._summaries_covering(gone, losing=persona_id)
            removed += db.execute("DELETE FROM summaries WHERE persona=? OR scope IN (?, ?)",
                                  (persona_id, f"with:{persona_id}", f"self+{persona_id}")).rowcount
            counts["summaries"] = removed
            for q, ids in gone.items():
                self._delete_events(q, ids)
            self._delete_events(persona_id, set(mine))
            db.execute("DELETE FROM relations WHERE persona=? OR other=?", (persona_id, persona_id))
            db.execute("DELETE FROM pending WHERE persona=?", (persona_id,))
            db.execute("DELETE FROM personas WHERE id=?", (persona_id,))
            self._cores.pop(persona_id, None)
            for q in holders:
                self._relink(q, -1, gone=persona_id)
            if self.index is not None:
                self.index.forget(persona_id)
                for q, ids in gone.items():
                    self.index.forget(q, ids)
        return counts

    def forget_events(self, persona_id: str, event_ids: Iterable[str]) -> dict[str, int]:
        """As ``Memory.forget_events``: remove records of a persona, with the other side of each interaction among
        them and every summary covering any of them."""
        db = self._db
        ids = set(event_ids)
        with self._tx():
            self._core_of(persona_id)
            known = set()
            for chunk in _chunks(sorted(ids)):
                known |= {r[0] for r in db.execute(f"SELECT id FROM events WHERE persona=? AND id IN "
                                                   f"({','.join('?' * len(chunk))})", [persona_id, *chunk])}
            if ids - known:
                raise KeyError(f"persona {persona_id!r} has no record(s) {sorted(ids - known)}")
            interactions: list[str] = []
            for chunk in _chunks(sorted(ids)):
                interactions += [r[0] for r in db.execute(
                    f"SELECT interaction FROM events WHERE persona=? AND interaction IS NOT NULL AND id IN "
                    f"({','.join('?' * len(chunk))})", [persona_id, *chunk])]
            gone: dict[str, set[str]] = {persona_id: set(ids)} if ids else {}
            for chunk in _chunks(sorted(set(interactions))):
                for q, event in db.execute(f"SELECT persona, id FROM events WHERE interaction IN "
                                           f"({','.join('?' * len(chunk))})", chunk):
                    gone.setdefault(q, set()).add(event)
            n = self._summaries_covering(gone)
            for q, gids in gone.items():
                self._delete_events(q, gids)
            if self.index is not None:
                for q, gids in gone.items():
                    self.index.forget(q, gids)
        return {"events": sum(len(v) for v in gone.values()), "summaries": n}

    def _summaries_covering(self, gone: Mapping[str, set[str]], losing: str | None = None) -> int:
        """Remove every summary that covers a record about to go. A summary covers only records of its scope that
        began from its start up to when it was written, so only those are read."""
        db = self._db
        removed = 0
        for q, ids in gone.items():
            if not ids:
                continue
            rows = []
            for chunk in _chunks(sorted(ids)):
                rows += db.execute(f"SELECT grp, at FROM events WHERE persona=? AND id IN "
                                   f"({','.join('?' * len(chunk))})",
                                   [q, *chunk]).fetchall()
            if not rows:
                continue
            members = sorted({m for grp, _ in rows for m in grp.split(",") if m and "," not in grp})
            own = any(grp == "" for grp, _ in rows)  # a record of its own is in every self+<id> scope
            scopes = ["all", "self", *[f"with:{m}" for m in members], *([] if own else [f"self+{m}" for m in members])]
            first, last = min(at for _, at in rows), max(at for _, at in rows)
            found = db.execute(
                f"SELECT scope, key, written, data FROM summaries WHERE persona=? AND scope IN "
                f"({','.join('?' * len(scopes))}) AND start<=? AND written>?", [q, *scopes, last, first]).fetchall()
            if own:  # 'self+' up to 'self,' holds every scope that starts with 'self+', read through the index
                found += db.execute(
                    "SELECT scope, key, written, data FROM summaries WHERE persona=? AND scope>='self+' AND "
                    "scope<'self,' AND start<=? AND written>?", [q, last, first]).fetchall()
            doomed, again = [], {}
            core = self._core_of(q)[1]
            for scope, key, written, data in found:
                d = json.loads(data)
                if set(d.get("covers") or ()) & ids:
                    doomed.append((q, scope, key, written))
                    if d["level"] != "life" and self._consolidates(q, scope, losing):
                        day = chain(core, parse_time(d["start"]))[-1]  # its first day, whose chain holds it
                        again[(scope, _ts(day.start))] = _ts(day.end)
            db.executemany("DELETE FROM summaries WHERE persona=? AND scope=? AND key=? AND written=?", doomed)
            # a period whose summary went is due again, as in a Memory, while a record of its scope is left in it
            db.executemany(_QUEUE, [(q, scope, day, due) for (scope, day), due in again.items()])
            removed += len(doomed)
        return removed

    def _consolidates(self, persona_id: str, scope: str, losing: str | None) -> bool:
        """Whether a persona's summaries are consolidated in ``scope`` (``scopes``), counting ``losing`` as gone."""
        if losing is not None and scope in (f"with:{losing}", f"self+{losing}"):
            return False
        links = self._links(persona_id)
        if losing is not None and self._linked(persona_id, losing):
            links -= 1
        if scope == "all":
            return links <= 1
        if scope == "self":
            return links >= 1
        return scope.startswith("with:") and self._linked(persona_id, scope[len("with:"):])

    def _delete_events(self, persona_id: str, ids: set[str]) -> None:
        db = self._db
        for chunk in _chunks(sorted(ids)):
            marks = ",".join("?" * len(chunk))
            found = db.execute(f"SELECT id, grp, interaction FROM events WHERE persona=? AND id IN ({marks})",
                               [persona_id, *chunk]).fetchall()
            interactions = [i for _, _, i in found if i is not None]
            db.execute(f"DELETE FROM events WHERE persona=? AND id IN ({marks})", [persona_id, *chunk])
            # a record's links are the ids of its group, written with it and never changed: removed by their key
            db.executemany("DELETE FROM event_links WHERE other=? AND persona=? AND event=?",
                           [(other, persona_id, e) for e, grp, _ in found for other in grp.split(",") if other])
            for i in interactions:
                if not db.execute("SELECT 1 FROM events WHERE interaction=?", (i,)).fetchone():
                    if db.execute("DELETE FROM interactions WHERE id=?", (i,)).rowcount:
                        db.execute("UPDATE counts SET n=n-1 WHERE name='interactions'")

    def vacuum(self) -> None:
        """Rewrite the file without the pages freed by what was forgotten."""
        with self._lock:
            self._db.execute("VACUUM")

    # -- moving in and out -----------------------------------------------------------------------------------------
    @classmethod
    def from_memory(cls, memory: Memory, path: str | Path = ":memory:", **options: Any) -> "Store":
        """A store holding what ``memory`` holds (``path`` must be new or empty)."""
        store = cls(path, **options)
        store.load(memory.personas.values(), memory.summaries)
        return store

    def load(self, personas: Iterable[Persona], summaries: Iterable[Summary] = ()) -> None:
        """Bring in personas and summaries at once — links may point either way among them — into an empty store.
        They are checked as ``Memory`` checks them."""
        items = list(personas)
        checked = Memory(items, summaries)  # the same checks as a memory's, before anything is written
        if len(self):
            raise ValueError("load brings personas into an empty store; add them one by one here")
        with self._tx():
            for p in items:
                self._db.execute("INSERT INTO personas (id, born, links, core) VALUES (?,?,?,?)",
                                 (p.id, _ts(p.birth), len(p.linked()), _dump(_core(p))))
                self._db.executemany("INSERT INTO relations (persona, id, other, data) VALUES (?,?,?,?)",
                                     [(p.id, r.id, r.persona, _dump(r.to_dict())) for r in p.relations])
                self._insert_events(p, [(e, p.group_of(e)) for e in p.events], len(p.linked()))
            for s in checked.summaries:
                self.summaries.add(s)
            if self.index is not None:
                for p in items:
                    self.index.add(p, p.events)

    def to_memory(self) -> Memory:
        """Everything here, as a ``Memory``."""
        return Memory([self._scoped(pid, "all") for pid in self.ids()], list(self.summaries))

    def to_dict(self) -> dict[str, Any]:
        """The same file as ``Memory.to_dict`` (``pygmalion.memory/1``)."""
        return {"format": MEMORY_FORMAT, "personas": [self._scoped(pid, "all").to_dict() for pid in self.ids()],
                "summaries": [s.to_dict() for s in self.summaries]}

    def reindex(self) -> int:
        """Index every record in the host's search again (after the host lost its index, or a new one is used)."""
        if self.index is None:
            raise ValueError("this store has no retriever to index into")
        n = 0
        for pid in self.ids():
            p = self._scoped(pid, "all")
            n += self.index.add(p, p.events)
        return n


def _consolidated(links: int) -> tuple[bool, bool]:
    """Whether a persona with ``links`` linked personas consolidates the scopes ``self`` and ``all``."""
    return links >= 1, links <= 1


def _chunks(items: list[str], size: int = 500) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


__all__ = ["Store", "STORE_FORMAT"]
