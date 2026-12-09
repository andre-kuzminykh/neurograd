"""Typed business records over an ER schema, kept on two time axes.

Every record and every link has a **valid time** — when it holds in the world ("the invoice is overdue from
1 April") — and a **transaction time** — when the system knew it ("we learned it on 5 April"). Nothing is
updated in place: a change *supersedes* the versions it overlaps and records new ones, so both questions keep
an answer:

* ``get(id, at="2026-04-02")`` — what held on 2 April, as we know it now;
* ``get(id, at="2026-04-02", known="2026-04-03")`` — what we believed about 2 April on 3 April (the record a
  decision made on that day actually saw).

``put`` states a record's full state for a period, ``update`` changes some attributes for a period, ``end``
closes a record's validity (a contract ended, a person left), ``retract`` withdraws what was never true,
``confirm`` re-records unchanged values (a record past its freshness window becomes fresh again). Links work
the same way; for an ``N:1`` relation, linking a record to a new target ends its link to the old one from that
date, so "who worked in Sales on 1 March?" has one answer.

Values are checked against the schema before anything is written (types, enums, bounds, required attributes,
rules on the record's own values). What can only be seen across records — a missing required link, a broken
cardinality, payments above the invoice — is the **audit**'s.

The current state is **projected into the data graph**: each record valid now is a node (``rec:invoice:INV-7``)
with its facts as text, each link an edge, and a record whose name matches an entity found in documents is
linked to it — so GraphRAG over documents reaches typed records, and the other way round.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterable

from ..store import Store, loads
from ..util import clip, new_id
from .schema import Schema, days_between, instant, show

if TYPE_CHECKING:  # pragma: no cover
    from ..data.graph import DataGraph

TABLES = """
CREATE TABLE IF NOT EXISTS records (
    vid TEXT PRIMARY KEY, id TEXT, type TEXT, key TEXT, attrs TEXT, valid_from TEXT, valid_to TEXT,
    recorded TEXT, superseded TEXT, confirmed TEXT, source TEXT, run_id TEXT, actor TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS records_id ON records(id);
CREATE INDEX IF NOT EXISTS records_type ON records(type);
CREATE TABLE IF NOT EXISTS record_links (
    vid TEXT PRIMARY KEY, id TEXT, rel TEXT, src TEXT, dst TEXT, attrs TEXT, valid_from TEXT, valid_to TEXT,
    recorded TEXT, superseded TEXT, confirmed TEXT, source TEXT, run_id TEXT, actor TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS record_links_id ON record_links(id);
CREATE INDEX IF NOT EXISTS record_links_src ON record_links(src);
CREATE INDEX IF NOT EXISTS record_links_dst ON record_links(dst);
CREATE INDEX IF NOT EXISTS records_recorded ON records(recorded);
CREATE INDEX IF NOT EXISTS record_links_recorded ON record_links(recorded);
"""
_AS_OF = ("valid_from<=? AND (valid_to IS NULL OR valid_to>?) AND recorded<=? AND "
          "(superseded IS NULL OR superseded>?)")


class Records:
    def __init__(self, store: Store, schema: Schema | None = None, *, graph: "DataGraph | None" = None) -> None:
        self.store = store
        self.schema = schema
        self.graph = graph
        self.error = ""  # why the configured schema could not be loaded
        self.clock: Callable[[], str] = instant  # transaction time; an import of history may set its own
        store.db.executescript(TABLES)

    # -- the schema -------------------------------------------------------------------------------------------
    def need_schema(self) -> Schema:
        if self.schema is None:
            if self.error:
                raise ValueError(f"the ER schema could not be loaded: {self.error}")
            raise ValueError("no ER schema: set records.schema to a schema file, or to \"demo\" for the bundled one "
                             "(`neuronium records schema --use demo`)")
        return self.schema

    def ident(self, etype: str, attrs: dict[str, Any], given: str | None = None) -> tuple[str, str]:
        """(id, key) of a record: ``invoice:INV-7`` from the entity's key attribute, else the id given."""
        schema = self.need_schema()
        etype = schema.entity_name(etype)
        key_attr = schema.key_of(etype)
        if key_attr and attrs.get(key_attr) not in (None, ""):
            key = str(attrs[key_attr]).strip()
        elif given:
            key = given.split(":", 1)[1] if given.lower().startswith(etype.lower() + ":") else given
        elif key_attr:
            raise ValueError(f"a {etype} is named by its {key_attr}")
        else:
            key = new_id(etype.lower())
        return f"{etype.lower()}:{key}", key

    def resolve(self, ref: str) -> str:
        """A record id from ``invoice:INV-7`` or a bare key (``INV-7``) when it names one record."""
        ref = str(ref).strip()
        if self.store.one("SELECT 1 FROM records WHERE id=? LIMIT 1", [ref]):
            return ref
        rows = self.store.query("SELECT DISTINCT id FROM records WHERE key=? OR lower(id)=lower(?)", [ref, ref])
        if len(rows) == 1:
            return rows[0]["id"]
        if len(rows) > 1:
            raise ValueError(f"{ref!r} names {len(rows)} records: {', '.join(r['id'] for r in rows)}")
        raise KeyError(f"no record {ref!r}")

    # -- writing records ---------------------------------------------------------------------------------------
    def put(self, etype: str, attrs: dict[str, Any], *, id: str | None = None, valid_from: Any = None,
            valid_to: Any = None, source: str = "", run_id: str | None = None, actor: str | None = None,
            note: str = "") -> dict[str, Any]:
        """State a record's full state for [valid_from, valid_to) (from now, open-ended, by default)."""
        schema = self.need_schema()
        etype = schema.entity_name(etype)
        values, problems = schema.coerce(etype, attrs)
        problems += schema.missing(etype, values) + [why for _, why in schema.broken_rules(etype, values)]
        if problems:
            raise ValueError("; ".join(problems))
        rid, key = self.ident(etype, values, id)
        vf, vt = _period(valid_from, valid_to)
        meta = {"source": source, "run_id": run_id, "actor": actor, "note": note}
        self._write("records", rid, vf, vt, lambda _old: values, meta, base={"type": etype, "key": key})
        self._project(rid)
        return self.get(rid, at=vf) or {}

    def update(self, ref: str, changes: dict[str, Any], *, valid_from: Any = None, valid_to: Any = None,
               source: str = "", run_id: str | None = None, actor: str | None = None,
               note: str = "") -> dict[str, Any]:
        """Change some attributes for [valid_from, valid_to); the rest stay as each overlapped version had them."""
        schema = self.need_schema()
        rid = self.resolve(ref)
        etype = self._type(rid)
        values, problems = schema.coerce(etype, changes)
        key_attr = schema.key_of(etype)
        if key_attr and key_attr in values and str(values[key_attr]) != rid.split(":", 1)[1]:
            problems.append(f"{etype}.{key_attr} names the record; put a new record instead of renaming this one")
        if problems:
            raise ValueError("; ".join(problems))
        vf, vt = _period(valid_from, valid_to)

        def merged(old: dict[str, Any] | None) -> dict[str, Any]:
            new = {**(old or {}), **values}
            bad = schema.missing(etype, new) + [why for _, why in schema.broken_rules(etype, new)]
            if bad:
                raise ValueError("; ".join(bad))
            return new
        meta = {"source": source, "run_id": run_id, "actor": actor, "note": note}
        if not self._write("records", rid, vf, vt, merged, meta, patch=True):
            raise ValueError(f"{rid} holds at no time from {show(vf)} to {show(vt)}: nothing to change")
        self._project(rid)
        return self.get(rid, at=vf) or {}

    def end(self, ref: str, valid_to: Any = None, *, source: str = "", note: str = "") -> int:
        """The record stops holding at ``valid_to`` (now by default). Returns how many versions it cut."""
        rid = self.resolve(ref)
        vt = instant(valid_to)
        n = self._write("records", rid, vt, None, None, {"source": source, "note": note}, patch=True)
        if not n:
            raise ValueError(f"{rid} does not hold after {show(vt)}")
        self._project(rid)
        return n

    def retract(self, ref: str, *, note: str = "") -> int:
        """We learned it was never true: every version known now is superseded, and its links with it."""
        rid = self.resolve(ref)
        ts = self._now()
        n = 0
        with self._tx():
            for table, col in (("records", "id"), ("record_links", "src"), ("record_links", "dst")):
                why = f"retracted: {note}" if note else "retracted"
                cur = self.store.execute(  # the version's own note stays; the retraction is appended to it
                    f"UPDATE {table} SET superseded=?, note=CASE WHEN note IS NULL OR note='' THEN ? "
                    f"ELSE note || '; ' || ? END WHERE {col}=? AND superseded IS NULL", [ts, why, why, rid])
                n += cur.rowcount if table == "records" else 0
        self._project(rid)
        return n

    def confirm(self, ref: str, *, at: Any = None, source: str = "") -> dict[str, Any]:
        """Re-record the version that holds at ``at`` unchanged: someone checked it and it is still right."""
        rid = self.resolve(ref)
        v = self.get(rid, at=at)
        if v is None:
            raise ValueError(f"{rid} holds at no time {show(instant(at))}")
        ts = self._now()
        with self._tx():
            self.store.execute("UPDATE records SET superseded=? WHERE vid=?", [ts, v["vid"]])
            self._insert("records", {**v, "recorded": ts, "confirmed": ts, "source": source or v.get("source")})
        return self.get(rid, at=at) or {}

    # -- writing links ---------------------------------------------------------------------------------------------
    def link(self, rel: str, src: str, dst: str, *, valid_from: Any = None, valid_to: Any = None,
             attrs: dict[str, Any] | None = None, source: str = "", run_id: str | None = None,
             actor: str | None = None, note: str = "") -> dict[str, Any]:
        schema = self.need_schema()
        rel = schema.relation_name(rel)
        spec = schema.relations[rel]
        src, dst = self.resolve(src), self.resolve(dst)
        for end, rid in (("from", src), ("to", dst)):
            if self._type(rid) != spec[end]:
                raise ValueError(f"{rel} links a {spec['from']} to a {spec['to']}; {rid} is a {self._type(rid)}")
        vf, vt = _period(valid_from, valid_to)
        lid = f"{rel}:{src}>{dst}"
        meta = {"source": source, "run_id": run_id, "actor": actor, "note": note}
        card = spec.get("cardinality", "N:M")
        with self._tx():  # one target at a time: the old link ends where the new one starts
            others: list[str] = []
            if card in ("N:1", "1:1"):
                others += [r["id"] for r in self.store.query(
                    "SELECT DISTINCT id FROM record_links WHERE rel=? AND src=? AND dst<>? AND superseded IS NULL",
                    [rel, src, dst])]
            if card in ("1:N", "1:1"):
                others += [r["id"] for r in self.store.query(
                    "SELECT DISTINCT id FROM record_links WHERE rel=? AND dst=? AND src<>? AND superseded IS NULL",
                    [rel, dst, src])]
            for other in dict.fromkeys(others):
                self._write("record_links", other, vf, vt, None, {**meta, "note": f"replaced by {lid}"}, patch=True)
            self._write("record_links", lid, vf, vt, lambda _old: dict(attrs or {}), meta,
                        base={"rel": rel, "src": src, "dst": dst})
        self._project(src)
        self._project(dst)
        return next((x for x in self.links(src, rel=rel, at=vf) if x["dst"] == dst), {})

    def unlink(self, rel: str, src: str, dst: str, *, valid_to: Any = None, note: str = "") -> int:
        rel = self.need_schema().relation_name(rel)
        lid = f"{rel}:{self.resolve(src)}>{self.resolve(dst)}"
        n = self._write("record_links", lid, instant(valid_to), None, None, {"note": note}, patch=True)
        if not n:
            raise ValueError(f"no {rel} link from {src} to {dst} holds after {show(instant(valid_to))}")
        self._project(self.resolve(src))
        self._project(self.resolve(dst))
        return n

    # -- the bi-temporal write -------------------------------------------------------------------------------------
    def _write(self, table: str, ident: str, vf: str, vt: str | None,
               values: Callable[[dict[str, Any] | None], dict[str, Any]] | None, meta: dict[str, Any], *,
               base: dict[str, Any] | None = None, patch: bool = False) -> int:
        """Make ``values`` hold over [vf, vt) for ``ident``, as known from now. Every current version that
        overlaps the period is superseded; its parts outside the period are recorded again unchanged.

        ``patch``: the overlapped part of each version gets ``values(its attributes)`` (no version → nothing
        written); ``values=None`` cuts the period out. Otherwise the period gets ``values(None)`` once.
        Returns how many versions were overlapped."""
        ts = self._now()
        with self._tx():
            over = [v for v in self._current(table, ident) if _overlaps(v, vf, vt)]
            if patch and not over:
                return 0
            rows: list[dict[str, Any]] = []
            for v in over:
                if v["valid_from"] < vf:
                    rows.append({**v, "valid_to": vf})
                if vt is not None and (v["valid_to"] is None or v["valid_to"] > vt):
                    rows.append({**v, "valid_from": vt})
                if patch and values is not None:
                    lo = max(v["valid_from"], vf)
                    hi = vt if v["valid_to"] is None else (v["valid_to"] if vt is None else min(v["valid_to"], vt))
                    rows.append({**v, **{k: val for k, val in meta.items() if val}, "attrs": values(v["attrs"]),
                                 "valid_from": lo, "valid_to": hi, "confirmed": ts})
            if not patch and values is not None:
                rows.append({**(base or {}), **meta, "id": ident, "attrs": values(None), "valid_from": vf,
                             "valid_to": vt, "confirmed": ts})
            for v in over:
                self.store.execute(f"UPDATE {table} SET superseded=? WHERE vid=?", [ts, v["vid"]])
            for row in rows:
                if row["valid_to"] is not None and row["valid_to"] <= row["valid_from"]:
                    continue
                self._insert(table, {**row, "recorded": ts})
        return len(over)

    def _now(self) -> str:
        """The transaction time of a write: the clock, never earlier than what is already recorded (the
        transaction axis only moves forward, so "as known on" stays answerable)."""
        ts = self.clock()
        last = self.store.one("SELECT MAX(r) AS r FROM (SELECT MAX(recorded) AS r FROM records UNION ALL "
                              "SELECT MAX(recorded) FROM record_links)")
        if last and last["r"] and ts < last["r"]:
            if self.clock is not instant:
                raise ValueError(f"transaction time cannot go back: {show(ts)} is before {show(last['r'])}")
            ts = last["r"]
        return ts

    def _tx(self) -> Any:
        """A transaction, unless one is already open (writes nest: a link ends the links it replaces)."""
        return _Nested() if self.store.db.in_transaction else self.store.transaction()

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        cols = (["type", "key"] if table == "records" else ["rel", "src", "dst"])
        data = {"vid": new_id("rv"), "id": row["id"], **{c: row.get(c) for c in cols}, "attrs": row.get("attrs") or {},
                "valid_from": row["valid_from"], "valid_to": row.get("valid_to"), "recorded": row["recorded"],
                "superseded": None, "confirmed": row.get("confirmed") or row["recorded"],
                "source": row.get("source") or "", "run_id": row.get("run_id"), "actor": row.get("actor"),
                "note": row.get("note") or ""}
        self.store.insert(table, data)

    def _current(self, table: str, ident: str) -> list[dict[str, Any]]:
        rows = self.store.query(f"SELECT * FROM {table} WHERE id=? AND superseded IS NULL ORDER BY valid_from",
                                [ident])
        return [_decode(r) for r in rows]

    def _type(self, rid: str) -> str:
        row = self.store.one("SELECT type FROM records WHERE id=? LIMIT 1", [rid])
        if not row:
            raise KeyError(f"no record {rid!r}")
        return row["type"]

    # -- reading ---------------------------------------------------------------------------------------------------
    def get(self, ref: str, *, at: Any = None, known: Any = None) -> dict[str, Any] | None:
        """The version that holds at ``at`` as known at ``known`` (both now by default)."""
        try:
            rid = self.resolve(ref)
        except KeyError:
            return None
        a, k = instant(at), instant(known)
        row = self.store.one(f"SELECT * FROM records WHERE id=? AND {_AS_OF} ORDER BY recorded DESC LIMIT 1",
                             [rid, a, a, k, k])
        return _decode(row) if row else None

    def find(self, etype: str | None = None, *, where: dict[str, Any] | None = None, at: Any = None,
             known: Any = None, limit: int = 200) -> list[dict[str, Any]]:
        """Records that hold at ``at`` as known at ``known``, of a type, whose attributes equal ``where``."""
        a, k = instant(at), instant(known)
        sql, params = f"SELECT * FROM records WHERE {_AS_OF}", [a, a, k, k]
        wanted: dict[str, Any] = {}
        if etype:
            etype = self.need_schema().entity_name(etype)
            sql, params = sql + " AND type=?", params + [etype]
            if where:
                wanted, problems = self.need_schema().coerce(etype, where)
                if problems:
                    raise ValueError("; ".join(problems))
        elif where:
            wanted = dict(where)
        rows = [_decode(r) for r in self.store.query(sql + " ORDER BY type, key", params)]
        if wanted:
            rows = [r for r in rows if all(str(r["attrs"].get(f)) == str(v) for f, v in wanted.items())]
        return rows[:limit]

    def history(self, ref: str) -> list[dict[str, Any]]:
        """Every version ever recorded, in the order it was learned, superseded ones included."""
        rid = self.resolve(ref)
        return [_decode(r) for r in self.store.query(
            "SELECT * FROM records WHERE id=? ORDER BY recorded, valid_from, rowid", [rid])]

    def links(self, ref: str | None = None, *, rel: str | None = None, at: Any = None, known: Any = None,
              direction: str = "both") -> list[dict[str, Any]]:
        a, k = instant(at), instant(known)
        sql, params = f"SELECT * FROM record_links WHERE {_AS_OF}", [a, a, k, k]
        if rel:
            sql, params = sql + " AND rel=?", params + [self.need_schema().relation_name(rel)]
        if ref:
            rid = self.resolve(ref)
            if direction == "out":
                sql, params = sql + " AND src=?", params + [rid]
            elif direction == "in":
                sql, params = sql + " AND dst=?", params + [rid]
            else:
                sql, params = sql + " AND (src=? OR dst=?)", params + [rid, rid]
        return [_decode(r) for r in self.store.query(sql + " ORDER BY rel, src, dst", params)]

    def link_history(self, rel: str, src: str, dst: str) -> list[dict[str, Any]]:
        lid = f"{self.need_schema().relation_name(rel)}:{self.resolve(src)}>{self.resolve(dst)}"
        return [_decode(r) for r in self.store.query(
            "SELECT * FROM record_links WHERE id=? ORDER BY recorded, valid_from, rowid", [lid])]

    def version(self, vid: str) -> dict[str, Any] | None:
        """One stored version by its own id, superseded or not."""
        row = self.store.one("SELECT * FROM records WHERE vid=?", [vid])
        return _decode(row) if row else None

    def changed_since(self, version: dict[str, Any]) -> str | None:
        """When a version that was believed was superseded later (None if it still stands)."""
        row = self.store.one("SELECT superseded FROM records WHERE vid=?", [version["vid"]])
        return (row or {}).get("superseded")

    def stale(self, version: dict[str, Any], at: Any = None) -> str | None:
        """Why a version should not be relied on at ``at`` without checking it again (None if it is fresh)."""
        days = self.need_schema().fresh_days(version["type"])
        if days is None:
            return None
        age = days_between(version["confirmed"], instant(at))
        if age > days:
            return (f"{version['id']} was last confirmed {show(version['confirmed'])}, {age:.0f} days before "
                    f"{show(instant(at))}; {version['type']} records stay current for {days:.0f} days")
        return None

    def stats(self) -> dict[str, Any]:
        now = instant()
        by_type = {r["type"]: r["n"] for r in self.store.query(
            f"SELECT type, COUNT(DISTINCT id) AS n FROM records WHERE {_AS_OF} GROUP BY type", [now, now, now, now])}
        by_rel = {r["rel"]: r["n"] for r in self.store.query(
            f"SELECT rel, COUNT(*) AS n FROM record_links WHERE {_AS_OF} GROUP BY rel", [now, now, now, now])}
        versions = (self.store.one("SELECT COUNT(*) AS n FROM records") or {}).get("n", 0)
        return {"schema": self.schema.id if self.schema else None, "records": sum(by_type.values()),
                "by_type": by_type, "links": sum(by_rel.values()), "by_relation": by_rel, "versions": versions}

    # -- the audit ---------------------------------------------------------------------------------------------------
    def audit(self, *, at: Any = None, known: Any = None) -> list[dict[str, Any]]:
        """What the schema says is wrong with the records that hold at ``at``: each problem with its check id."""
        schema = self.need_schema()
        a, k = instant(at), instant(known)
        recs = {r["id"]: r for r in self.find(at=a, known=k, limit=1_000_000)}
        links = self.links(at=a, known=k)
        out: list[dict[str, Any]] = []
        for r in recs.values():
            _, problems = schema.coerce(r["type"], r["attrs"])
            for p in problems:
                kind = "enum" if "is not one of" in p else "range" if " is above " in p or " is below " in p else "type"
                out.append({"check": f"{kind}:{p.split(':', 1)[0]}", "record": r["id"], "detail": p})
            for p in schema.missing(r["type"], r["attrs"]):
                out.append({"check": f"required:{p.split(':', 1)[0]}", "record": r["id"], "detail": p})
            for check, why in schema.broken_rules(r["type"], r["attrs"]):
                out.append({"check": check, "record": r["id"], "detail": why})
        out_by: dict[tuple[str, str], list[dict[str, Any]]] = {}
        in_by: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for ln in links:
            out_by.setdefault((ln["rel"], ln["src"]), []).append(ln)
            in_by.setdefault((ln["rel"], ln["dst"]), []).append(ln)
            for end in ("src", "dst"):
                if ln[end] not in recs:
                    out.append({"check": f"link-ref:{ln['rel']}", "record": ln[end],
                                "detail": f"{ln['rel']} {ln['src']} → {ln['dst']} holds but {ln[end]} does not"})
        for rel, spec in schema.relations.items():
            card = spec.get("cardinality", "N:M")
            for r in recs.values():
                if r["type"] == spec["from"]:
                    mine = out_by.get((rel, r["id"]), [])
                    if spec.get("required") and not mine:
                        out.append({"check": f"link-required:{rel}", "record": r["id"],
                                    "detail": f"{r['id']} has no {rel} link to a {spec['to']}"})
                    if card in ("N:1", "1:1") and len(mine) > 1:
                        out.append({"check": f"cardinality:{rel}", "record": r["id"],
                                    "detail": f"{r['id']} has {len(mine)} {rel} links; {rel} is {card}"})
                if r["type"] == spec["to"] and card in ("1:N", "1:1"):
                    theirs = in_by.get((rel, r["id"]), [])
                    if len(theirs) > 1:
                        out.append({"check": f"cardinality:{rel}", "record": r["id"],
                                    "detail": f"{r['id']} is the target of {len(theirs)} {rel} links; {rel} is {card}"})
        for etype, spec in schema.entities.items():
            for rule in spec.get("rules") or []:
                if rule["kind"] != "total":
                    continue
                for r in (x for x in recs.values() if x["type"] == etype):
                    limit = r["attrs"].get(rule["max"])
                    parts = [recs[ln["src"]]["attrs"].get(rule["sum"]) for ln in in_by.get((rule["via"], r["id"]), [])
                             if ln["src"] in recs]
                    total = sum(float(p) for p in parts if p is not None)
                    if limit is not None and total > float(limit) + 1e-9:
                        out.append({"check": f"total:{etype}.{rule['via']}", "record": r["id"],
                                    "detail": f"the {rule['sum']} linked by {rule['via']} is {total:g}, above "
                                              f"{r['id']}'s {rule['max']} {float(limit):g}"})
        return out

    # -- the projection into the data graph ---------------------------------------------------------------------------
    def line(self, r: dict[str, Any], *, times: bool = True) -> str:
        """One record as a line of facts."""
        schema = self.schema
        attrs = r["attrs"]
        key_attr = schema.key_of(r["type"]) if schema else None
        facts = "; ".join(f"{a} {_fmt(v)}" for a, v in attrs.items() if a != key_attr)
        text = f"{r['type']} {r['key']}" + (f": {facts}" if facts else "")
        if times:
            text += (f" (holds {show(r['valid_from'])} – {show(r['valid_to'])}; recorded {show(r['recorded'])}"
                     + (f"; confirmed {show(r['confirmed'])}" if r.get("confirmed") != r["recorded"] else "") + ")")
        return text

    def _project(self, rid: str) -> None:
        if self.graph is None:
            return
        from ..data.graph import norm

        key = f"rec:{rid}"
        r = self.get(rid)
        if r is None:
            self.graph.remove(key)
            return
        name = _display(r, self.schema)
        nid = self.graph.upsert(r["type"].lower(), name, key=key, text=self.line(r, times=False),
                                attrs={"record": rid, "etype": r["type"], **{k: v for k, v in r["attrs"].items()}},
                                source="records")
        self.store.execute("DELETE FROM kg_edges WHERE src=? AND attrs LIKE '%\"record_link\"%'", [nid])
        for ln in self.links(rid, direction="out"):
            other = self.graph.by_key(f"rec:{ln['dst']}")
            if other is not None:
                self.graph.link(nid, other["id"], ln["rel"].lower(), attrs={"record_link": ln["id"]})
        for ln in self.links(rid, direction="in"):
            other = self.graph.by_key(f"rec:{ln['src']}")
            if other is not None:
                self.graph.link(other["id"], nid, ln["rel"].lower(), attrs={"record_link": ln["id"]})
        entity = self.graph.by_key(f"ent:{norm(name)}")
        if entity is not None and entity["id"] != nid:
            self.graph.link(nid, entity["id"], "about")
        self.graph.flush()

    def load(self, lines: Iterable[dict[str, Any]]) -> dict[str, int]:
        """Apply operations in order: ``{"op": "put"|"update"|"end"|"retract"|"confirm"|"link"|"unlink", …}``.
        A line may carry ``recorded`` — when the fact was learned — to load another system's history; it may
        not go back in time."""
        done: dict[str, int] = {}
        for n, line in enumerate(lines, 1):
            op = str(line.get("op") or ("link" if line.get("rel") else "put"))
            previous = self.clock
            if line.get("recorded"):
                fixed = instant(line["recorded"])
                self.clock = lambda fixed=fixed: fixed
            try:
                meta = {k: line[k] for k in ("source", "note") if line.get(k)}
                if op == "put":
                    self.put(line["type"], line.get("attrs") or {}, id=line.get("id"),
                             valid_from=line.get("valid_from"), valid_to=line.get("valid_to"), **meta)
                elif op == "update":
                    self.update(line["id"], line.get("changes") or line.get("attrs") or {},
                                valid_from=line.get("valid_from"), valid_to=line.get("valid_to"), **meta)
                elif op == "end":
                    self.end(line["id"], line.get("valid_to"), **meta)
                elif op == "retract":
                    self.retract(line["id"], note=str(line.get("note") or ""))
                elif op == "confirm":
                    self.confirm(line["id"], at=line.get("at"), source=str(line.get("source") or ""))
                elif op == "link":
                    self.link(line["rel"], line["src"], line["dst"], valid_from=line.get("valid_from"),
                              valid_to=line.get("valid_to"), attrs=line.get("attrs"), **meta)
                elif op == "unlink":
                    self.unlink(line["rel"], line["src"], line["dst"], valid_to=line.get("valid_to"),
                                note=str(line.get("note") or ""))
                else:
                    raise ValueError(f"unknown op {op!r}")
            except (KeyError, ValueError) as exc:
                raise ValueError(f"line {n} ({op}): {exc.args[0] if exc.args else exc}") from exc
            finally:
                self.clock = previous
            done[op] = done.get(op, 0) + 1
        return done

    def project_all(self) -> int:
        """Re-project every record (after a schema change, or into a fresh graph)."""
        ids = [r["id"] for r in self.store.query("SELECT DISTINCT id FROM records")]
        for rid in ids:
            self._project(rid)
        return len(ids)


class _Nested:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


def _period(valid_from: Any, valid_to: Any) -> tuple[str, str | None]:
    vf = instant(valid_from)
    vt = instant(valid_to) if valid_to not in (None, "") else None
    if vt is not None and vt <= vf:
        raise ValueError(f"valid_to {show(vt)} is not after valid_from {show(vf)}")
    return vf, vt


def _overlaps(v: dict[str, Any], vf: str, vt: str | None) -> bool:
    return (v["valid_to"] is None or v["valid_to"] > vf) and (vt is None or v["valid_from"] < vt)


def _decode(row: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(row or {})
    out["attrs"] = loads(out.get("attrs"), {}) or {}
    return out


def _fmt(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return clip(str(value), 200)


def _display(r: dict[str, Any], schema: Schema | None) -> str:
    """A record's name for people: its name attribute when it has one, else its key."""
    attrs = r["attrs"]
    for field in ("name", "title", "summary"):
        if attrs.get(field):
            return str(attrs[field]) if field == "name" else f"{r['key']} {clip(str(attrs[field]), 60)}"
    return f"{r['type'].title()} {r['key']}"


def ids(rows: Iterable[dict[str, Any]]) -> list[str]:
    return [r["id"] for r in rows]
