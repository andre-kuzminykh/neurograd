"""The decision journal: every decision a person (or the system on their behalf) makes about a result.

Accepting, rejecting, editing, redoing, approving and rolling back all write one append-only entry in the
``neurograd.journal/1`` format (``contracts/journal-1.schema.json``): who decided, what about, why, by which
checklist and among which candidates. Nothing deletes an entry, and nothing edits one but a person's own request to be
forgotten (``forget``): their words go out of it, the decision stays. A later decision on the same target
*supersedes* the earlier one by naming it, so the history stays whole and the effective verdict is the last.

The journal is the one format every framework of the Neurograd family reads: Syntropy compiles adaptations
from it, Neuronium's own learner and statistics count from it, and Pygmalion's personas are to be calibrated
against it (not yet: their weights are chosen, not fitted).
In a company's ER model an entry is a DECISION; its candidates are the DECISION's options, its checklist items
the criteria, its actor the ACTOR, its evidence the source fragments.

Every entry says where its judgement came from (``origin``): ``human``, ``agent`` or ``simulated``. A learner
must not train on ``simulated`` entries unless that use is switched on and labelled: synthetic data does not
train synthetic.
"""
from __future__ import annotations

import contextlib
import json
from contextvars import ContextVar
from typing import IO, Any, Iterable, Iterator

from .contracts import JOURNAL, schema, validate
from .store import Store, loads
from .util import clip, new_id, now

VERDICTS = ("accept", "reject", "edit", "rate")
ORIGIN_OF = {"person": "human", "agent": "agent", "system": "agent", "plugin": "simulated"}
_ACTING: ContextVar[str] = ContextVar("neuronium_acting", default="")  # who acts in this thread, when it is said


@contextlib.contextmanager
def acting(person: str) -> Iterator[None]:
    """While it lasts, what is written in this thread without an actor of its own is the decision of ``person`` (an opaque
    id): several people may use one workspace, each through a token or a messenger of their own (NG-1318)."""
    token = _ACTING.set(str(person or ""))
    try:
        yield
    finally:
        _ACTING.reset(token)


def _enum(path: list[str]) -> tuple[str, ...]:
    node: Any = schema(JOURNAL)
    for key in path:
        node = node["properties"][key]
    return tuple(node["enum"])


ACTIONS = _enum(["action"])
TARGETS = _enum(["target", "kind"])
LEVELS = _enum(["scope", "level"])


class Journal:
    """The journal over the workspace store. ``actor`` and ``scope`` are the defaults for entries written
    without their own: the workspace's person (an opaque id from ``identity`` in the config)."""

    def __init__(self, store: Store, *, actor: dict[str, Any] | None = None,
                 scope: dict[str, Any] | None = None) -> None:
        self.store = store
        self._actor = actor or {"kind": "person", "id": "local"}
        self._scope = scope or {"level": "personal", "id": self._actor.get("id", "local")}

    @property
    def actor(self) -> dict[str, Any]:
        """Who decides, unless an entry says: whoever is ``acting`` in this thread, else the workspace's person."""
        who = _ACTING.get()
        return {"kind": "person", "id": who} if who else self._actor

    @property
    def scope(self) -> dict[str, Any]:
        who = _ACTING.get()
        return {**self._scope, "id": who} if who and self._scope.get("level") == "personal" else self._scope

    # -- writing ------------------------------------------------------------------------------------------
    def write(self, action: str, target_kind: str, target_id: str | None = None, *, version: Any = None,
              actor: dict[str, Any] | None = None, origin: str | None = None,
              scope: dict[str, Any] | None = None, run_id: str | None = None, task: str | None = None,
              task_type: str | None = None, output: Any = None, correction: str | None = None,
              reason: str | None = None, rating: float | None = None, checklist: dict[str, Any] | None = None,
              candidates: list[dict[str, Any]] | None = None, supersedes: str | None = None,
              data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append one entry; it is validated against ``journal/1`` first and never changed afterwards."""
        who = dict(actor or self.actor)
        entry: dict[str, Any] = {
            "format": JOURNAL, "id": new_id("jr"), "ts": now(), "actor": who,
            "origin": origin or ORIGIN_OF.get(str(who.get("kind")), "agent"),
            "scope": dict(scope or self.scope), "action": action,
            "target": {"kind": target_kind, "id": str(target_id) if target_id is not None else None,
                       "version": version},
            "run_id": run_id, "task": clip(task, 2000) if task else task, "task_type": task_type,
            "output": clip(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str),
                           12000) if output is not None else None,
            "correction": correction or None, "reason": reason or None,
            "rating": None if rating is None else round(float(rating), 4),
            "checklist": checklist, "candidates": list(candidates or []), "supersedes": supersedes,
            "data": dict(data or {}),
        }
        if entry["target"]["id"] is None:
            del entry["target"]["id"]
        problems = validate(entry, JOURNAL)
        if problems:
            raise ValueError("not a valid journal entry: " + "; ".join(problems[:5]))
        self.store.insert("journal", {
            "id": entry["id"], "ts": entry["ts"], "actor_kind": who.get("kind"), "actor_id": who.get("id"),
            "origin": entry["origin"], "scope": entry["scope"]["level"], "scope_id": entry["scope"].get("id"),
            "action": action, "target_kind": target_kind, "target_id": entry["target"].get("id"),
            "target_version": None if version is None else str(version), "run_id": run_id,
            "supersedes": supersedes, "entry": entry})
        return entry

    def verdict(self, action: str, run_id: str, **kw: Any) -> dict[str, Any]:
        """A verdict on a run (accept / reject / edit / rate). It supersedes the same actor's last verdict on
        that run: a person who changes their mind does not count twice."""
        if action not in VERDICTS:
            raise ValueError(f"{action!r} is not a verdict; use one of {', '.join(VERDICTS)}")
        who = kw.get("actor") or self.actor
        last = self.latest(run_id=run_id, actions=VERDICTS, actor_id=who.get("id"))
        kw.setdefault("supersedes", last["id"] if last else None)
        return self.write(action, "run", run_id, run_id=run_id, **kw)

    def revoke(self, entry_id: str, reason: str, *, actor: dict[str, Any] | None = None) -> dict[str, Any]:
        """Withdraw an entry without deleting it: a ``revoke`` entry that supersedes it."""
        old = self.get(entry_id)
        if old is None:
            raise KeyError(f"no journal entry {entry_id!r}")
        t = old["target"]
        return self.write("revoke", t["kind"], t.get("id"), version=t.get("version"), actor=actor,
                          scope=old.get("scope"), run_id=old.get("run_id"), reason=reason, supersedes=entry_id)

    def forget(self, actor_id: str, run_ids: Iterable[str] = ()) -> int:
        """A person asked to be forgotten (NG-1345): the words of the entries they made, and of those about their runs,
        go; what was decided, by which opaque id, about what and when, stays. Returns how many entries it changed."""
        rows = {r["id"]: r for r in self.store.query(
            "SELECT id, entry FROM journal WHERE actor_kind='person' AND actor_id=?", [actor_id])}
        for run_id in run_ids:
            rows.update({r["id"]: r for r in self.store.query("SELECT id, entry FROM journal WHERE run_id=?", [run_id])})
        n = 0
        for row in rows.values():
            entry = loads(row["entry"], {}) or {}
            kept = {**entry, "task": None, "output": None, "correction": None, "reason": None, "checklist": None,
                    "candidates": [], "data": {k: v for k, v in (entry.get("data") or {}).items()
                                               if isinstance(v, (int, float, bool))}}
            if kept != entry:
                self.store.update("journal", {"id": row["id"]}, {"entry": kept})
                n += 1
        return n

    # -- reading ------------------------------------------------------------------------------------------
    def get(self, entry_id: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT entry FROM journal WHERE id=?", [entry_id])
        return loads(row["entry"]) if row else None

    def query(self, *, run_id: str | None = None, actions: Iterable[str] | None = None,
              target_kind: str | None = None, target_id: str | None = None, origin: str | Iterable[str] | None = None,
              scope: str | None = None, scope_id: str | None = None, actor_id: str | None = None,
              since: str | None = None, until: str | None = None, effective: bool = False,
              limit: int | None = None) -> list[dict[str, Any]]:
        """Entries oldest first: all that match, or the newest ``limit`` of them. ``effective`` drops entries a
        later entry superseded, and revocations."""
        where, params = [], []
        for col, value in (("run_id", run_id), ("target_kind", target_kind), ("target_id", target_id),
                           ("scope", scope), ("scope_id", scope_id), ("actor_id", actor_id)):
            if value is not None:
                where.append(f"{col}=?")
                params.append(value)
        for col, values in (("action", actions), ("origin", origin)):
            if values is not None:
                vals = [values] if isinstance(values, str) else list(values)
                where.append(f"{col} IN ({','.join('?' for _ in vals)})")
                params.extend(vals)
        if since:
            where.append("ts>=?")
            params.append(since)
        if until:
            where.append("ts<=?")
            params.append(until)
        sql = "SELECT entry FROM journal" + (" WHERE " + " AND ".join(where) if where else "")
        if limit is None:
            found = self.store.query(sql + " ORDER BY rowid", params)
        else:  # the newest ``limit``, read newest first and turned back to oldest first
            found = self.store.query(sql + " ORDER BY rowid DESC LIMIT ?", params + [max(0, int(limit))])[::-1]
        rows = [loads(r["entry"]) for r in found]
        if effective:
            gone = self.superseded()
            rows = [r for r in rows if r["id"] not in gone and r["action"] != "revoke"]
        return rows

    def latest(self, *, run_id: str | None = None, actions: Iterable[str] = VERDICTS,
               actor_id: str | None = None) -> dict[str, Any] | None:
        """The last effective entry of these actions (a person's current verdict on a run)."""
        rows = self.query(run_id=run_id, actions=actions, actor_id=actor_id, effective=True)
        return rows[-1] if rows else None

    def superseded(self) -> set[str]:
        return {r["supersedes"] for r in self.store.query("SELECT supersedes FROM journal WHERE supersedes IS NOT NULL")}

    def export(self, fh: IO[str], **filters: Any) -> int:
        """Write entries as JSON lines (the contract's exchange form); returns how many."""
        n = 0
        for entry in self.query(**filters):
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            n += 1
        return n

    def stats(self) -> dict[str, Any]:
        by_action = {r["action"]: r["n"] for r in self.store.query(
            "SELECT action, COUNT(*) AS n FROM journal GROUP BY action ORDER BY action")}
        by_origin = {r["origin"]: r["n"] for r in self.store.query(
            "SELECT origin, COUNT(*) AS n FROM journal GROUP BY origin ORDER BY origin")}
        return {"entries": sum(by_action.values()), "by_action": by_action, "by_origin": by_origin,
                "superseded": len(self.superseded())}
