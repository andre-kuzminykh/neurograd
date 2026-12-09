"""Alarms from schema-derived checks, settled by people, so that every check's false-alarm rate is known.

A check derived from an ER schema is a hypothesis about the data, not a fact: a payment split in two, a status
written in a negation ("not paid yet") or a rule the business bends make it fire on what is right. Measured on
real answers, curated ontology checks were barely more precise than random flags, and an agent told to fix what
they flagged made correct answers worse (What does an ontology catch?, arXiv:2610.37809). So:

* every firing is stored as an **alarm** with its check id, the record and the run it is about;
* a person **settles** it: ``confirmed`` (the check was right) or ``dismissed`` (a false alarm) — explicitly, or
  through their verdict on the run: accepting a result its answer checks flagged dismisses those alarms,
  rejecting or editing it confirms them;
* each check's **precision** gets a Wilson interval and a label: ``trusted`` (the lower bound clears the
  bar), ``noisy`` (the upper bound is below it), ``unproven`` or ``untested``. A noisy answer check no longer
  blocks a result: its checklist item becomes a *want* — advice, not a verdict.
"""
from __future__ import annotations

from typing import Any

from ..stats import trust, wilson
from ..store import Store
from ..util import clip, new_id, now

STATUSES = ("open", "confirmed", "dismissed")
LABELS = {"proven": "trusted", "failing": "noisy", "unproven": "unproven", "untested": "untested"}


class Alarms:
    def __init__(self, store: Store, *, noisy_at: float = 0.7) -> None:
        self.store = store
        self.noisy_at = float(noisy_at)
        store.execute("CREATE TABLE IF NOT EXISTS record_alarms (id TEXT PRIMARY KEY, check_id TEXT, kind TEXT, "
                      "run_id TEXT, record TEXT, detail TEXT, status TEXT, ts TEXT, settled TEXT, settled_by TEXT)")
        store.execute("CREATE INDEX IF NOT EXISTS record_alarms_run ON record_alarms(run_id)")
        store.execute("CREATE INDEX IF NOT EXISTS record_alarms_check ON record_alarms(check_id)")

    def raise_alarm(self, check: str, *, kind: str, record: str | None = None, run_id: str | None = None,
                    detail: str = "") -> dict[str, Any]:
        """Store one firing. It is not repeated while an alarm of the same check about the same record and run
        is open, nor once a person has settled the same finding (the same detail): a dismissed false alarm is not
        raised by every audit, and a confirmed problem is not asked about again until its facts change."""
        detail = clip(detail, 500)
        same = self.store.one("SELECT * FROM record_alarms WHERE check_id=? AND IFNULL(record,'')=? AND "
                              "IFNULL(run_id,'')=? AND (status='open' OR detail=?) ORDER BY rowid DESC LIMIT 1",
                              [check, record or "", run_id or "", detail])
        if same:
            return same
        row = {"id": new_id("al"), "check_id": check, "kind": kind, "run_id": run_id, "record": record,
               "detail": detail, "status": "open", "ts": now(), "settled": None, "settled_by": None}
        self.store.insert("record_alarms", row)
        return row

    def get(self, alarm_id: str) -> dict[str, Any] | None:
        return self.store.one("SELECT * FROM record_alarms WHERE id=?", [alarm_id])

    def settle(self, alarm_id: str, verdict: str, *, by: str = "person") -> dict[str, Any]:
        if verdict not in ("confirmed", "dismissed"):
            raise ValueError("an alarm is confirmed (the check was right) or dismissed (a false alarm)")
        if self.get(alarm_id) is None:
            raise KeyError(f"no alarm {alarm_id!r}")
        self.store.update("record_alarms", {"id": alarm_id}, {"status": verdict, "settled": now(), "settled_by": by})
        return self.get(alarm_id)  # type: ignore[return-value]

    def settle_run(self, run_id: str, accepted: bool, *, by: str = "person") -> int:
        """A person's verdict on a run settles the open answer alarms about it."""
        verdict = "dismissed" if accepted else "confirmed"
        cur = self.store.execute("UPDATE record_alarms SET status=?, settled=?, settled_by=? WHERE run_id=? AND "
                                 "kind='answer' AND status='open'", [verdict, now(), by, run_id])
        return cur.rowcount

    def list(self, *, status: str | None = None, check: str | None = None, run_id: str | None = None,
             limit: int = 200) -> list[dict[str, Any]]:
        where, params = [], []
        for col, value in (("status", status), ("run_id", run_id)):
            if value:
                where.append(f"{col}=?")
                params.append(value)
        if check:
            where.append("(check_id=? OR check_id LIKE ?)")
            params += [check, check + ":%"]
        sql = "SELECT * FROM record_alarms" + (" WHERE " + " AND ".join(where) if where else "")
        return self.store.query(sql + " ORDER BY ts DESC, rowid DESC LIMIT ?", params + [int(limit)])

    def precision(self, check: str) -> dict[str, Any]:
        """A check's record (a full id, or a family such as ``answer-enum``): fired, confirmed, dismissed,
        precision and false-alarm rate with intervals, and its label."""
        rows = self.store.query("SELECT status, COUNT(*) AS n FROM record_alarms WHERE check_id=? OR check_id LIKE ? "
                                "GROUP BY status", [check, check + ":%"])
        n = {s: 0 for s in STATUSES} | {r["status"]: int(r["n"]) for r in rows}
        settled = n["confirmed"] + n["dismissed"]
        t = trust(n["confirmed"], settled, target=self.noisy_at)
        lo, hi = wilson(n["dismissed"], settled)
        return {"check": check, "fired": sum(n.values()), "open": n["open"], "confirmed": n["confirmed"],
                "dismissed": n["dismissed"],
                "precision": round(n["confirmed"] / settled, 3) if settled else None,
                "precision_ci": [t["lower"], t["upper"]],
                "false_alarm_rate": round(n["dismissed"] / settled, 3) if settled else None,
                "false_alarm_ci": [round(lo, 3), round(hi, 3)], "label": LABELS[str(t["label"])],
                "more": t["more"]}

    def stats(self) -> list[dict[str, Any]]:
        checks = [r["check_id"] for r in self.store.query("SELECT DISTINCT check_id FROM record_alarms "
                                                          "ORDER BY check_id")]
        return [self.precision(c) for c in checks]

    def noisy(self, check: str) -> bool:
        return self.precision(check)["label"] == "noisy"
