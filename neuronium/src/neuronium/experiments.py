"""Experiments for slow metrics: a hypothesis, two variants, people's verdicts over days, then a decision.

An eval suite answers in a minute whether a change breaks something. Whether people *accept* more answers, or
edit fewer, takes days of real use. An experiment states a hypothesis, splits matching runs evenly between its
variants (harness settings), and lets the decision journal collect people's verdicts; it decides only when each
variant has enough of them and the interval of the difference excludes zero — otherwise it says "no clear
difference" or "not yet". HYPOTHESIS → EXPERIMENT → MEASUREMENT → DECISION, each step on the record.

Metrics: ``accept_rate`` (a person's effective verdict on the run: accept = 1; edit or reject = 0; a rating
counts when it is clearly good or bad), ``checklist_pass`` (the run's checklist passed), ``score`` (the run's own
score, as fractional successes). Runs in an experiment get no harness-bandit credit: the experiment, not the
bandit, decides their settings.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .security import loosens
from .stats import two_proportions, wilson
from .store import loads
from .util import new_id, now

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine

METRICS = ("accept_rate", "checklist_pass", "score")


class Experiments:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        st = engine.store
        st.execute("CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, hypothesis TEXT, metric TEXT, "
                   "task_type TEXT, arms TEXT, min_n INTEGER, status TEXT, created TEXT, decided TEXT, decision TEXT)")
        st.execute("CREATE TABLE IF NOT EXISTS experiment_runs (exp_id TEXT, run_id TEXT, arm TEXT, ts TEXT)")
        st.execute("CREATE INDEX IF NOT EXISTS experiment_runs_exp ON experiment_runs(exp_id)")

    # -- the record ------------------------------------------------------------------------------------------
    def create(self, hypothesis: str, *, arms: dict[str, dict[str, Any]], task_type: str | None = None,
               metric: str = "accept_rate", min_n: int = 20) -> dict[str, Any]:
        if not hypothesis.strip():
            raise ValueError("state the hypothesis")
        if metric not in METRICS:
            raise ValueError(f"metric is one of {', '.join(METRICS)}")
        if len(arms) < 2:
            raise ValueError("an experiment compares at least two variants (the first is the control)")
        if any(k.startswith("_") for cfg in arms.values() for k in cfg):
            raise ValueError("variants set public harness knobs only")
        eid = new_id("exp")
        self.engine.store.insert("experiments", {
            "id": eid, "hypothesis": hypothesis.strip(), "metric": metric, "task_type": task_type or "",
            "arms": arms, "min_n": int(min_n), "status": "running", "created": now()})
        self.engine.journal.write("decide", "experiment", eid, reason=f"started: {hypothesis.strip()}",
                                  data={"metric": metric, "task_type": task_type or "any", "arms": arms,
                                        "min_n": int(min_n)})
        return self.get(eid)  # type: ignore[return-value]

    def get(self, eid: str) -> dict[str, Any] | None:
        row = self.engine.store.one("SELECT * FROM experiments WHERE id=?", [eid])
        if row:
            row["arms"] = loads(row["arms"], {}) or {}
            row["decision"] = loads(row["decision"], None)
        return row

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT id FROM experiments", []
        if status:
            sql, params = sql + " WHERE status=?", [status]
        return [self.get(r["id"]) for r in self.engine.store.query(sql + " ORDER BY created, rowid", params)]  # type: ignore[misc]

    # -- assignment ------------------------------------------------------------------------------------------
    def assign(self, task_type: str) -> tuple[str, str, dict[str, Any]] | None:
        """The running experiment that takes a run of this task type, and the variant with the fewest runs."""
        for exp in self.list("running"):
            if exp["task_type"] and exp["task_type"] != task_type:
                continue
            counts = {arm: 0 for arm in exp["arms"]}
            for row in self.engine.store.query("SELECT arm, COUNT(*) AS n FROM experiment_runs WHERE exp_id=? "
                                               "GROUP BY arm", [exp["id"]]):
                if row["arm"] in counts:
                    counts[row["arm"]] = int(row["n"])
            arm = min(counts, key=lambda a: (counts[a], list(counts).index(a)))
            return exp["id"], arm, dict(exp["arms"][arm])
        return None

    def record(self, eid: str, run_id: str, arm: str) -> None:
        self.engine.store.insert("experiment_runs", {"exp_id": eid, "run_id": run_id, "arm": arm, "ts": now()})

    def of_run(self, run_id: str) -> dict[str, Any] | None:
        """The experiment and variant a run was assigned to ({"id", "arm"}), if any."""
        row = self.engine.store.one("SELECT exp_id, arm FROM experiment_runs WHERE run_id=?", [run_id])
        return {"id": row["exp_id"], "arm": row["arm"]} if row else None

    # -- measurement ------------------------------------------------------------------------------------------
    def measure(self, eid: str) -> dict[str, Any]:
        exp = self.get(eid)
        if exp is None:
            raise KeyError(f"no experiment {eid!r}")
        out: dict[str, Any] = {}
        for arm in exp["arms"]:
            runs = [r["run_id"] for r in self.engine.store.query(
                "SELECT run_id FROM experiment_runs WHERE exp_id=? AND arm=?", [eid, arm])]
            values = [v for v in (self._value(exp["metric"], rid) for rid in runs) if v is not None]
            k = sum(values)
            lo, hi = wilson(k, len(values))
            out[arm] = {"runs": len(runs), "n": len(values), "ok": round(k, 3),
                        "rate": round(k / len(values), 3) if values else None, "ci": [round(lo, 3), round(hi, 3)]}
        return out

    def _value(self, metric: str, run_id: str) -> float | None:
        e = self.engine
        if metric == "accept_rate":
            entries = e.journal.query(run_id=run_id, origin="human", effective=True,
                                      actions=["accept", "reject", "edit", "rate"])
            if not entries:
                return None
            last = entries[-1]
            if last["action"] == "accept":
                return 1.0
            if last["action"] in ("reject", "edit"):
                return 0.0
            rating = last.get("rating")
            return None if rating is None or 0.25 < float(rating) < 0.75 else float(float(rating) >= 0.75)
        if metric == "checklist_pass":
            got = e.checker.of_run(run_id)
            status = (got or {}).get("summary", {}).get("status")
            return None if status in (None, "blocked") else float(status == "passed")
        run = e.runs.get(run_id) or {}
        return None if run.get("score") is None else float(run["score"])

    # -- decision -----------------------------------------------------------------------------------------------
    def decide(self, eid: str, *, apply: bool = False, force: bool = False, reason: str = "") -> dict[str, Any]:
        """Decide when every variant has ``min_n`` measured runs (or ``force``): the variant whose difference from
        the control has an interval above zero wins; otherwise the control stays. ``apply`` adds the winner's
        settings to the task type's harness as a variant the bandit tries next (it then competes like any other,
        it is not pinned) — unless the critic measured it and the winner loosens the critic (a lower
        target, verification off, …): a yardstick that moves with what it measures proves nothing, so that
        winner is held for a person. The decision, with its numbers, goes to the journal."""
        exp = self.get(eid)
        if exp is None:
            raise KeyError(f"no experiment {eid!r}")
        if exp["status"] != "running":
            raise ValueError(f"experiment {eid} is {exp['status']}")
        m = self.measure(eid)
        arms = list(exp["arms"])
        control = arms[0]
        short = [a for a in arms if m[a]["n"] < exp["min_n"]]
        if short and not force:
            return {"id": eid, "decided": False, "measurement": m,
                    "reason": f"not yet: {', '.join(short)} have fewer than {exp['min_n']} measured runs"}
        versus = {}
        winner = control
        best = 0.0
        for arm in arms[1:]:
            d, lo, hi = two_proportions(int(round(m[control]["ok"])), m[control]["n"], int(round(m[arm]["ok"])),
                                        m[arm]["n"])
            versus[arm] = {"diff": d, "ci": [lo, hi]}
            if lo > 0 and d > best:
                winner, best = arm, d
        verdict = (f"{winner} beats {control} by {best:+.2f}" if winner != control else
                   f"no variant is clearly better than {control}: it stays")
        decision = {"winner": winner, "versus": versus, "measurement": m, "verdict": verdict, "forced": bool(short)}
        self.engine.store.update("experiments", {"id": eid}, {"status": "decided", "decided": now(),
                                                              "decision": decision})
        entry = self.engine.journal.write("decide", "experiment", eid, reason=reason or verdict, data=decision)
        applied, held = None, None
        if apply and winner != control:
            loose = loosens(exp["arms"][control], exp["arms"][winner]) if exp["metric"] != "accept_rate" else []
            if loose:  # the critic measured it, and the winner loosens the critic: never by itself, forced or not
                held = (f"not applied: {winner} loosens the yardstick its {exp['metric']} is measured by ("
                        f"{'; '.join(loose)}); measure it by people's verdicts (accept_rate), or apply it by hand "
                        f"(neuronium harness set)")
            else:
                applied = self.engine.harness.set(exp["task_type"] or "general", exp["arms"][winner])
        return {"id": eid, "decided": True, **decision, "journal": entry["id"], "applied": applied, "held": held}

    def stop(self, eid: str, reason: str = "") -> None:
        exp = self.get(eid)
        if exp is None:
            raise KeyError(f"no experiment {eid!r}")
        if exp["status"] != "running":
            raise ValueError(f"experiment {eid} is {exp['status']}; only a running experiment can be stopped")
        self.engine.store.update("experiments", {"id": eid}, {"status": "stopped", "decided": now()})
        self.engine.journal.write("decide", "experiment", eid, reason=reason or "stopped without a decision")
