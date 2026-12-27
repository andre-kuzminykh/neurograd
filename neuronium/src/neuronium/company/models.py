"""An employee on a model of the company's own (NG-1350…1353; docs/OWN-MODELS.md): its accepted work as training data, the
old model and the new one side by side on that work, and a switch that a person can take back.

Training is not here. ``export_work`` writes two files in the forms Neuronium already has (the decision journal and the
trajectories); whatever trains a model reads them (Syntropy does: ``syntropy build``). A trained and served model comes
back as an entry of the config's ``models``, like any other. Before an employee works on it, ``compare_models`` gives both
the tasks whose answers people accepted, and ``switch_model`` lets it through only when it did not do worse there.

**Nothing is measured on what was taught.** A model remembers the answers it was trained on, so on them it says nothing of
the work to come. An export keeps a share of the accepted answers back, the company remembers which it gave out
(``taught``), and a comparison takes only the others.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from .. import gate, prompts
from ..journal import VERDICTS
from ..learn.evals import coverage, report_of
from ..learn.memory import asked
from ..store import loads
from ..tools.builtin import hide_secrets
from ..util import canonical_json, clip, new_id, now, short_hash
from ..workspace import Workspace
from .access import Action, Employee, Person
from .desk import Desk

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

PERSONAL = ("mask", "keep", "skip")  # what is done with personal data in an export
AT_LEAST = 5  # accepted answers below which a comparison of two models says nothing
CASES = 20  # accepted answers a comparison takes unless told otherwise
HOLD_OUT = 0.2  # the share of the accepted answers an export keeps back to compare on
MAIN = "main"  # the workspace's own model, where a model is named
PLACE = "/workspace"  # what an export writes for the folder the company's workspace is in on this computer
FIXED = {"id", "run", "run_id", "ts", "format", "kind", "action", "origin", "purpose", "role", "task_type", "level", "node",
         "tool_call_id", "name", "type", "supersedes", "parameters"}  # keys whose value is structure, not somebody's words

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w.])(?:\+\d[\d ()\-]{7,18}\d|\(\d{3}\) ?\d{3}-\d{4}|8[ (-]{1,2}\d{3}[ )-]{1,2}\d{3}[ -]?\d{2}[ -]?"
                   r"\d{2})(?![\w])")
ACCOUNT = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")
CARD = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")


class OwnModels(Desk):
    # -- out: an employee's accepted work --------------------------------------------------------------------------
    def export_work(self, who: Person, ref: str, folder: str | Path, *, personal: str = "mask", plain_only: bool = False,
                    hold_out: float = HOLD_OUT, limit: int = 5000, surface: str = "") -> dict[str, Any]:
        """Writes what people said of an employee's answers, and the work they accepted, as ``journal.jsonl`` and
        ``trajectories.jsonl`` into ``folder``: training data for this employee alone. Secrets are always taken out, and
        so is how each person likes answers, which is theirs, and where on this computer the workspace is. ``personal``: what is done with addresses, phone and card
        numbers and the names of the people the company knows: ``mask`` them, ``keep`` them, or ``skip`` a run that has
        any. ``plain_only``: only answers to people with no wishes of their own about their form. ``hold_out``: the share
        of the accepted answers that stays here, with what was said of them, to compare the trained model on."""
        if personal not in PERSONAL:
            raise ValueError(f"personal is one of {', '.join(PERSONAL)}: {personal!r}")
        if not 0 <= hold_out < 1:
            raise ValueError(f"hold_out is a share from 0 (nothing) to below 1: {hold_out!r}")
        e = self.find_employee(ref)
        self.check(who, Action("export"), surface=surface, target=e.id)
        engine = self.engine_of(e.id)
        judged: dict[str, list[dict[str, Any]]] = {}
        for entry in engine.journal.query(actions=VERDICTS, target_kind="run", origin="human"):
            judged.setdefault(str(entry.get("run_id") or entry["target"].get("id")), []).append(entry)
        ours = {r["run_id"] for r in self.db.query("SELECT run_id FROM work WHERE employee=? AND kind='run'", [e.id])}
        accepted = {rid for rid in accepted_runs(engine) if rid in ours}
        held = self._held_out(engine, e.id, accepted, hold_out)  # questions: nothing that was said of them goes out
        left_out = {rid for rid in {*accepted, *judged} if _task(engine, rid) in held}
        accepted -= left_out
        env, names = self.engine.workspace.env, names_of(self.everyone())
        root = Path(self.engine.workspace.project_root)
        roots = sorted({str(p) for p in (root, root.resolve()) if len(p.parts) > 1}, key=len, reverse=True)
        counts = {"verdicts": 0, "runs": 0, "masked": 0, "skipped": 0, "with_wishes": 0}

        def placed(text: str) -> str:
            for place in roots:
                text = text.replace(place, PLACE)
            return text

        def clean(row: dict[str, Any]) -> dict[str, Any] | None:
            row = words_of(row, lambda s: hide_secrets(placed(prompts.without_preferences(s)), env))
            if personal == "keep":
                return row
            masked = words_of(row, lambda s: mask(s, names))
            if masked != row:
                counts["masked" if personal == "mask" else "skipped"] += 1
                return masked if personal == "mask" else None
            return row

        rows: list[dict[str, Any]] = []
        lines: list[dict[str, Any]] = []
        for run in engine.trajectories(min_score=-1e9, limit=limit) if accepted else ():
            if run["id"] not in accepted:
                continue
            liked = any(prompts.LIKES in str(m.get("content") or "") for c in run["calls"] for m in c["messages"])
            counts["with_wishes"] += liked
            kept = None if liked and plain_only else clean(run)
            if kept is None:
                left_out.add(run["id"])
                continue
            rows.append(kept)
        for run_id, entries in judged.items():
            if run_id not in ours or run_id in left_out:
                continue
            cleaned = [clean(x) for x in entries]
            if None in cleaned:  # its trajectory held nothing personal, its verdict does: neither goes
                rows = [r for r in rows if r["id"] != run_id]
                continue
            lines += [x for x in cleaned if x is not None]
        lines.sort(key=lambda x: (x["ts"], x["id"]))
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, items in (("journal.jsonl", lines), ("trajectories.jsonl", rows)):
            (folder / name).write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in items),
                                       encoding="utf-8")
        with self.db.transaction():  # a run whose words are out in any form is one a trained model may remember
            for run_id in {str(r["id"]) for r in rows} | {str(x.get("run_id") or x["target"].get("id")) for x in lines}:
                self.db.execute("INSERT OR IGNORE INTO taught (run_id, employee, ts) VALUES (?,?,?)", [run_id, e.id, now()])
        counts.update({"verdicts": len(lines), "runs": len(rows), "held_out": len(held),
                       "to_compare": len(self.cases_of(e, limit=10**6))})
        whole = bool((engine.workspace.config.get("trace") or {}).get("full", True))
        about = {"employee": e.id, "made": now(), "personal": personal, "plain_only": plain_only, **counts,
                 "whole_calls": whole}
        (folder / "about.json").write_text(json.dumps(about, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        self.record(who, "work.exported", e.id, surface=surface, data={
            "personal": personal, "runs": counts["runs"], "verdicts": counts["verdicts"], "held_out": len(held)})
        return {**about, "folder": str(folder), "files": ["journal.jsonl", "trajectories.jsonl", "about.json"]}

    def _taught(self, engine: "Engine", eid: str) -> set[str]:
        """The tasks that went out in an export, as ``asked`` writes them: the same question is known however often it
        was asked."""
        return {_task(engine, r["run_id"]) for r in self.db.query("SELECT run_id FROM taught WHERE employee=?", [eid])} - {""}

    def _held_out(self, engine: "Engine", eid: str, accepted: Iterable[str], share: float) -> set[str]:
        """The tasks an export keeps back: a share of the accepted ones, of those that never went out; enough to compare
        on, but never more than half. A hash of the task chooses, not whoever exports, and the same export made twice
        keeps the same ones back."""
        if not share:
            return set()
        tasks = {_task(engine, run_id) for run_id in accepted} - {""}
        free = sorted(tasks - self._taught(engine, eid), key=lambda t: hashlib.sha256(t.encode("utf-8")).digest())
        return set(free[:min(len(tasks) // 2, max(AT_LEAST, round(len(tasks) * share)))])

    # -- the old model and the new one, side by side ----------------------------------------------------------------
    def cases_of(self, e: Employee, limit: int = CASES, *, exported: bool = False) -> list[dict[str, Any]]:
        """What an employee is measured by: the tasks whose answers people accepted, or gave as they should have been,
        the newest ``limit``; and the cases a person wrote for it (``evals/*.jsonl`` of its own folder of memory). What
        went out in an export is left out, unless ``exported``: a model trained on it knows the answers."""
        engine = self.engine_of(e.id)
        ours = {r["run_id"]: r["scope"] for r in self.db.query(
            "SELECT run_id, scope FROM work WHERE employee=? AND kind='run'", [e.id])}
        out, seen = [], set() if exported else self._taught(engine, e.id)
        for run_id, wanted in reversed(list(accepted_runs(engine).items())):
            run = engine.runs.get(run_id)
            if run is None or run_id not in ours or len(out) >= max(1, int(limit)) or asked(run["task"]) in seen:
                continue
            seen.add(asked(run["task"]))
            carried = loads(run.get("carried"), {}) or {}
            out.append({"id": run_id, "task": run["task"], "context": str(carried.get("_context") or ""),
                        "scope": ours[run_id] or "", "wanted": wanted,
                        "checks": [{"type": "judge", "criteria": prompts.as_good_as(clip(wanted, 6000))}]})
        for suite in engine.evals.suites():
            out += [{**c, "scope": "", "context": "", "wanted": ""} for c in engine.evals.load(suite)
                    if c.get("task") and c.get("source") not in ours]
        return out

    def compare_models(self, who: Person, ref: str, new: str, *, limit: int = CASES, exported: bool = False,
                       surface: str = "", told: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Gives an employee's own cases to the model it works on and to ``new``, and says whether the new one did worse
        (NG-1351). Neither acts: a tool that would change something says what it would do. The answers are judged by the
        workspace's model for judging, never by the employee's; without a model to judge, by the words they share with the
        accepted ones. ``exported``: also on answers that went out in an export, for a model that was not trained on them.
        ``told`` hears how far it is."""
        e = self.find_employee(ref)
        self.check(who, Action("employees"), surface=surface, target=e.id)
        self.check(who, Action("runs"), surface=surface, target=e.id)  # it reads what people asked and were answered
        old, new = e.model, self._model_name(new)
        if old == new:
            raise ValueError(f"{e.id} works on {new or 'the main model'} already")
        cases = self.cases_of(e, limit, exported=exported)
        away = 0 if exported else len(self.cases_of(e, limit=10**6, exported=True)) - len(self.cases_of(e, limit=10**6))
        if not cases and not away:
            raise ValueError(f"nothing to compare on: nobody accepted an answer of {e.id} yet (👍 in the chat, or "
                             "`neuronium employee rate`)")
        if not cases:
            raise ValueError(f"nothing to compare on: all {away} accepted answers of {e.id} went out in an export, and a "
                             f"model trained on them knows them; accept some new ones, or, if {new or MAIN} was not trained "
                             "on them, take those too (--exported)")
        judge = self._judge()
        engines = {"old": self.engine_of(e.id), "new": self._make(dataclasses.replace(e, model=new))}
        if judge.router.for_purpose("eval.judge").offline:
            cases = [{**c, "checks": [{"type": "similar", "value": c["wanted"], "min": 0.5}]} if c["wanted"] else c
                     for c in cases]
        results: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
        try:
            for i, case in enumerate(cases, 1):
                if told is not None:
                    told(f"{i}/{len(cases)}: {clip(' '.join(str(case['task']).split()), 70)}")
                for side, engine in engines.items():
                    results[side].append(self._try(who, e, engine, case, judge))
        finally:
            engines["new"].close()
            judge.close()
        # only a case that was judged on both sides says anything of the two
        both = [(a, b) for a, b in zip(results["old"], results["new"]) if None not in (a["score"], b["score"])]
        base, cand = report_of([a for a, _ in both]), report_of([b for _, b in both])
        paired = gate.compare(base, cand)
        verdict, why = judged(paired, len(both), len(cases))
        if verdict == "too few" and away:
            why += (f"; {away} more went out in an export, and a model trained on them knows them (if {new or MAIN} was not, "
                    "take those too: --exported)")
        report = {"id": new_id("trial"), "employee": e.id, "old": old or MAIN, "new": new or MAIN, "cases": len(cases),
                  "exported": exported,
                  "judged": len(both), "score": {"old": base["score"], "new": cand["score"]},
                  "better": paired["paired"]["wins"], "worse": paired["paired"]["losses"], "p": paired["paired"]["p"],
                  "verdict": verdict, "reason": why,
                  "judged_by": self._judged_by(), "prints": [self._print(old), self._print(new)],
                  "rows": [{"id": c["id"], "task": clip(c["task"], 400), "wanted": clip(c["wanted"], 600),
                            **{side: {"score": r["score"], "answer": r["output"], "note": clip("; ".join(
                                str(d.get("note") or "") for d in r["details"] if d.get("note")), 300)}
                               for side, r in (("old", a), ("new", b))}}
                           for c, a, b in zip(cases, results["old"], results["new"])]}
        self.db.insert("trials", {"id": report["id"], "employee": e.id, "old": old, "new": new, "report": report,
                                  "by": who.id, "created": now()})
        self.record(who, "model.compared", e.id, surface=surface, data={
            "old": old or MAIN, "new": new or MAIN, "trial": report["id"], "verdict": verdict})
        return report

    def _try(self, who: Person, e: Employee, engine: "Engine", case: Mapping[str, Any], judge: "Engine") -> dict[str, Any]:
        """One case on one model: run as whoever asked would have it, judged, and forgotten."""
        work = self.begin(who, e.id, surface="compare", scope=str(case.get("scope") or ""), trial=True)
        work.engine = engine
        try:
            result = self.carry_out(work, str(case["task"]), context=str(case.get("context") or "") or None, record=False,
                                    kind="eval", harness={"_unseen": str(case["task"])})
            text = result.text()
            score, details = judge.evals.check(dict(case), result.output) if result.ok else \
                (0.0, [{"ok": False, "note": result.error}])
        finally:
            try:
                engine.forget(work.run_id)
            except (LookupError, RuntimeError):
                pass
        return {"id": case["id"], "task": clip(str(case["task"]), 200), "score": score, "output": clip(text, 600),
                "details": details, "coverage": coverage(details)}

    def _judge(self) -> "Engine":
        """An engine that only judges, kept in memory: with the workspace's models, so that a model never judges its own
        work unasked, and with nothing left behind of what it read."""
        from ..engine import Engine

        main = self.engine
        config = {k: v for k, v in main.workspace.config.items() if k in ("model", "roles", "models")}
        ws = Workspace(main.workspace.home, main.workspace.project_root, config=config, env=main.workspace.env)
        return Engine(workspace=ws, db=":memory:", model=main.router.override, models=main.router.fixed)

    def _judged_by(self) -> str:
        cfg = self.engine.router.settings(self.engine.router.role_for("eval.judge"))
        return str(cfg.get("name") or cfg.get("provider") or "offline")

    def _model_name(self, name: str) -> str:
        """A model by its name in the config's ``models``; "" for the workspace's own (``main``)."""
        name = str(name or "").strip()
        if name in ("", MAIN):
            return ""
        presets = self.presets()
        if name not in presets:
            raise ValueError(f"no model {name!r} in the config's \"models\" ({', '.join(sorted(presets)) or 'none'})")
        return name

    def _print(self, model: str) -> str:
        """What a model's entry was when it was measured: another model served under the same name is another model."""
        entry = self.presets().get(model) if model else self.engine.workspace.config.get("model")
        return short_hash(canonical_json({k: v for k, v in (entry or {}).items() if k != "note"}))

    def trials(self, ref: str, limit: int = 20) -> list[dict[str, Any]]:
        """The comparisons made for an employee, the newest first."""
        rows = self.db.query("SELECT report, by, created FROM trials WHERE employee=? ORDER BY created DESC, rowid DESC "
                             "LIMIT ?", [self.find_employee(ref).id, int(limit)])
        return [{**(loads(r["report"], {}) or {}), "by": r["by"], "created": r["created"]} for r in rows]

    def forget(self, who: Person, ref: str = "", *, surface: str = "") -> dict[str, int]:
        """``Desk.forget``, and the person's tasks and answers in the comparisons kept: the figures stay."""
        person = self.find(ref) if ref and ref != who.id else who
        mine = {r["run_id"] for r in self.db.query("SELECT run_id FROM work WHERE person=?", [person.id])}
        out = super().forget(who, ref, surface=surface)
        for row in self.db.query("SELECT id, report FROM trials"):
            report = loads(row["report"], {}) or {}
            theirs = [r for r in report.get("rows") or [] if r.get("id") in mine]
            for r in theirs:
                r.update(task="", wanted="", **{side: {"score": r[side]["score"], "answer": "", "note": ""}
                                                for side in ("old", "new")})
            if theirs:
                self.db.update("trials", {"id": row["id"]}, {"report": report})
        for run_id in mine:
            self.db.execute("DELETE FROM taught WHERE run_id=?", [run_id])
        return out

    # -- the switch, and back --------------------------------------------------------------------------------------------
    def change_employee(self, who: Person, ref: str, data: Mapping[str, Any], *, surface: str = "", reason: str = ""
                        ) -> Employee:
        """``Staff.change_employee``, but the model of an employee with accepted work is changed by ``switch_model``."""
        old = self.find_employee(ref)
        if "model" in data and str(data["model"] or "").strip() != old.model and \
                len(accepted_runs(self.engine_of(old.id))) >= AT_LEAST:
            raise ValueError(f"{old.id} has work that people accepted: its model is changed after a comparison "
                             f"(`neuronium employee compare {old.id} --model NAME`, then `neuronium employee model "
                             f"{old.id} NAME`)")
        return super().change_employee(who, ref, data, surface=surface, reason=reason)

    def switch_model(self, who: Person, ref: str, new: str, *, force: bool = False, reason: str = "", surface: str = ""
                     ) -> dict[str, Any]:
        """Puts an employee on another model (NG-1352): when a comparison of the two said it is not worse, or, without
        one that says so, when a person forces it and says why. Written in the journal, and undone by ``roll_back``."""
        e = self.find_employee(ref)
        self.check(who, Action("employees"), surface=surface, target=e.id)
        new = self._model_name(new)
        if new == e.model:
            raise ValueError(f"{e.id} works on {new or 'the main model'} already")
        prints = [self._print(e.model), self._print(new)]
        trial = next((t for t in self.trials(e.id, 50) if [t.get("old"), t.get("new")] == [e.model or MAIN, new or MAIN]
                      and t.get("prints") == prints), None)
        enough = len(accepted_runs(self.engine_of(e.id))) >= AT_LEAST
        if not force and enough and (trial is None or trial.get("verdict") != "not worse"):
            how = f"`neuronium employee compare {e.id} --model {new or MAIN}`"
            raise ValueError((f"compare the two on its own work first: {how}" if trial is None else
                              f"the comparison did not say it is as good ({trial.get('verdict')}: {trial.get('reason')})")
                             + "; or force it and say why (--force --reason \"…\")")
        reason = " ".join(str(reason or "").split())
        if force and not reason:
            raise ValueError("say why it is switched without a comparison that allows it (--reason \"…\")")
        why = reason or (str(trial.get("reason")) if trial else "no accepted work to compare on yet")
        super().change_employee(who, e.id, {"model": new}, surface=surface, reason=why)
        self.db.insert("switches", {"employee": e.id, "old": e.model, "new": new, "trial": (trial or {}).get("id"),
                                    "forced": int(force), "reason": why, "by": who.id, "ts": now(), "undone": None})
        data = {"employee": e.id, "from": e.model or MAIN, "to": new or MAIN, "trial": (trial or {}).get("id") or "",
                "forced": force, "verdict": (trial or {}).get("verdict") or "unmeasured"}
        self._model_entry("promote", who, e.id, new, why, data)
        return {**data, "reason": why}

    def roll_back(self, who: Person, ref: str, *, reason: str = "", surface: str = "") -> dict[str, Any]:
        """Takes the last switch back (NG-1353): the employee works on the model it had before."""
        e = self.find_employee(ref)
        self.check(who, Action("employees"), surface=surface, target=e.id)
        last = self.db.one("SELECT * FROM switches WHERE employee=? AND undone IS NULL ORDER BY n DESC LIMIT 1", [e.id])
        if last is None or (last["new"] or "") != e.model:
            raise ValueError(f"no switch of {e.id} to take back")
        old = self._model_name(last["old"] or "")
        why = " ".join(str(reason or "").split()) or "taken back"
        super().change_employee(who, e.id, {"model": old}, surface=surface, reason=why)
        self.db.execute("UPDATE switches SET undone=? WHERE n=?", [now(), last["n"]])
        data = {"employee": e.id, "from": e.model or MAIN, "to": old or MAIN, "trial": last["trial"] or ""}
        self._model_entry("rollback", who, e.id, e.model, why, data)
        return {**data, "reason": why}

    def _model_entry(self, action: str, who: Person, eid: str, model: str, reason: str, data: dict[str, Any]) -> None:
        self.engine_of(eid).journal.write(action, "artifact", f"model:{model or MAIN}", origin="human",
                                          actor={"kind": "person", "id": who.id}, reason=reason, data=data,
                                          scope={"level": "company", "id": "company"})


def judged(paired: Mapping[str, Any], both: int, cases: int) -> tuple[str, str]:
    """(verdict, why) of a comparison: ``not worse``, ``worse``, or ``too few`` cases to tell. ``both``: how many of the
    ``cases`` were judged for both models."""
    old, new, pairs = paired.get("baseline"), paired.get("candidate"), paired["paired"]
    if old is None or new is None or both < AT_LEAST:
        return "too few", (f"{both} of {cases} case(s) could be judged" if both < cases else f"{cases} case(s)") + \
            f": with fewer than {AT_LEAST} nothing can be said"
    told = f"{old:.2f} → {new:.2f} on {both} cases, better on {pairs['wins']}, worse on {pairs['losses']}"
    lost = (paired.get("coverage") or {})
    if (lost.get("candidate") or 0) + 1e-9 < (lost.get("baseline") or 0):
        return "worse", f"{told}; fewer checks could be made of the new one's answers"
    return ("worse" if new + 1e-9 < old else "not worse"), told


def accepted_runs(engine: "Engine") -> dict[str, str]:
    """The runs whose answers people accepted or corrected, oldest first → the answer they wanted. The last word on a run
    counts; a run that was forgotten is gone."""
    out: dict[str, str] = {}
    for entry in engine.journal.query(actions=VERDICTS, target_kind="run", origin="human", effective=True):
        run_id = str(entry.get("run_id") or entry["target"].get("id") or "")
        good = entry["action"] == "accept" or (entry["action"] == "edit" and entry.get("correction"))
        wanted = str((entry.get("correction") if entry["action"] == "edit" else entry.get("output")) or "").strip()
        out.pop(run_id, None)
        if good and wanted and run_id:
            out[run_id] = wanted
    return out


def _task(engine: "Engine", run_id: str) -> str:
    return asked((engine.runs.get(run_id) or {}).get("task"))


# -- taking out what is somebody's ------------------------------------------------------------------------------------
def words_of(value: Any, change: Callable[[str], str], key: str = "") -> Any:
    """``value`` with ``change`` applied to every text in it but those that are structure (``FIXED``)."""
    if isinstance(value, str):
        return value if key in FIXED else change(value)
    if isinstance(value, Mapping):
        return {k: (v if k in FIXED and not isinstance(v, (Mapping, list)) else words_of(v, change, str(k)))
                for k, v in value.items()}
    if isinstance(value, list):
        return [words_of(v, change, key) for v in value]
    return value


def names_of(people: Iterable[Person]) -> re.Pattern[str] | None:
    """The names of the people the company knows, as a pattern: a word of four letters or more also with the ending a
    Russian case gives it."""
    parts = []
    for word in sorted({w for p in people for w in re.findall(r"[^\W\d_]{3,}", p.name)}, key=len, reverse=True):
        cyrillic = re.fullmatch(r"[а-яё]{4,}", word, re.I)
        parts.append(re.escape(word.rstrip("аяйьеё") if cyrillic else word) + (r"[а-яё]{0,3}" if cyrillic else ""))
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I) if parts else None


def mask(text: str, names: re.Pattern[str] | None = None) -> str:
    """A text with addresses, phone, card and account numbers and known names replaced by what they are."""
    text = EMAIL.sub("[email]", text)
    text = ACCOUNT.sub("[account]", text)
    text = CARD.sub(lambda m: "[card]" if _luhn(re.sub(r"\D", "", m.group(0))) else m.group(0), text)
    text = PHONE.sub("[phone]", text)
    return names.sub("[person]", text) if names is not None else text


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0
