"""The learner: feedback → backward pass → proposals → validation gate → versioned commit, or rejection.

Every learnable artifact changes through the same primitive — a *proposal* — and every proposal is logged
with its evidence and its fate:

* ``eval_add``     a correction becomes a regression case (the yardstick grows with every lesson);
* ``playbook_add`` a lesson becomes a playbook bullet (deterministic merge, counters decide its life): from
  reflection, or from another way of doing the task that a person rated good (``ways.py``). A lesson says when it
  applies and what showed it; one with no evidence is dropped (``learn.lesson_dropped``);
* ``skill_edit``   one bounded edit to one instruction of a skill → a NEW version, admitted only if the
  skill's eval cases do not regress (cases derived from this very feedback are excluded from admission:
  they trained the edit). Without cases, ``learn.no_eval`` decides: ``low-risk`` commits it as a provisional
  version that must prove itself in real runs (rollback = make the previous version current), ``manual``
  leaves it for a person;
* ``skill_new``    a run a person rated highly becomes a provisional skill.

Rejected edits are kept and shown to the optimizer next time, so it does not propose them again. Plain
statistics — case outcomes, playbook counters, skill success counts, the harness arm's reward — are updated
directly: they are counts, not edits.
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..events import BudgetExceeded
from ..gate import compare, split
from ..skills.ir import SkillGraph
from ..skills.runtime import OpState, Outcome
from ..store import loads
from ..util import clip, new_id, now
from .backward import backward, feedback_text, flatten
from .evals import FEEDBACK_SUITE

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine
    from ..runctx import Ctx

LOW_RISK = ("eval_add", "playbook_add", "skill_new")
PRAISE = 0.8  # a verdict at least this good, with no correction, names no problem: there is nothing to attribute


class Learner:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine

    @property
    def cfg(self) -> dict[str, Any]:
        return self.engine.workspace.config["learn"]

    # == the loop ===============================================================================================
    def learn(self, run_ref: str | None = None) -> dict[str, Any]:
        e = self.engine
        run = e.runs.resolve(run_ref) if run_ref else None
        if run_ref and run is None:
            raise KeyError(f"no run {run_ref!r}")
        items = e.feedbacks.pending(run["id"] if run else None)
        report: dict[str, Any] = {"feedback": len(items), "updates": [], "proposals": []}
        if not items:
            return report
        ctx = e.open_run(f"learn from {len(items)} feedback item(s)", kind="learn", record=False)
        try:
            for fb in items:
                one = self.learn_one(fb, ctx)
                report["updates"].extend(one.get("updates", []))
                report["proposals"].extend(one.get("proposals", []))
                e.feedbacks.mark_used(fb["id"])
            e.close_run(ctx, "ok", output=self.summary(report))
        except BudgetExceeded as exc:
            e.close_run(ctx, "failed", error=str(exc))
            report["error"] = str(exc)
        report["run_id"] = ctx.run_id
        return report

    def learn_one(self, fb: dict[str, Any], ctx: "Ctx") -> dict[str, Any]:
        e = self.engine
        run = e.runs.get(fb["run_id"])
        if run is None:
            return {}
        signal = {"reward": float(fb["rating"] if fb["rating"] is not None else 0.5), "comment": fb["comment"] or "",
                  "correction": fb["correction"] or "", "node": fb["node"]}
        ok = signal["reward"] >= 0.5
        updates = self._statistics(run, signal, ok)
        if signal["reward"] >= PRAISE and not signal["correction"] and not signal["node"]:
            # asking for "the operation that caused the problem" after praise makes the model invent one, and its
            # gradients would edit a skill nobody asked to change; reflection still keeps what worked
            back: dict[str, Any] = {"run_id": run["id"], "diagnosis": {}, "grads": []}
            ctx.emit("learn.backward_skipped", run=run["id"], reward=signal["reward"],
                     reason="the verdict names no problem")
        else:
            back = backward(e, run["id"], signal, ctx)
        grads = flatten(back)
        proposals = []
        for p in self.propose(run, signal, back, grads, ctx):
            proposals.append(self.submit(p, ctx))
        updates.extend(self._way_settings(run, signal))
        ctx.emit("learn.done", run=run["id"], proposals=len(proposals))
        return {"updates": updates, "proposals": proposals, "diagnosis": back.get("diagnosis")}

    def _statistics(self, run: dict[str, Any], signal: dict[str, Any], ok: bool) -> list[str]:
        e = self.engine
        done = []
        summary = None
        if signal["correction"]:
            case = e.cases.get(run["id"])
            base = case["summary"] if case else ""
            summary = clip(f"{base} | a person corrected it: {signal['correction']}", 1500)
        if e.cases.get(run["id"]):
            e.cases.update(run["id"], outcome="ok" if ok else "failed", score=signal["reward"], summary=summary)
            done.append("case memory updated")
        counted = e.events.of_run(run["id"], ("counted",))
        last = counted[-1]["data"] if counted else {}
        used = sorted({pid for ev in e.events.of_run(run["id"], ("context",)) for pid in ev["data"].get("playbook") or []})
        if used:
            was = last.get("playbook")
            retired = e.playbook.mark(used, helpful=ok, was=was if isinstance(was, bool) else None)
            if was is None or was != ok:
                done.append(f"{len(used)} playbook item(s) marked {'helpful' if ok else 'harmful'}"
                            + (f"; retired {', '.join(retired)}" if retired else ""))
        # the version the run actually used: a later edit must not inherit the old version's verdicts
        name, version = last.get("skill"), last.get("version")
        if not name and run.get("skill"):
            picked = e.events.of_run(run["id"], ("skill.selected",))
            name = run["skill"]
            version = picked[-1]["data"].get("version") if picked else None
        if name:
            sk = e.skills.get(name, version) if version else e.skills.get(name)
            if sk:
                was = (bool(last["ok"]), last.get("score")) if last.get("skill") else None
                change = e.skills.record(sk.name, sk.version, ok=ok, score=signal["reward"], model=e.model_name(),
                                         was=was)
                verb = "re-counted" if was is not None else "counted"
                done.append(f"skill {sk.name} v{sk.version}: {'success' if ok else 'failure'} {verb}"
                            + (f" → {change}" if change else ""))
                name, version = sk.name, sk.version
        arm = last.get("arm") or run.get("arm")
        if arm:
            was_r = last.get("reward") if last.get("arm") else None
            e.harness.reward(arm, signal["reward"], was=was_r, run_id=run["id"],
                             tokens=int(run.get("tokens") or 0) if was_r is None else None)
            done.append(f"harness arm {arm} {'re-' if was_r is not None else ''}rewarded {signal['reward']:.2f}")
        e.events.emit(run["id"], "counted", by="feedback", ok=ok, score=signal["reward"], skill=name,
                      version=version, arm=arm, reward=signal["reward"] if arm else None,
                      playbook=ok if used else last.get("playbook"))
        return done

    # == proposals ================================================================================================
    def propose(self, run: dict[str, Any], signal: dict[str, Any], back: dict[str, Any], grads: list[dict[str, Any]],
                ctx: "Ctx") -> list[dict[str, Any]]:
        e = self.engine
        out: list[dict[str, Any]] = []
        task = run.get("task") or ""
        if signal["correction"]:
            out.append({"kind": "eval_add", "target": FEEDBACK_SUITE, "run_id": run["id"], "payload": {
                "task": task, "checks": [{"type": "similar", "value": signal["correction"], "min": 0.5}],
                "skill": run.get("skill"), "task_type": run.get("task_type"), "source": run["id"]}})
        elif signal["reward"] < 0.5 and signal["comment"]:
            out.append({"kind": "eval_add", "target": FEEDBACK_SUITE, "run_id": run["id"], "payload": {
                "task": task, "checks": [{"type": "judge", "criteria": signal["comment"]}],
                "skill": run.get("skill"), "task_type": run.get("task_type"), "source": run["id"]}})
        for lesson in self.reflect(run, signal, back, ctx):
            out.append({"kind": "playbook_add", "target": lesson["section"], "run_id": run["id"], "payload": lesson})
        won = self._way_won(run, signal)
        if won and won.get("lesson"):  # the way that gave this answer, and a person said the answer is good
            text, said = won["lesson"]["text"], next((t for t in won["tries"] if t["id"] == won["chosen"]), {})
            out.append({"kind": "playbook_add", "target": "strategy", "run_id": run["id"], "payload": {
                "section": "strategy", "text": lesson_text(won["lesson"]["when"], text), "when": won["lesson"]["when"],
                "evidence": clip(f"{won.get('change') or ''}: {said.get('why') or won.get('why') or ''}", 400)}})
        out.extend(self._skill_edits(grads, signal, ctx))
        if (signal["reward"] >= PRAISE and not run.get("skill") and run.get("kind") == "agent"
                and not e.store.one("SELECT name FROM skills WHERE source=?", [run["id"]])):
            out.append({"kind": "skill_new", "target": run["id"], "run_id": run["id"], "payload": {"run_id": run["id"]}})
        suspect = e.events.of_run(run["id"], ("integrity.suspect",))
        if suspect:  # content addressed the agent in this run: a person's eval case stays, the method is not learned
            held = [x["kind"] for x in out if x["kind"] != "eval_add"]
            out = [x for x in out if x["kind"] == "eval_add"]
            if held:
                ctx.emit("integrity.held", run=run["id"], held=held,
                         sources=sorted({str(x["data"].get("source")) for x in suspect}))
        return out

    def _way_won(self, run: dict[str, Any], signal: dict[str, Any]) -> dict[str, Any] | None:
        """What another way of doing the task taught, once a person has said that its answer is good. Until then it is
        a model's comparison of its own answers, and nothing is learned from that."""
        if signal["reward"] < PRAISE or signal["correction"]:
            return None
        done = self.engine.ways.report(run["id"])
        return done if done and done.get("changed") else None

    def _way_settings(self, run: dict[str, Any], signal: dict[str, Any]) -> list[str]:
        """The settings of a way a person rated good become a harness arm the bandit tries next: a search led by what
        happened, beside its random single changes. It competes on its rewards like any other."""
        e = self.engine
        won = self._way_won(run, signal)
        if not won or not won.get("settings") or not e.harness.explore or \
                e.events.of_run(run["id"], ("integrity.suspect",)):
            return []
        base = e.runs.get(str(won.get("base"))) or {}
        parent = e.harness.get(str(base.get("arm") or "")) or {}
        kind = run.get("task_type") or "general"
        known = {a["id"] for a in e.harness.arms(kind, status=None)}
        arm = e.harness.set(kind, {**(parent.get("config") or {}), **won["settings"]})
        if arm in known:
            return []
        return [f"harness arm {arm} added: {', '.join(f'{k}={v}' for k, v in won['settings'].items())}"]

    def reflect(self, run: dict[str, Any], signal: dict[str, Any], back: dict[str, Any], ctx: "Ctx"
                ) -> list[dict[str, Any]]:
        if ctx.offline("reflect"):
            if not signal["comment"]:
                return []
            section = "pitfall" if signal["reward"] < 0.5 else "strategy"
            return [{"section": section, "text": signal["comment"]}]
        trace = "\n".join(f"{g['op']} ({g['kind']} {g['name']}) blame {g['blame']}: {clip(g['text'], 300)}"
                          for g in flatten(back)[:10])
        diag = back.get("diagnosis") or {}
        if diag:
            trace = f"Causal step: {diag.get('step')} — {diag.get('argument') or diag.get('evidence') or ''}\n" + trace
        try:
            data = ctx.ask_json("reflect", *prompts.reflect(run.get("task") or "", clip(run.get("output") or "", 2000),
                                                            feedback_text(signal), clip(trace, 4000)))
        except ValueError:
            return []
        lessons = []
        for item in ((data.get("lessons") if isinstance(data, dict) else None) or [])[:3]:
            if not isinstance(item, dict) or not str(item.get("text") or "").strip():
                continue
            text, evidence = str(item["text"]).strip(), str(item.get("evidence") or "").strip()
            when = " ".join(str(item.get("when") or "").split())
            if not evidence:  # nothing in the run shows it: it would steer every later task on a guess
                ctx.emit("learn.lesson_dropped", text=clip(text, 200), reason="no evidence given")
                continue
            lessons.append({"section": str(item.get("section") or "strategy"), "text": lesson_text(when, text),
                            **({"when": clip(when, 200)} if when else {}), "evidence": clip(evidence, 400)})
        return lessons

    def _skill_edits(self, grads: list[dict[str, Any]], signal: dict[str, Any], ctx: "Ctx") -> list[dict[str, Any]]:
        """One bounded edit per skill: the instruction of its most-blamed reasoning step."""
        e = self.engine
        by_skill: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for g in grads:
            if g.get("skill") and g.get("version") and g["kind"] == "llm" and g["blame"] >= 0.4 and g["text"]:
                by_skill[(g["skill"], int(g["version"]))].append(g)
        out = []
        for (name, version), gs in by_skill.items():
            sk = e.skills.get(name, version)
            if sk is None:
                continue
            target = max(gs, key=lambda g: g["blame"])
            graph = sk.skill_graph()
            op = graph.op(target["op"])
            if op is None:
                continue
            new_text, change = self.update_text(op.prompt, [g["text"] for g in gs if g["op"] == op.id], name, op.id,
                                                signal, ctx)
            if not new_text or new_text.strip() == op.prompt.strip():
                continue
            op.prompt = new_text
            # the documentation goes with the new version and is shown wherever it runs: it must say what changed
            doc = f"{sk.doc.rstrip()}\n\nChanged after feedback on {target['run_id']} (step {op.id}): " \
                  f"{change or 'its instruction was rewritten'}".strip()
            out.append({"kind": "skill_edit", "target": f"{name}#{op.id}", "run_id": target["run_id"],
                        "payload": {"skill": name, "version": version, "op": op.id, "graph": graph.to_dict(),
                                    "doc": doc, "change": change,
                                    "task_type": (e.runs.get(target["run_id"]) or {}).get("task_type")},
                        "before": {"prompt": sk.skill_graph().op(op.id).prompt}})  # type: ignore[union-attr]
        return out

    def update_text(self, text: str, gradients: list[str], skill: str, op_id: str, signal: dict[str, Any],
                    ctx: "Ctx") -> tuple[str, str]:
        max_rules = int(self.cfg.get("max_prompt_rules", 8))
        if ctx.offline("update"):
            comment = (signal.get("comment") or "").strip()
            rules = text.count("\n- Rule: ")
            if not comment or rules >= max_rules:
                return "", ""
            return f"{text.rstrip()}\n- Rule: {comment}", f"added the rule: {clip(comment, 120)}"
        rejected = "\n".join(f"- {clip(p['payload'].get('change', ''), 200)}" for p in self.rejected(f"{skill}#{op_id}"))
        try:
            data = ctx.ask_json("update", *prompts.update(text, "\n".join(f"- {g}" for g in gradients), max_rules,
                                                          rejected))
        except ValueError:
            return "", ""
        if not isinstance(data, dict):
            return "", ""
        if not str(data.get("text") or "").strip():
            ctx.emit("learn.kept", target=f"{skill}#{op_id}", reason=clip(str(data.get("keep") or "no edit"), 300))
        return str(data.get("text") or ""), str(data.get("change") or "")

    # == the gate =================================================================================================
    def submit(self, p: dict[str, Any], ctx: "Ctx") -> dict[str, Any]:
        pid = new_id("prop")
        row = {"id": pid, "kind": p["kind"], "target": p["target"], "payload": p["payload"],
               "before": p.get("before") or {}, "status": "pending", "reason": "", "gate": {},
               "run_id": p.get("run_id"), "created": now(), "decided": None}
        self.engine.store.insert("proposals", row)
        status, reason, gate = self.gate(row, ctx)
        self._decide(pid, status, reason, gate)
        if status == "accepted":
            self.apply(self.get(pid), ctx)  # type: ignore[arg-type]
        ctx.emit("learn.proposal", id=pid, kind=p["kind"], target=p["target"], status=status, reason=clip(reason, 200))
        return {**{k: row[k] for k in ("id", "kind", "target")}, "status": self.get(pid)["status"],  # type: ignore[index]
                "reason": reason, "change": p["payload"].get("change") or p["payload"].get("text") or ""}

    def gate(self, p: dict[str, Any], ctx: "Ctx") -> tuple[str, str, dict[str, Any]]:
        policy = str(self.cfg.get("no_eval", "low-risk"))
        if p["kind"] in LOW_RISK:
            return ("pending", "manual review is on", {}) if policy == "manual" else \
                ("accepted", "low-risk change (additive, counted, reversible)", {})
        if p["kind"] != "skill_edit":
            return "pending", "unknown kind of proposal", {}
        pay = p["payload"]
        e = self.engine
        edited = SkillGraph.from_dict(pay["graph"])
        op = edited.op(str(pay.get("op") or ""))
        sec = e.security.skill_edit_scan(op.prompt if op is not None else "")
        if sec.get("ok") is False:
            return "rejected", "security: " + str(sec["reason"]), {"security": sec}
        current = e.skills.get(pay["skill"])
        # the candidate carries the documentation its version will have: the edit's, or else the current one
        doc = str(pay["doc"] if "doc" in pay else (current.doc if current else "")) or ""
        status, reason, gate = self.evaluate(p, edited, doc)
        if status == "rejected":  # the injection probes cost a pass of runs: an edit the cases reject is not probed
            gate["security"] = {"ok": None, "reason": "not probed: the eval cases rejected the edit"}
            return status, reason, gate
        sec = e.security.skill_edit_probe(pay["skill"], int(pay["version"]), edited, doc)
        gate["security"] = sec
        if sec.get("ok") is False:
            return "rejected", "security: " + str(sec["reason"]), gate
        return status, reason, gate

    def evaluate(self, p: dict[str, Any], graph: SkillGraph, doc: str) -> tuple[str, str, dict[str, Any]]:
        """The eval half of a skill edit's gate. Both arms run the same way, as graphs with the documentation
        their version carries (the current version's, the candidate's): no lessons, no verifier, no refinement on
        either side, so the comparison is of the two methods and nothing else."""
        policy = str(self.cfg.get("no_eval", "low-risk"))
        pay = p["payload"]
        e = self.engine
        cases = e.evals.cases_for(skill=pay["skill"], task_type=pay.get("task_type"))
        cases = [c for c in cases if c.get("source") != p.get("run_id")]
        # the regression set comes first: cases this skill once passed must keep passing
        current = e.skills.get(pay["skill"])
        must = list((current.stats.get("must_pass") or []) if current else [])
        cases.sort(key=lambda c: c.get("id") not in must)
        # as many cases as the plug-in gate takes: with ten, a tenth of them flaky, a harmful edit got through
        # about one time in five; with twenty, one in twenty-five (benchmarks/gate_sim.py)
        admission = cases[:max(int(self.cfg.get("gate_cases", 20)), len(must))]
        if not admission or str(self.cfg.get("gate", "eval")) != "eval":
            if policy == "manual":
                return "pending", "no eval cases to validate on; waiting for a person", {}
            return "accepted", "no eval cases: committed as a provisional version (rollback-ready)", {}
        tol = float(self.cfg.get("tolerance", 0.0))
        dev, held = split(admission, float(self.cfg.get("holdout", 0.0)))
        if current is None:
            return "rejected", f"no skill {pay['skill']} to compare the edit with", {}
        base_graph, base_doc = current.skill_graph(), current.doc
        base = e.evals.baseline(dev, graph=base_graph, doc=base_doc)  # reused across edits of one version
        noise = None
        for _ in range(int(self.cfg.get("noise_runs", 0) or 0)):  # the baseline against itself: the noise floor
            again = e.evals.run_cases(dev, graph=base_graph, doc=base_doc)
            moved = [abs((a["score"] or 0) - (b["score"] or 0)) for a, b in zip(base["results"], again["results"])]
            noise = max(noise or 0.0, sum(moved) / len(moved) if moved else 0.0)
        # each version runs with the documentation it carries (the candidate's will be its version's)
        cand = e.evals.run_cases(dev, graph=graph, doc=doc)
        verdict = compare(base, cand, tolerance=tol, noise=noise)
        gate = {k: verdict[k] for k in ("cases", "baseline", "candidate", "regressed", "coverage", "flags",
                                        "paired", "noise")}
        gate["baseline_cached"] = sum(1 for r in base["results"] if r.get("cached"))
        if verdict["verdict"] == "accepted" and held:  # stage two: cases the first stage never saw
            hb = e.evals.baseline(held, graph=base_graph, doc=base_doc)
            hc = e.evals.run_cases(held, graph=graph, doc=doc)
            second = compare(hb, hc, tolerance=tol)
            gate["holdout"] = {k: second[k] for k in ("verdict", "cases", "baseline", "candidate", "regressed",
                                                      "paired")}
            if second["verdict"] == "rejected":
                return "rejected", "held-out cases: " + second["reason"], gate
            base, cand = {"results": base["results"] + hb["results"]}, {"results": cand["results"] + hc["results"]}
        if verdict["verdict"] == "unscored":
            return ("pending" if policy == "manual" else "accepted"), verdict["reason"], gate
        if verdict["verdict"] == "accepted":
            passed = [c["id"] for c in cand["results"] if (c["score"] or 0) >= 1.0]
            gate["must_pass"] = sorted(set(must) | set(passed))
        return verdict["verdict"], verdict["reason"], gate

    def apply(self, p: dict[str, Any], ctx: "Ctx | None" = None) -> None:
        e = self.engine
        pay = p["payload"]
        if p["kind"] == "eval_add":
            e.evals.add_case(p["target"], {k: v for k, v in pay.items() if v is not None})
        elif p["kind"] == "playbook_add":
            e.playbook.add(pay.get("section", "strategy"), pay["text"], source=p.get("run_id") or "")
        elif p["kind"] == "skill_edit":
            cur = e.skills.get(pay["skill"])
            doc = pay["doc"] if "doc" in pay else (cur.doc if cur else "")
            must = (p.get("gate") or {}).get("must_pass")
            e.skills.add(pay["skill"], SkillGraph.from_dict(pay["graph"]), description=cur.description if cur else "",
                         doc=doc, status="provisional", source=f"learn:{p['id']}", refines=True,
                         meta={"must_pass": must} if must else None)
        elif p["kind"] == "skill_new":
            e.agent_crystallize_run(pay["run_id"], ctx)
        self._decide(p["id"], "applied", p.get("reason") or "", None)

    # == review ===================================================================================================
    def get(self, pid: str) -> dict[str, Any] | None:
        row = self.engine.store.one("SELECT * FROM proposals WHERE id=?", [pid])
        if row:
            for k in ("payload", "before", "gate"):
                row[k] = loads(row[k], {}) or {}
        return row

    def list(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if status:
            rows = self.engine.store.query("SELECT * FROM proposals WHERE status=? ORDER BY created DESC LIMIT ?",
                                           [status, limit])
        else:
            rows = self.engine.store.query("SELECT * FROM proposals ORDER BY created DESC LIMIT ?", [limit])
        for row in rows:
            for k in ("payload", "before", "gate"):
                row[k] = loads(row[k], {}) or {}
        return rows

    def rejected(self, target: str) -> list[dict[str, Any]]:
        return [p for p in self.list("rejected", 200) if p["target"] == target][:5]

    def accept(self, pid: str) -> dict[str, Any]:
        p = self.get(pid)
        if p is None:
            raise KeyError(f"no proposal {pid!r}")
        if p["status"] not in ("pending", "rejected"):
            raise ValueError(f"proposal {pid} is already {p['status']}")
        self._decide(pid, "accepted", "accepted by a person", None)
        self.engine.journal.write("approve", "proposal", pid, reason="accepted by a person",
                                  data={"kind": p["kind"], "target": p["target"]})
        self.apply(self.get(pid))  # type: ignore[arg-type]
        return self.get(pid)  # type: ignore[return-value]

    def reject(self, pid: str, reason: str = "rejected by a person") -> dict[str, Any]:
        p = self.get(pid)
        if p is None:
            raise KeyError(f"no proposal {pid!r}")
        if p["status"] == "applied":
            raise ValueError(f"proposal {pid} is already applied; roll the skill back instead")
        self._decide(pid, "rejected", reason, None)
        self.engine.journal.write("reject", "proposal", pid, reason=reason, data={"kind": p["kind"], "target": p["target"]})
        return self.get(pid)  # type: ignore[return-value]

    def _decide(self, pid: str, status: str, reason: str, gate: dict[str, Any] | None) -> None:
        values: dict[str, Any] = {"status": status, "decided": now()}
        if reason:
            values["reason"] = reason
        if gate is not None:
            values["gate"] = gate
        self.engine.store.update("proposals", {"id": pid}, values)

    @staticmethod
    def summary(report: dict[str, Any]) -> str:
        props = report.get("proposals") or []
        counts: dict[str, int] = defaultdict(int)
        for p in props:
            counts[p["status"]] += 1
        parts = [f"{report.get('feedback', 0)} feedback item(s)", f"{len(report.get('updates') or [])} statistic update(s)"]
        parts += [f"{n} {s}" for s, n in sorted(counts.items())]
        return "; ".join(parts)


def lesson_text(when: str, text: str) -> str:
    """A lesson as the playbook keeps it: the situation it is for leads, so a later task is matched to it by it."""
    when, text = " ".join(when.split()).rstrip(" .:;,"), " ".join(text.split())
    return f"[{clip(when, 200)}] {text}" if when else text


def outcome_from(realized: dict[str, Any]) -> Outcome:
    """Rebuild an :class:`Outcome` from a stored realized graph (for crystallizing a past run)."""
    graph = SkillGraph.from_dict(realized.get("graph") or {})
    states = {}
    for k, v in (realized.get("states") or {}).items():
        states[k] = OpState(**{f: v.get(f) for f in ("status", "output", "error", "attempts", "seconds", "note")
                               if v.get(f) is not None})
    return Outcome(realized.get("status") or "ok", realized.get("output"), graph, states,
                   realized.get("error") or "", realized.get("edits") or [])

