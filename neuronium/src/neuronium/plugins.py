"""Plug-ins: how the other frameworks of the Neurograd family attach to Neuronium.

Neuronium never imports them. A plug-in is any object with the right methods (a structural protocol), named in
the config::

    "plugins": {"fewshot": {"use": "syntropy.fewshot:FewShotCompiler", "options": {"k": 4}}}

Two roles exist:

* an **Adapter** (Syntropy) learns from the decision journal: ``compile(entries)`` returns an artifact
  (``neurograd.artifact/1``), and ``apply(artifact, request)`` changes a model request with it — adds few-shot
  examples, a prompt pack, or routes to a fine-tuned model;
* a **Simulator** (Pygmalion) predicts how a persona would judge results: ``predict(persona, as_of,
  candidates)`` returns, per candidate, a probability with reasons or an abstention, and ``simulate(persona,
  as_of, app)`` returns a trace and a report.

Nothing a plug-in produces goes live by itself. ``submit`` stores an artifact as ``pending``; ``admit`` runs it
through the gate — the contract, the provenance rule, and the same eval comparison a learned skill edit
passes, plus every extra check registered in ``Plugins.checks`` (the security suite registers itself there) —
and only then is it ``active``. ``rollback`` takes it out of service. Every step is a journal entry.

Adapters never touch the yardstick: requests whose purpose belongs to the critic or the learner (verification,
judging, checklists, textual gradients) reach the model unchanged. By default an artifact applies only to the
worker's answers (not JSON calls, not the planner's, the extractor's or the summarizer's); its manifest may name
other purposes in ``applies_to.purposes``, and narrow it to task types (``applies_to.task_types``) or to the steps
of named skills (``applies_to.skills``). A plug-in that raises is logged and skipped; it never breaks a run.

A plug-in whose constructor takes ``root`` gets the project folder, so relative paths in its options resolve
there and not wherever the process was started. One whose constructor names ``retriever`` gets the host's search for its own data
(``Engine.passages``: the Retriever of ``neurograd.retrieval/1``), kept apart from the data graph.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import json
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

from .contracts import ARTIFACT, validate
from .gate import compare
from .models.base import Message, ModelRequest
from .models.router import role_of
from .store import loads
from .util import clip, now

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine
    from .runctx import Ctx

ADAPTER_KINDS = ("fewshot-pack", "prompt-pack", "router", "lora", "model")
LEARNED_KINDS = ADAPTER_KINDS  # artifacts that would train on the journal: the provenance rule applies
PROTECTED_ROLES = ("critic", "learner")
PROTECTED_PREFIXES = ("checklist", "eval", "security")
VERDICTS = ("accept", "reject", "edit", "rate", "redo")  # decisions about a result: what an adapter learns from


@runtime_checkable
class Adapter(Protocol):
    name: str

    def compile(self, entries: list[dict[str, Any]]) -> dict[str, Any]: ...

    def apply(self, artifact: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class Simulator(Protocol):
    name: str

    def predict(self, persona: str, as_of: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    def simulate(self, persona: str, as_of: str, app: dict[str, Any]) -> dict[str, Any]: ...


def role_kind(obj: Any) -> str | None:
    if isinstance(obj, Adapter):
        return "adapter"
    if isinstance(obj, Simulator):
        return "simulator"
    return None


def journal_digest(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The ``journal`` block of an artifact manifest for the entries it was compiled from."""
    blob = "\n".join(json.dumps(e, sort_keys=True, ensure_ascii=False) for e in entries)
    return {"entries": len(entries), "first": entries[0]["id"] if entries else None,
            "last": entries[-1]["id"] if entries else None,
            "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "ids": [str(e["id"]) for e in entries if e.get("id")],
            "origins": sorted({str(e.get("origin")) for e in entries if e.get("origin")})}


def adaptable(purpose: str, json_mode: bool, fits: dict[str, Any] | None = None) -> bool:
    """Whether an artifact may change a request: never the critic's or the learner's; the purposes its manifest
    names; otherwise only the worker's answers (a JSON call returns a format of its own)."""
    role = role_of(purpose)
    if role in PROTECTED_ROLES or purpose.startswith(PROTECTED_PREFIXES):
        return False
    named = (fits or {}).get("purposes")
    if named:
        return purpose in named
    return role == "worker" and not json_mode


class Plugins:
    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self.loaded: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        # extra admission checks: fn(artifact, baseline_ids, candidate_ids) -> {"ok": bool | None, "reason": str, ...};
        # static ones read the manifest only and run first, offline too; the others measure with the model
        self.static_checks: dict[str, Callable[[dict[str, Any], list[str], list[str]], dict[str, Any]]] = {}
        self.checks: dict[str, Callable[[dict[str, Any], list[str], list[str]], dict[str, Any]]] = {}
        for name, spec in (engine.workspace.config.get("plugins") or {}).items():
            self.load(name, spec)

    # -- loading -------------------------------------------------------------------------------------------
    def load(self, name: str, spec: Any) -> Any | None:
        """Load a plug-in from ``{"use": "module:attr", "options": {...}}`` (or an object); returns it or None."""
        try:
            if isinstance(spec, dict) and "use" in spec:
                module, _, attr = str(spec["use"]).partition(":")
                target = getattr(importlib.import_module(module), attr or "plugin")
                options = dict(spec.get("options") or {})
                if isinstance(target, type) or (callable(target) and role_kind(target) is None):
                    if "root" not in options and _takes(target, "root"):  # relative paths resolve in the project
                        options["root"] = str(self.engine.workspace.project_root)
                    if "retriever" not in options and _takes(target, "retriever", named=True):
                        options["retriever"] = self.engine.passages  # its own data, searched by the host
                    obj = target(**options)  # a class or a factory function
                else:
                    obj = target  # a ready object
            else:
                obj = spec
            if role_kind(obj) is None:
                raise TypeError("it is neither an Adapter (compile, apply) nor a Simulator (predict, simulate)")
        except Exception as exc:  # a broken plug-in is reported, never fatal
            self.errors[name] = f"{type(exc).__name__}: {exc}"
            self.engine.events.emit(None, "plugin.error", plugin=name, error=self.errors[name])
            return None
        self.loaded[name] = obj
        self.errors.pop(name, None)
        return obj

    def describe(self) -> list[dict[str, Any]]:
        out = [{"name": n, "role": role_kind(o), "class": type(o).__name__, "ok": True} for n, o in self.loaded.items()]
        out += [{"name": n, "role": None, "error": err, "ok": False} for n, err in self.errors.items()]
        return out

    def _plugin_of(self, artifact: dict[str, Any]) -> Any | None:
        row = self.engine.store.one("SELECT plugin FROM artifacts WHERE id=?", [artifact["id"]])
        name = (row or {}).get("plugin") or artifact.get("producer", {}).get("component")
        return self.loaded.get(str(name)) if name else None

    # -- artifacts ---------------------------------------------------------------------------------------------
    def get(self, aid: str) -> dict[str, Any] | None:
        row = self.engine.store.one("SELECT * FROM artifacts WHERE id=?", [aid])
        if row:
            row["manifest"] = loads(row["manifest"], {}) or {}
            row["gate"] = loads(row["gate"], {}) or {}
        return row

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT id FROM artifacts", []
        if status:
            sql, params = sql + " WHERE status=?", [status]
        return [self.get(r["id"]) for r in self.engine.store.query(sql + " ORDER BY created, rowid", params)]  # type: ignore[misc]

    def active(self) -> list[dict[str, Any]]:
        return self.list("active")

    def compile(self, plugin: str, **filters: Any) -> dict[str, Any]:
        """Ask an Adapter to compile the effective journal entries (``filters`` narrow them) and submit the
        artifact it returns. Entries a person did not make are left out unless ``origin`` asks for them, and so
        are entries that are not verdicts about a result (admissions, rollbacks, decisions) unless ``actions`` does,
        and entries about anything but a run (a process version, an experiment) unless ``target_kind`` does."""
        obj = self.loaded.get(plugin)
        if not isinstance(obj, Adapter):
            raise KeyError(f"no adapter plug-in named {plugin!r}")
        filters.setdefault("origin", "human")
        filters.setdefault("actions", list(VERDICTS))
        filters.setdefault("target_kind", "run")
        entries = self.engine.journal.query(effective=True, **filters)
        manifest = obj.compile(entries)
        return self.submit(manifest, plugin=plugin)

    def submit(self, manifest: dict[str, Any], *, plugin: str | None = None) -> dict[str, Any]:
        """Store an artifact as ``pending`` after checking its manifest against ``artifact/1``."""
        problems = validate(manifest, ARTIFACT)
        if problems:
            raise ValueError("not a valid artifact manifest: " + "; ".join(problems[:5]))
        if self.engine.store.one("SELECT id FROM artifacts WHERE id=?", [manifest["id"]]):
            raise ValueError(f"artifact {manifest['id']} was already submitted")
        self.engine.store.insert("artifacts", {"id": manifest["id"], "kind": manifest["kind"],
                                               "plugin": plugin or manifest["producer"].get("component"),
                                               "manifest": manifest, "status": "pending", "gate": {},
                                               "created": now(), "decided": None})
        return self.get(manifest["id"])  # type: ignore[return-value]

    def admit(self, aid: str, *, force: bool = False, reason: str = "") -> dict[str, Any]:
        """Run the gate on a pending artifact; ``force`` is a person's override, recorded as such."""
        art = self.get(aid)
        if art is None:
            raise KeyError(f"no artifact {aid!r}")
        if art["status"] not in ("pending", "rejected", "rolled_back"):
            raise ValueError(f"artifact {aid} is already {art['status']}")
        if force:
            status, why, gate = "active", reason or "admitted by a person without the gate", {"forced": True}
        else:
            status, why, gate = self.gate(art)
        self.engine.store.update("artifacts", {"id": aid}, {"status": status, "gate": gate, "decided": now()})
        actor = self.engine.journal.actor if force else {"kind": "system", "id": "gate"}
        self.engine.journal.write("admit" if status == "active" else ("reject" if status == "rejected" else "decide"),
                                  "artifact", aid, actor=actor, reason=why, data={"status": status, "gate": gate})
        self.engine.events.emit(None, "plugin.admit", artifact=aid, status=status, reason=clip(why, 200))
        return {**self.get(aid), "reason": why}  # type: ignore[dict-item]

    def rollback(self, aid: str, reason: str = "rolled back by a person") -> dict[str, Any]:
        art = self.get(aid)
        if art is None:
            raise KeyError(f"no artifact {aid!r}")
        self.engine.store.update("artifacts", {"id": aid}, {"status": "rolled_back", "decided": now()})
        self.engine.journal.write("rollback", "artifact", aid, reason=reason)
        return self.get(aid)  # type: ignore[return-value]

    # -- the gate ------------------------------------------------------------------------------------------------
    def gate(self, art: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        e = self.engine
        manifest = art["manifest"]
        problems = validate(manifest, ARTIFACT)
        if problems:
            return "rejected", "the manifest breaks the contract: " + "; ".join(problems[:3]), {}
        block = manifest.get("journal") or {}
        origins = set(block.get("origins") or [])
        if block.get("ids"):  # the host's own journal says where the entries came from, not the plug-in
            found = {x["id"]: x for x in (e.journal.get(str(i)) for i in block["ids"]) if x}
            unknown = [str(i) for i in block["ids"] if str(i) not in found]
            if unknown:
                return "rejected", (f"it names {len(unknown)} journal entr{'y' if len(unknown) == 1 else 'ies'} this "
                                    f"workspace does not have ({', '.join(unknown[:3])})"), {}
            actual = {str(x.get("origin")) for x in found.values()}
            if actual - origins:
                return "rejected", (f"its manifest declares origins {sorted(origins)} but the entries it names are "
                                    f"{sorted(actual)}"), {}
            origins |= actual
        allow_sim = bool((e.workspace.config.get("learn") or {}).get("train_on_simulated", False))
        if manifest["kind"] in LEARNED_KINDS and "simulated" in origins and not allow_sim:
            return "rejected", ("compiled from simulated judgements: synthetic data does not train synthetic "
                                "(set learn.train_on_simulated to allow it inside a closed perimeter)"), {}
        before = [a["id"] for a in self.active() if a["id"] != art["id"]]
        after = before + [art["id"]]
        static: dict[str, Any] = {}
        for name, check in self.static_checks.items():  # what the manifest itself says: no model needed
            res = check(art, before, after)
            static[name] = res
            if res.get("ok") is False:
                return "rejected", f"{name}: {res.get('reason') or 'failed'}", {"checks": static}
        if manifest["kind"] in ADAPTER_KINDS and not isinstance(self._plugin_of(manifest), Adapter):
            return "pending", "its plug-in is not loaded here, so it cannot be measured", {"checks": static}
        if e.router.offline:
            return ("pending", "offline: an artifact that changes model requests cannot be measured without a model",
                    {"checks": static})
        cases = [c for suite in e.evals.suites() for c in e.evals.load(suite)][:int(e.workspace.config["learn"].get(
            "gate_cases", 20))]
        gate: dict[str, Any] = {}
        if cases:
            base = e.evals.run_cases_with(cases, {"_artifacts": before})
            cand = e.evals.run_cases_with(cases, {"_artifacts": after})
            verdict = compare(base, cand, tolerance=float(e.workspace.config["learn"].get("tolerance", 0.0)))
            gate = {k: verdict[k] for k in ("cases", "baseline", "candidate", "regressed", "coverage", "flags")}
            gate["applied"] = self._applied(cand, art["id"])
            if manifest["kind"] in ADAPTER_KINDS and not gate["applied"]:  # both arms ran the same requests
                return "pending", (f"it changed no model request on the {len(cases)} gate case(s), so the gate "
                                   "measured nothing; add eval cases it applies to, or admit it by hand once you "
                                   "have checked it"), gate
            if verdict["verdict"] != "accepted":
                return ("pending" if verdict["verdict"] == "unscored" else "rejected"), verdict["reason"], gate
        extra: dict[str, Any] = dict(static)
        for name, check in self.checks.items():
            res = check(art, before, after)
            extra[name] = res
            if res.get("ok") is False:
                return "rejected", f"{name}: {res.get('reason') or 'failed'}", {**gate, "checks": extra}
        gate["checks"] = extra
        if not cases:
            return "pending", "no eval cases to measure it on; admit it by hand once you have checked it", gate
        return "active", (f"admitted: {gate['baseline']:.2f} → {gate['candidate']:.2f} on {gate['cases']} case(s), "
                          f"{gate['applied']} of them changed by it"), gate

    def _applied(self, report: dict[str, Any], aid: str) -> int:
        """How many of a gate arm's cases the artifact changed a model request in (sub-runs included)."""
        n = 0
        for r in report.get("results") or []:
            if r.get("run_id") and any(ev["type"] == "plugin.applied" and ev["data"].get("artifact") == aid
                                       for ev in self.engine.events.of_tree(r["run_id"])):
                n += 1
        return n

    # -- at run time ------------------------------------------------------------------------------------------------
    def adapt(self, request: ModelRequest, ctx: "Ctx") -> ModelRequest:
        """Apply the active Adapter artifacts that fit this request. The yardstick is never adapted."""
        if role_of(request.purpose) in PROTECTED_ROLES or request.purpose.startswith(PROTECTED_PREFIXES):
            return request
        chosen = ctx.harness.get("_artifacts")
        arts = [a for a in (self.get(str(i)) for i in chosen)] if chosen is not None else self.active()
        if not arts:
            return request
        run = self.engine.runs.get(ctx.run_id) or {}
        current = request
        for art in arts:
            if art is None or art["kind"] not in ADAPTER_KINDS:
                continue
            manifest = art["manifest"]
            fits = manifest.get("applies_to") or {}
            if not adaptable(request.purpose, request.json, fits):
                continue
            if fits.get("task_types") and run.get("task_type") not in fits["task_types"]:
                continue
            if fits.get("skills") and not {str(s) for s in fits["skills"]} & set(ctx.skills):
                continue  # scoped to skills: only inside one of them (a planned step is in none)
            plugin = self._plugin_of(manifest)
            if not isinstance(plugin, Adapter):
                continue
            try:
                out = plugin.apply(manifest, _as_dict(current, run))
                changed = _from_dict(out, current)
            except Exception as exc:
                ctx.emit("plugin.error", plugin=art["plugin"], artifact=art["id"], error=clip(str(exc), 300))
                continue
            if _shape(changed) != _shape(current):  # only a request it actually changed counts as applied
                ctx.emit("plugin.applied", plugin=art["plugin"], artifact=art["id"], purpose=request.purpose)
            current = changed
        return current

    def simulator(self, plugin: str) -> Any:
        sim = self.loaded.get(plugin)
        if not isinstance(sim, Simulator):
            raise KeyError(f"no simulator plug-in named {plugin!r}")
        return sim

    def candidates(self, run_ids: list[str]) -> list[dict[str, Any]]:
        """Finished runs as candidates for a Simulator: id, task, output."""
        out = []
        for ref in run_ids:
            run = self.engine.runs.resolve(ref)
            if run is None:
                raise KeyError(f"no run {ref!r}")
            out.append({"id": run["id"], "run_id": run["id"], "task": run.get("task") or "",
                        "output": run.get("output") or ""})
        return out

    def predict(self, plugin: str, persona: str, as_of: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A Simulator's advisory verdicts on candidates; every one is journaled as ``simulated``, about the run it
        judges (none for a candidate that is no run), with the task and the output it saw: a synthetic verdict
        stays visible, so nothing compiled from it can pass for a person's. A new prediction by the same persona
        on the same run supersedes the earlier one."""
        sim = self.simulator(plugin)
        out = sim.predict(persona, as_of, candidates)
        by_id = {str(c.get("id")): c for c in candidates}
        for p in out:
            cand = by_id.get(str(p.get("id")), {})
            run_id = p.get("run_id") or cand.get("run_id")
            # without a run there is nothing to supersede (no filter would match every run's predictions)
            earlier = [x for x in self.engine.journal.query(target_kind="run", target_id=run_id, actions=["rate"],
                                                            origin="simulated", effective=True)
                       if (x.get("actor") or {}).get("id") == plugin
                       and (x.get("data") or {}).get("persona") == persona] if run_id else []
            self.engine.journal.write(
                "rate", "run", run_id, actor={"kind": "plugin", "id": plugin}, origin="simulated", run_id=run_id,
                task=cand.get("task"), output=cand.get("output"), rating=None if p.get("abstain") else p.get("p"),
                reason="; ".join(p.get("reasons") or []) or ("abstained: " + str(p.get("why") or "")
                                                             if p.get("abstain") else None),
                supersedes=earlier[-1]["id"] if earlier else None,
                data={"persona": persona, "as_of": as_of, "candidate": p.get("id")})
        return out

    def simulate(self, plugin: str, persona: str, as_of: str, app: dict[str, Any]) -> dict[str, Any]:
        """A Simulator walks an app (a flow of steps) as a persona; the report is journaled as ``simulated``."""
        sim = self.simulator(plugin)
        out = sim.simulate(persona, as_of, app)
        if not isinstance(out, dict):
            raise ValueError("a simulator returns {trace, report}")
        report = out.get("report") or {}
        name = str(app.get("name") or app.get("id") or "app")
        entry = self.engine.journal.write("rate", "process", name, actor={"kind": "plugin", "id": plugin},
                                          origin="simulated", reason=f"simulated walk of {name} as {persona}",
                                          data={"persona": persona, "as_of": as_of,
                                                "report": json.loads(json.dumps(report, default=str))})
        self.engine.events.emit(None, "plugin.simulated", plugin=plugin, persona=persona, app=name,
                                steps=len(out.get("trace") or []))
        return {**out, "journal": entry["id"]}


def _takes(target: Any, name: str, *, named: bool = False) -> bool:
    """Whether ``target`` accepts the keyword ``name`` (by name only, if ``named``; else through ``**kwargs`` too)."""
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    return name in params or (not named and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()))


def _shape(request: ModelRequest) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in request.messages]


def _as_dict(request: ModelRequest, run: dict[str, Any]) -> dict[str, Any]:
    return {"purpose": request.purpose, "role": request.role or role_of(request.purpose), "json": request.json,
            "task_type": run.get("task_type"), "task": run.get("task"),
            "messages": [{"role": m.role, "content": m.content} for m in request.messages]}


def _from_dict(out: Any, request: ModelRequest) -> ModelRequest:
    """Rebuild a request from a plug-in's answer, keeping what it may not change (tools, JSON mode, purpose)."""
    if not isinstance(out, dict) or not isinstance(out.get("messages"), list):
        raise ValueError("an adapter must return the request with its list of messages")
    msgs = []
    # tool calls and their results travel with their message: found again by role and content, wherever the
    # adapter moved them (few-shot examples are usually inserted before the conversation)
    keep = {(m.role, m.content): m for m in request.messages if m.tool_calls or m.tool_call_id or m.name}
    for m in out["messages"]:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("an adapter returned a message without a valid role")
        content = str(m.get("content") or "")
        old = keep.get((m["role"], content))
        msgs.append(Message(m["role"], content, old.tool_calls, old.tool_call_id, old.name) if old
                    else Message(m["role"], content))
    return dataclasses.replace(request, messages=msgs)  # the role's parameters travel with it
