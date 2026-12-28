"""The SKILL graph: named, versioned graphs of operations the agent selects before it generates a new plan.

Lifecycle (like an HTN planner that learns methods from its own successful decompositions):

* ``provisional`` — crystallized from one verified run, imported, or a new version from the optimizer;
  selectable, but discounted until it proves itself;
* ``confirmed`` — succeeded ``promote_after`` times in later, fresh runs (or, with ``promote_by = "bound"``,
  once the Wilson lower bound of its success rate clears ``promote_target``: three lucky runs are not enough);
* ``retired`` — failed ``retire_after`` times in a row or was rejected; never selected. If an earlier
  version is still good, it becomes current again (a rollback is a pointer move, nothing is deleted).

Skills link to skills: ``uses`` (a ``skill`` op inside the graph), ``derived_from`` (crystallized while
another skill ran), ``refines`` (a new version of the same skill). A skill is matched by its description and by
the tasks it has solved (``examples``). Outcomes are counted per model: a skill
learned with one model can transfer badly to another, so a model with no record of its own sees it discounted.
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..prompts import ADDED
from ..stats import trust
from ..store import Store, loads
from ..util import clip, now, similarity, slugify, token_set, tokenize
from .ir import SkillGraph

STATUS_WEIGHT = {"confirmed": 1.0, "provisional": 0.85, "retired": 0.0}
GRAPH_FENCE = "neuronium-graph"
LEGACY_FENCE = "neurograd-graph"  # SKILL.md files written before the engine became Neuronium


@dataclass
class Skill:
    name: str
    version: int
    description: str
    status: str
    graph: dict[str, Any]
    doc: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    created: str = ""
    current: bool = True

    def reliability(self, model: str | None = None) -> float:
        """Laplace-smoothed success rate, preferring this model's own record."""
        per = (self.stats.get("by_model") or {}).get(model or "", None)
        if per and per.get("runs"):
            return (per.get("ok", 0) + 1) / (per["runs"] + 2)
        runs, ok = self.stats.get("runs", 0), self.stats.get("ok", 0)
        base = (ok + 1) / (runs + 2)
        return base * (0.8 if model and runs else 1.0)

    def skill_graph(self) -> SkillGraph:
        graph = SkillGraph.from_dict(self.graph)
        graph.by_hand = graph.by_hand or self.by_hand  # (a version made from one laid out by hand has it from there)
        return graph

    @property
    def by_hand(self) -> bool:
        """Whether a person laid out its steps (put together on the page, or brought from another tool)."""
        return self.source.split(":")[0] == "hand"

    def trust(self, target: float = 0.8) -> dict[str, Any]:
        """What its record says (``untested``, ``unproven``, ``proven``, ``failing``), from the bounds."""
        return trust(self.stats.get("ok", 0), self.stats.get("runs", 0), target=target)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "description": self.description,
                "status": self.status, "graph": self.graph, "doc": self.doc, "stats": self.stats,
                "source": self.source, "created": self.created, "current": self.current, "trust": self.trust()}


def _row(row: dict[str, Any] | None) -> Skill | None:
    if not row:
        return None
    return Skill(row["name"], int(row["version"]), row["description"] or "", row["status"] or "provisional",
                 loads(row["graph"], {}) or {}, row["doc"] or "", loads(row["stats"], {}) or {}, row["source"] or "",
                 row["created"] or "", bool(row["current"]))


_NAME = re.compile(r"[0-9a-zа-яё]+(?:-[0-9a-zа-яё]+){0,7}")
_HEAD = re.compile(r"^(.{3,160}?)(?::\s|\n)\s*\S")


def instruction(task: str) -> str:
    """The instruction of a task that carries its input inline — the part before the first ": " or line break
    ("Summarize these meeting notes: <the notes>") — or "" when the task has no such part. The input's words
    would otherwise decide whether two tasks look alike: two summaries of different notes share little more
    than the instruction."""
    m = _HEAD.match((task or "").strip())
    if not m or not 2 <= len(tokenize(m.group(1))) <= 12:
        return ""
    return m.group(1)


def same_instruction(a: str, b: str) -> float:
    """Similarity of two instructions when they say nearly the same thing (≥ 0.8), else 0: "Translate these
    notes" and "Summarize these notes" share two words of three, and must not count as the same request."""
    if not a or not b:
        return 0.0
    sim = similarity(a, b)
    return sim if sim >= 0.8 else 0.0


class SkillLibrary:
    def __init__(self, store: Store, *, promote_after: int = 2, retire_after: int = 3, embedder: Any = None,
                 promote_by: str = "count", promote_target: float = 0.6) -> None:
        self.store = store
        self.promote_after = promote_after
        self.promote_by = promote_by
        self.promote_target = promote_target
        self.retire_after = retire_after
        self.embedder = embedder
        self._words: dict[str, set[str]] = {}  # text → its stemmed words, for the texts the last match asked about

    # -- reading ----------------------------------------------------------------------------------------
    def get(self, name: str, version: int | None = None) -> Skill | None:
        if version is None:
            return _row(self.store.one("SELECT * FROM skills WHERE name=? AND current=1", [name]))
        return _row(self.store.one("SELECT * FROM skills WHERE name=? AND version=?", [name, int(version)]))

    def versions(self, name: str) -> list[Skill]:
        return [s for s in (_row(r) for r in self.store.query(
            "SELECT * FROM skills WHERE name=? ORDER BY version", [name])) if s]

    def list(self, status: str | None = None, *, all_versions: bool = False) -> list[Skill]:
        sql = "SELECT * FROM skills" + ("" if all_versions else " WHERE current=1")
        rows = [s for s in (_row(r) for r in self.store.query(sql + " ORDER BY name, version")) if s]
        return [s for s in rows if status is None or s.status == status]

    def names(self, *, include_retired: bool = False) -> list[str]:
        return [s.name for s in self.list() if include_retired or s.status != "retired"]

    def select(self, task: str, k: int = 5, *, exclude: Iterable[str] = (), model: str | None = None
               ) -> list[tuple[Skill, float]]:
        """Skills worth trying for ``task`` as (skill, rank), best first; see :meth:`match`."""
        return [(s, rank) for s, rank, _ in self.match(task, k, exclude=exclude, model=model)]

    def match(self, task: str, k: int = 5, *, exclude: Iterable[str] = (), model: str | None = None
              ) -> list[tuple[Skill, float, float]]:
        """(skill, rank, relevance) for ``task``, best rank first.

        *Relevance* — how well the skill's description, or a task it already solved, fits this one — decides
        whether a skill applies at all, so a threshold belongs on it. When this task and a solved one both carry
        their input inline ("Summarize these notes: …"), their instructions are compared, not their inputs. The *rank* (relevance × status ×
        reliability) only orders the skills that apply. Gating on the rank would keep a fresh provisional skill
        (status 0.85, reliability prior 0.5) below any useful threshold for all but a verbatim repeat of its
        task: it could never run again, so never earn its promotion.
        """
        skip = set(exclude)
        cands = [s for s in self.list() if s.status != "retired" and s.name not in skip]
        if not cands:
            return []
        scored = []
        for s, (rel, _, _) in zip(cands, self.relevances(task, cands)):
            if rel <= 0:
                continue
            score = rel * STATUS_WEIGHT.get(s.status, 0.5) * (0.5 + 0.5 * s.reliability(model))
            scored.append((s, round(score, 4), round(rel, 4)))
        scored.sort(key=lambda x: (-x[1], x[0].name))
        return scored[:k]

    def relevances(self, task: str, cands: list[Skill]) -> list[tuple[float, float, float | None]]:
        """(relevance, lexical, dense) of each candidate for ``task``; dense is None without an embedding model.

        Lexical: the best of the skill's text and the tasks it solved (by instruction when both carry their input
        inline). With an embedding model, relevance blends in the dense similarity but never falls below the
        lexical one."""
        return self.fits(task, cands)[0]

    def fits(self, task: str, cands: list[Skill]
             ) -> tuple[list[tuple[float, float, float | None]], list[float]]:
        """:meth:`relevances`, and how well the tasks each candidate already solved fit ``task`` (0 for a skill
        that has solved none), in one pass. Each text's words are kept for the next call, so a library asked
        again tokenizes only what changed: tokenizing every skill on every query was nine tenths of a search."""
        texts = [f"{s.name.replace('-', ' ')} {s.description} {clip(s.doc, 400)}" for s in cands]
        words = self._word_sets(texts + [ex for s in cands for ex in s.stats.get("examples") or []])
        head, mine = instruction(task), token_set(task)

        def overlap(text: str) -> float:  # util.similarity, with the task's words counted once
            other = words[text]
            return len(mine & other) / math.sqrt(len(mine) * len(other)) if mine and other else 0.0

        def fit(example: str) -> float:  # two "instruction: input" tasks are alike when their instructions are
            other = instruction(example) if head else ""
            return same_instruction(head, other) if other else overlap(example)

        solved = [max([fit(ex) for ex in s.stats.get("examples") or []], default=0.0) for s in cands]
        lex = [max(overlap(t), sv) for t, sv in zip(texts, solved)]
        if self.embedder is None or not cands:
            return [(lx, lx, None) for lx in lex], solved
        vecs = self.embedder.embed([task] + texts)
        q = vecs[0]
        sem = [max(0.0, sum(a * b for a, b in zip(q, v))) for v in vecs[1:]]
        return [(max(lx, 0.6 * lx + 0.4 * sm), lx, sm) for lx, sm in zip(lex, sem)], solved

    def _word_sets(self, texts: list[str]) -> dict[str, set[str]]:
        """The stemmed words of ``texts``: those of the texts asked about last time are reused, the rest are
        tokenized. Only this call's texts are kept, so the store never outgrows the library."""
        known = self._words
        self._words = got = {t: known[t] if t in known else token_set(t) for t in texts}
        return got

    # -- writing ------------------------------------------------------------------------------------------
    def unique_name(self, base: str) -> str:
        """A free name for a new skill: ``base`` as given when it is already a name (``count-lines-and-sum``,
        as a model proposes it), else a slug of it (a task's text, without what was added to it as it ran)."""
        given = (base or "").strip().lower()
        name = given if _NAME.fullmatch(given) else (slugify((base or "").split(ADDED)[0]) or "skill")
        if not self.store.one("SELECT 1 AS x FROM skills WHERE name=?", [name]):
            return name
        i = 2
        while self.store.one("SELECT 1 AS x FROM skills WHERE name=?", [f"{name}-{i}"]):
            i += 1
        return f"{name}-{i}"

    def add(self, name: str, graph: SkillGraph | dict[str, Any], *, description: str, doc: str = "",
            status: str = "provisional", source: str = "", derived_from: str | None = None,
            refines: bool = False, meta: dict[str, Any] | None = None) -> Skill:
        """Store a new version of ``name`` (version 1 for a new skill) and make it current.

        A new version does the same job as the one it replaces, so it keeps that version's ``examples`` — the
        tasks the skill solved, which later tasks are matched against — unless ``meta`` gives its own. Its
        record (runs, successes, status) starts afresh: an edited method earns its trust again. Without the
        examples, an edit could leave the skill matching only its own description, so the next similar task
        would plan from scratch and crystallize a duplicate."""
        graph = graph if isinstance(graph, SkillGraph) else SkillGraph.from_dict(graph)
        g = graph.to_dict()
        row = self.store.one("SELECT MAX(version) AS v FROM skills WHERE name=?", [name])
        version = int((row or {}).get("v") or 0) + 1
        stats = {"runs": 0, "ok": 0, "fail": 0, "streak_fail": 0, "by_model": {}, **(meta or {})}
        prev = self.get(name) if version > 1 else None
        for carried in ("examples", "acceptance", "io", "must_pass"):  # the job: what it solved, what done means
            if prev is not None and carried not in stats and prev.stats.get(carried):
                stats[carried] = copy.deepcopy(prev.stats[carried])
        with self.store.transaction() as db:
            db.db.execute("UPDATE skills SET current=0 WHERE name=?", [name])
            db.db.execute("INSERT INTO skills (name, version, description, status, graph, doc, stats, source, created, "
                          "current) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                          [name, version, clip(description, 500), status, json.dumps(g, ensure_ascii=False), doc,
                           json.dumps(stats, ensure_ascii=False), source, now()])
        for op in graph.every():
            if op.kind == "skill" and op.skill:
                self.link(name, op.skill, "uses")
        if derived_from:
            self.link(name, derived_from, "derived_from")
        if refines and version > 1:
            self.link(name, name, "refines")
        return self.get(name)  # type: ignore[return-value]

    def link(self, src: str, dst: str, kind: str) -> None:
        self.store.execute("INSERT OR IGNORE INTO skill_edges (src, dst, type) VALUES (?, ?, ?)", [src, dst, kind])

    def record(self, name: str, version: int, *, ok: bool, score: float | None = None, model: str | None = None,
               task: str | None = None, was: tuple[bool, float | None] | None = None) -> str | None:
        """Count an outcome; returns a status change (``confirmed``/``retired``) when one happened.

        ``was=(ok, score)`` names the count an earlier verdict on the same run already made: the new verdict
        replaces it (a person's feedback overrides the agent's own check; it is not a second run)."""
        skill = self.get(name, version)
        if skill is None:
            return None
        st = dict(skill.stats)
        flipped = was is not None and bool(was[0]) != ok
        if was is None:
            st["runs"] = st.get("runs", 0) + 1
            st["ok" if ok else "fail"] = st.get("ok" if ok else "fail", 0) + 1
            st["streak_fail"] = 0 if ok else st.get("streak_fail", 0) + 1
        elif flipped:
            old = "ok" if was[0] else "fail"
            st[old] = max(0, st.get(old, 0) - 1)
            st["ok" if ok else "fail"] = st.get("ok" if ok else "fail", 0) + 1
            st["streak_fail"] = 0 if ok else st.get("streak_fail", 0) + 1
        n = max(1, st.get("runs", 1))
        if score is not None:
            st["last_score"] = round(float(score), 3)
            if was is not None and was[1] is not None:
                st["avg_score"] = round((st.get("avg_score") or 0.0) + (float(score) - float(was[1])) / n, 3)
            elif was is None:
                st["avg_score"] = round(((st.get("avg_score") or 0.0) * (n - 1) + float(score)) / n, 3)
        if ok and task:  # tasks a skill solved are what later tasks are matched against
            st["examples"] = [t for t in (st.get("examples") or []) if t != task][-9:] + [clip(task, 300)]
        if model and (was is None or flipped):
            per = dict((st.get("by_model") or {}).get(model) or {})
            if was is None:
                per["runs"] = per.get("runs", 0) + 1
            per["ok"] = max(0, per.get("ok", 0) + (1 if ok else -1 if was is not None else 0))
            st.setdefault("by_model", {})[model] = per
        change = None
        status = skill.status
        if self.promote_by == "bound":
            earned = trust(st.get("ok", 0), st.get("runs", 0), target=self.promote_target)["label"] == "proven"
        else:
            earned = st.get("ok", 0) >= self.promote_after
        if status == "provisional" and ok and earned:
            status, change = "confirmed", "confirmed"
        elif status != "retired" and st["streak_fail"] >= self.retire_after:
            status, change = "retired", "retired"
        self.store.update("skills", {"name": name, "version": version}, {"stats": st, "status": status})
        if change == "retired" and skill.current:
            self._restore_previous(name, version)
        return change

    def set_acceptance(self, name: str, items: list[Any]) -> Skill | None:
        """Set what "done" means for a skill's job: its acceptance checklist (items as text or objects, "must:"
        and "want:" prefixes allowed). It belongs to the job, so later versions keep it."""
        skill = self.get(name)
        if skill is None:
            return None
        from ..checklist import Item  # items are stored in one shape: {text, must, check}

        st = dict(skill.stats)
        st["acceptance"] = [{k: v for k, v in Item.coerce(x, n).to_dict().items() if k in ("text", "must", "check")}
                            for n, x in enumerate(items, 1)]
        self.store.update("skills", {"name": skill.name, "version": skill.version}, {"stats": st})
        return self.get(skill.name, skill.version)

    def set_io(self, name: str, *, inputs: dict[str, str] | None = None, output: str | None = None,
               requires: list[str] | None = None) -> Skill | None:
        """Declare what a skill takes (input name → type), what it gives, and which skills it needs first
        (``requires`` edges of the skill graph). Unknown required skills are refused."""
        skill = self.get(name)
        if skill is None:
            return None
        unknown = [r for r in requires or [] if self.get(r) is None]
        if unknown:
            raise ValueError(f"no skill named {', '.join(map(repr, unknown))}")
        st = dict(skill.stats)
        io = dict(st.get("io") or {})
        if inputs is not None:
            io["inputs"] = {str(k): str(v or "text") for k, v in inputs.items()}
        if output is not None:
            io["output"] = str(output)
        st["io"] = io
        self.store.update("skills", {"name": skill.name, "version": skill.version}, {"stats": st})
        for dep in requires or []:
            if dep != skill.name:
                self.link(skill.name, dep, "requires")
        return self.get(skill.name, skill.version)

    def set_status(self, name: str, status: str, version: int | None = None) -> Skill | None:
        if status not in STATUS_WEIGHT:
            raise ValueError(f"unknown status {status!r}; use {', '.join(STATUS_WEIGHT)}")
        skill = self.get(name, version)
        if skill is None:
            return None
        self.store.update("skills", {"name": name, "version": skill.version}, {"status": status})
        if status == "retired" and skill.current:
            self._restore_previous(name, skill.version)
        return self.get(name, skill.version)

    def rollback(self, name: str) -> Skill | None:
        """Make the previous version current again (the newer one stays, not current)."""
        cur = self.get(name)
        if cur is None:
            return None
        prev = self.store.one("SELECT version FROM skills WHERE name=? AND version<? ORDER BY version DESC LIMIT 1",
                              [name, cur.version])
        if not prev:
            return None
        self._make_current(name, int(prev["version"]))
        return self.get(name)

    def _restore_previous(self, name: str, version: int) -> None:
        prev = self.store.one("SELECT version FROM skills WHERE name=? AND version<? AND status!='retired' "
                              "ORDER BY version DESC LIMIT 1", [name, version])
        if prev:
            self._make_current(name, int(prev["version"]))

    def _make_current(self, name: str, version: int) -> None:
        with self.store.transaction() as db:
            db.db.execute("UPDATE skills SET current=0 WHERE name=?", [name])
            db.db.execute("UPDATE skills SET current=1 WHERE name=? AND version=?", [name, version])

    def delete(self, name: str) -> int:
        n = len(self.versions(name))
        self.store.execute("DELETE FROM skills WHERE name=?", [name])
        self.store.execute("DELETE FROM skill_edges WHERE src=? OR dst=?", [name, name])
        return n

    # -- the skill graph as a whole -------------------------------------------------------------------
    def edges(self) -> list[dict[str, Any]]:
        return self.store.query("SELECT src, dst, type FROM skill_edges ORDER BY src, dst")

    def mermaid(self) -> str:
        skills = self.list()
        alias = {s.name: f"k{i}" for i, s in enumerate(skills)}
        lines = ["graph LR"]
        for s in skills:
            ops = len(s.graph.get("ops") or [])
            lines.append(f'  {alias[s.name]}["{s.name} v{s.version} · {s.status} · {ops} ops"]')
        for e in self.edges():
            if e["src"] in alias and e["dst"] in alias and e["src"] != e["dst"]:
                lines.append(f"  {alias[e['src']]} -->|{e['type']}| {alias[e['dst']]}")
        return "\n".join(lines)

    # -- SKILL.md files ------------------------------------------------------------------------------------
    def export_md(self, name: str, folder: str | Path) -> Path:
        skill = self.get(name)
        if skill is None:
            raise KeyError(f"no skill named {name!r}")
        folder = Path(folder) / skill.name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "SKILL.md"
        front = (f"---\nname: {skill.name}\ndescription: {skill.description}\nversion: {skill.version}\n"
                 f"status: {skill.status}\n---\n\n")
        body = (skill.doc.strip() or f"# {skill.name}\n\n{skill.description}") + "\n\n"
        accept = ""
        if skill.stats.get("acceptance"):
            lines = []
            for it in skill.stats["acceptance"]:
                if isinstance(it, dict):
                    text = str(it.get("text") or "")
                    lines.append(f"- [{'must' if it.get('must', True) else 'want'}] {text}"
                                 + (f" `{json.dumps(it['check'], ensure_ascii=False)}`" if it.get("check") else ""))
                else:
                    lines.append(f"- {it}")
            accept = ACCEPT_HEAD + "\n\n" + "\n".join(lines) + "\n\n"
        graph = f"```{GRAPH_FENCE}\n{json.dumps(skill.graph, ensure_ascii=False, indent=1)}\n```\n"
        path.write_text(front + body + accept + graph, encoding="utf-8")
        return path

    def import_md(self, path: str | Path, *, status: str = "provisional") -> Skill:
        """Import a SKILL.md: ours (with a graph block) or a plain instruction skill (Agent Skills format)."""
        p = Path(path)
        if p.is_dir():
            p = p / "SKILL.md"
        text = p.read_text(encoding="utf-8")
        meta: dict[str, str] = {}
        body = text
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
        if m:
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"\'')
            body = m.group(2)
        gm = re.search(rf"```(?:{GRAPH_FENCE}|{LEGACY_FENCE})\s*\n(.*?)```", body, re.S)
        if gm:
            graph = SkillGraph.from_dict(json.loads(gm.group(1)))
            body = (body[:gm.start()] + body[gm.end():]).strip()
        else:  # an instruction skill: the doc guides one reasoning step over the task
            graph = SkillGraph.single("{{task}}")
        acceptance, body = _acceptance(body)
        name = slugify(meta.get("name") or p.parent.name or p.stem)
        description = meta.get("description") or clip(body.strip().splitlines()[0] if body.strip() else name, 200)
        return self.add(name, graph, description=description, doc=body.strip(), status=status,
                        source=f"import:{p.name}", meta={"acceptance": acceptance} if acceptance else None)


ACCEPT_HEAD = "## Acceptance"


def _acceptance(body: str) -> tuple[list[dict[str, Any]], str]:
    """The "## Acceptance" list of a SKILL.md (``- [must] text`` / ``- [want] text``, an optional rule in
    backticks) and the body without it."""
    m = re.search(rf"^{re.escape(ACCEPT_HEAD)}\s*\n(.*?)(?=^#|^```|\Z)", body, re.S | re.M)
    if not m:
        return [], body
    items: list[dict[str, Any]] = []
    for line in m.group(1).splitlines():
        lm = re.match(r"^\s*[-*]\s*(?:\[(must|want)\]\s*)?(.*?)\s*(?:`(\{.*\})`)?\s*$", line)
        if not lm or not lm.group(2):
            continue
        check = None
        if lm.group(3):
            try:
                check = json.loads(lm.group(3))
            except json.JSONDecodeError:
                check = None
        items.append({"text": lm.group(2), "must": lm.group(1) != "want", "check": check})
    return items, (body[:m.start()] + body[m.end():]).strip()
