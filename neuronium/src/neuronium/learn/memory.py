"""Three small memories the learner writes and the agent reads: feedback, the playbook and case memory.

* **Feedback** — a person's (or a check's) verdict on a run or one of its operations: a rating, a comment,
  a correction. Ratings are normalized to a reward in [0, 1].
* **Playbook** — lessons as itemized bullets with ``helpful``/``harmful`` counters (ACE). It is only ever
  changed by deterministic merges of single items — never rewritten as a whole, which collapses it. A new
  lesson close to an existing one strengthens that one instead of duplicating it; items whose harm outweighs
  their help retire themselves.
* **Cases** — every finished run as (task, approach, outcome, score): similar past successes show the way,
  similar failures warn (case-based reasoning, Memento). A person's verdict has the last word on a case.
"""
from __future__ import annotations

from typing import Any, Iterable

from .. import prompts
from ..store import Store
from ..util import clip, new_id, now, similarity

SECTIONS = ("strategy", "pitfall", "tool", "format")


# --- feedback --------------------------------------------------------------------------------------------

def reward_of(rating: Any) -> float:
    """``+``/``good``/``1`` → 1.0, ``-``/``bad``/``-1`` → 0.0, ``0`` or none → 0.5, 2…5 stars → 0.25…1."""
    if rating is None or rating == "":
        return 0.5
    if isinstance(rating, str):
        r = rating.strip().lower()
        if r in ("+", "good", "yes", "ok", "up", "👍", "хорошо", "да"):
            return 1.0
        if r in ("-", "bad", "no", "down", "👎", "плохо", "нет"):
            return 0.0
    try:
        value = float(rating)
    except (TypeError, ValueError):
        raise ValueError(f"cannot read the rating {rating!r}: use +, -, -1..1 or 1..5") from None
    if value in (-1.0, 0.0, 1.0):
        return (value + 1) / 2
    if 1 <= value <= 5:
        return (value - 1) / 4
    if 0 <= value <= 1:
        return value
    raise ValueError(f"rating {rating!r} is out of range: use +, -, -1..1 or 1..5")


class Feedback:
    def __init__(self, store: Store) -> None:
        self.store = store

    def add(self, run_id: str, *, rating: Any = None, comment: str = "", correction: str = "",
            node: str | None = None, source: str = "user") -> dict[str, Any]:
        reward = reward_of(rating) if rating is not None and rating != "" else (0.0 if correction else 0.5)
        fid = new_id("fb")
        row = {"id": fid, "run_id": run_id, "node": node, "rating": reward, "comment": comment or "",
               "correction": correction or "", "source": source, "ts": now(), "used": 0}
        self.store.insert("feedback", row)
        return row

    def pending(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id:
            return self.store.query("SELECT * FROM feedback WHERE used=0 AND run_id=? ORDER BY ts", [run_id])
        return self.store.query("SELECT * FROM feedback WHERE used=0 ORDER BY ts")

    def of_run(self, run_id: str) -> list[dict[str, Any]]:
        return self.store.query("SELECT * FROM feedback WHERE run_id=? ORDER BY ts", [run_id])

    def mark_used(self, fid: str) -> None:
        self.store.update("feedback", {"id": fid}, {"used": 1})

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.query("SELECT * FROM feedback ORDER BY ts DESC LIMIT ?", [limit])


# --- the playbook ------------------------------------------------------------------------------------------

class Playbook:
    def __init__(self, store: Store, *, dedup: float = 0.8, retire_margin: int = 3) -> None:
        self.store = store
        self.dedup = dedup
        self.retire_margin = retire_margin

    def add(self, section: str, text: str, *, source: str = "") -> tuple[str, bool]:
        """Merge one lesson: ``(id, created)``; a near-duplicate strengthens the existing item."""
        section = section if section in SECTIONS else "strategy"
        text = " ".join(text.split())
        if not text:
            raise ValueError("an empty lesson")
        for item in self.list():
            if similarity(item["text"], text) >= self.dedup:
                self.store.execute("UPDATE playbook SET helpful=helpful+1, updated=? WHERE id=?", [now(), item["id"]])
                return item["id"], False
        pid = "pb-" + new_id("x")[2:10]
        ts = now()
        self.store.insert("playbook", {"id": pid, "section": section, "text": clip(text, 600), "helpful": 0,
                                       "harmful": 0, "status": "active", "source": source, "created": ts,
                                       "updated": ts})
        return pid, True

    def get(self, pid: str) -> dict[str, Any] | None:
        return self.store.one("SELECT * FROM playbook WHERE id=?", [pid])

    def list(self, status: str | None = "active") -> list[dict[str, Any]]:
        if status:
            return self.store.query("SELECT * FROM playbook WHERE status=? ORDER BY created", [status])
        return self.store.query("SELECT * FROM playbook ORDER BY created")

    def select(self, task: str, k: int = 6, *, min_relevance: float = 0.15) -> list[dict[str, Any]]:
        """The lessons that bear on ``task``, most relevant and most trusted first.

        A lesson learned from a run speaks for tasks like that run's: its relevance is the task's similarity to
        the run's task, or half its similarity to the lesson's own text, whichever is higher, and one below
        ``min_relevance`` stays out. A rule a person wrote (from the CLI or the API) applies everywhere."""
        items = self.list()
        runs = [i["source"] for i in items if str(i.get("source") or "").startswith("run_")]
        origins = {r["id"]: r["task"] or "" for r in self.store.query(
            f"SELECT id, task FROM runs WHERE id IN ({','.join('?' * len(runs))})", runs)} if runs else {}
        scored = []
        for i in items:
            source = str(i.get("source") or "")
            if not source.startswith("run_"):
                relevance = 1.0
            else:
                relevance = max(similarity(task, origins.get(source, "")), 0.5 * similarity(task, i["text"]))
                if relevance < min_relevance:
                    continue
            trust = (i["helpful"] + 1) / (i["helpful"] + i["harmful"] + 2)
            scored.append((relevance * trust, i))
        scored.sort(key=lambda x: (-x[0], x[1]["created"]))
        return [i for _, i in scored[:k]]

    @staticmethod
    def render(items: Iterable[dict[str, Any]]) -> str:
        return "\n".join(f"[{i['id']}] ({i['section']}) {i['text']}" for i in items)

    def mark(self, ids: Iterable[str], *, helpful: bool, was: bool | None = None) -> list[str]:
        """Count whether the lessons in a run's context helped; retire those that keep hurting.

        ``was`` is the verdict already counted for the same run: repeated, nothing changes; changed, the
        count moves from one column to the other."""
        retired: list[str] = []
        if was is not None and was == helpful:
            return retired
        col = "helpful" if helpful else "harmful"
        undo = "harmful" if helpful else "helpful"
        for pid in ids:
            if was is not None:
                self.store.execute(f"UPDATE playbook SET {undo}=MAX(0, {undo}-1) WHERE id=?", [pid])
            self.store.execute(f"UPDATE playbook SET {col}={col}+1, updated=? WHERE id=?", [now(), pid])
            item = self.get(pid)
            if item and item["status"] == "active" and item["harmful"] >= item["helpful"] + self.retire_margin:
                self.store.update("playbook", {"id": pid}, {"status": "retired", "updated": now()})
                retired.append(pid)
        return retired

    def set_status(self, pid: str, status: str) -> bool:
        if not self.get(pid):
            return False
        self.store.update("playbook", {"id": pid}, {"status": status, "updated": now()})
        return True

    def export(self) -> list[dict[str, Any]]:
        """Every lesson, retired ones too, with its counters: what :meth:`load` takes in another workspace."""
        keys = ("id", "section", "text", "helpful", "harmful", "status", "source", "created", "updated")
        return [{k: i.get(k) for k in keys} for i in self.list(None)]

    def load(self, items: Iterable[dict[str, Any]], *, source: str) -> int:
        """Take in lessons exported from another workspace, with their ids, counters and status; ``source`` says
        where they came from. A lesson from elsewhere has no run here to be similar to, so it applies to every
        task, as a person's rule does, and its counters keep its trust. An id already here is left as it is.
        Returns how many were taken in."""
        if not source or source.startswith("run_"):
            raise ValueError("a loaded lesson's source names where it came from, not a run of this workspace")
        taken = 0
        for i in items:
            text = " ".join(str(i.get("text") or "").split())
            pid = str(i.get("id") or "")
            if not text or not pid.startswith("pb-") or self.get(pid):
                continue
            ts = now()
            self.store.insert("playbook", {
                "id": pid, "section": i.get("section") if i.get("section") in SECTIONS else "strategy",
                "text": clip(text, 600), "helpful": max(0, int(i.get("helpful") or 0)),
                "harmful": max(0, int(i.get("harmful") or 0)),
                "status": "retired" if i.get("status") == "retired" else "active", "source": source,
                "created": str(i.get("created") or ts), "updated": ts})
            taken += 1
        return taken


# --- case memory ---------------------------------------------------------------------------------------------

def asked(task: Any) -> str:
    """A task as it is told from others: without case and spacing."""
    return " ".join(str(task or "").casefold().split())


class Cases:
    def __init__(self, store: Store) -> None:
        self.store = store
        store.ensure_columns("cases", {"person": "TEXT", "said": "TEXT"})

    def add(self, run_id: str, task: str, task_type: str, *, summary: str, outcome: str,
            score: float | None = None, person: str = "") -> str:
        """``person``: whose run it was, when an AI employee did it for somebody: it is a case for them alone
        (NG-1307), since it holds their words."""
        cid = new_id("case")
        self.store.insert("cases", {"id": cid, "run_id": run_id, "task": clip(task, 2000), "task_type": task_type,
                                    "summary": clip(summary, 1500), "outcome": outcome, "score": score,
                                    "created": now(), "person": person or None})
        return cid

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self.store.one("SELECT * FROM cases WHERE run_id=?", [run_id])

    def judge(self, run_id: str, *, reward: float, comment: str = "", correction: str = "", node: str | None = None,
              learned: bool = True) -> bool:
        """A person's verdict on the run a case is of; False when it left none. What they said stands beside what was
        done, and a corrected answer in place of the wrong one, so the next similar task is shown the right one. A later
        verdict on the same run takes the place of the earlier. ``learned`` False: see ``Engine.remember_verdict``."""
        case = self.get(run_id)
        if case is None:
            return False
        said = prompts.judged(reward, clip(comment, 200), clip(correction, 300), node,
                              learned=learned or bool(case["person"]))
        if said:
            how, _, result = str(case["summary"] or "").partition(" | result: ")
            said = f"{clip(how, 120)} | {said}" + (f" | result: {result}" if result and (node or not correction) else "")
        self.store.update("cases", {"run_id": run_id}, {
            "outcome": "ok" if reward >= 0.5 else "failed", "score": reward, "said": said or None})
        return True

    def similar(self, task: str, k: int = 3, *, exclude: str | Iterable[str] | None = None, limit: int = 5000,
                person: str = "", unseen: str = "") -> list[dict[str, Any]]:
        """The cases most like a task. ``person``: whose run it is; ``unseen``: a task asked as if for the first time
        (a case of an evaluation), whose own past answers are left out; ``exclude``: runs whose cases are not told."""
        rows = self.store.query("SELECT * FROM cases WHERE person IS NULL OR person=? ORDER BY created DESC LIMIT ?",
                                [person, limit])
        scored, unseen = [], asked(clip(unseen, 2000))
        out_of = {exclude} if isinstance(exclude, str) else set(exclude or ())
        for r in rows:
            if r["run_id"] in out_of or (unseen and asked(r["task"]) == unseen):
                continue
            s = similarity(task, r["task"])
            if s >= 0.3:
                scored.append((s, r))
        scored.sort(key=lambda x: (-x[0], x[1]["created"]))
        out = [r for _, r in scored[:k]]
        for r, (s, _) in zip(out, scored):
            r["similarity"] = round(s, 3)
        return out

    @staticmethod
    def render(cases: Iterable[dict[str, Any]]) -> str:
        lines = []
        for c in cases:
            mark = "✓" if c["outcome"] == "ok" else "✗"
            score = f" {c['score']:.2f}" if isinstance(c.get("score"), (int, float)) else ""
            what = clip(c["said"], 700) if c.get("said") else clip(c["summary"], 300)
            lines.append(f"- {mark}{score} {clip(c['task'], 160)} → {what}")
        return "\n".join(lines)
