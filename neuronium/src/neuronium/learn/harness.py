"""The self-harness: how the engine runs (plan or loop, reasoning strategy, depth, verification, how many
tools…) is itself learned, per task type.

Each task type keeps a small population of harness configurations ("arms"). A run picks one by UCB1; its
verified score (and later a person's rating) is the reward. Exploration adds a child arm that changes ONE
setting of a parent, the parent drawn in proportion to its mean reward and inversely to how many children it
already has (Darwin Gödel Machine archive sampling). A child that falls clearly below its parent after a fair
number of pulls is retired; the default arm never is. Single-setting edits, a noise margin and pruning are
what keep harness search from overfitting its own history.

Three refinements, each off by default and switched on in ``learn``:

* ``window`` — only the last N pulls of an arm count: models, tools and tasks drift, and a reward from a
  hundred runs ago describes a system that no longer exists (sliding-window UCB);
* pooling — an arm's estimate is shrunk toward what the same configuration earned in other task types (or, for
  a configuration seen nowhere else, toward this task type's mean), so a new arm is not judged on two pulls;
* ``cost_weight`` — tokens are a cost: utility = estimated reward − weight × the arm's share of the costliest
  arm's tokens per run.
"""
from __future__ import annotations

import math
import random
from typing import Any

from ..stats import trust
from ..store import Store, loads
from ..util import _stem, new_id, now, short_hash, tokenize

KNOBS: dict[str, list[Any]] = {
    "engine": ["plan", "loop"],
    "strategy": ["direct", "cot", "sc", "got", "heavy", "tot"],
    "k": [2, 3, 5],
    "verify": [True, False],
    "max_depth": [0, 1, 2],
    "tool_top_k": [6, 12, 20],
    "max_replans": [0, 1, 2],
    "use_memory": [True, False],
}

TASK_TYPES: dict[str, list[str]] = {
    "code": ["code", "bug", "function", "test", "refactor", "python", "javascript", "typescript", "repo", "compile",
             "stack", "traceback", "script", "class", "module", "код", "баг", "ошибк", "функци", "тест", "рефактор",
             "скрипт", "репозитор", "модул"],
    "research": ["research", "find", "compare", "source", "investigate", "survey", "market", "competitor",
                 "literature", "исследу", "найд", "сравн", "источник", "обзор", "рынок", "конкурент", "изучи"],
    "writing": ["write", "draft", "essay", "email", "letter", "post", "article", "rewrite", "summarize", "summary",
                "translate", "напиш", "состав", "письм", "стать", "пост", "перепиш", "резюм", "текст", "перевед"],
    "data": ["data", "csv", "table", "spreadsheet", "sql", "analyze", "analysis", "statistic", "chart", "metric",
             "данн", "таблиц", "анализ", "статистик", "график", "метрик", "выборк"],
    "ops": ["deploy", "server", "docker", "kubernetes", "install", "configure", "shell", "log", "pipeline",
            "backup", "деплой", "сервер", "установ", "настро", "лог", "развер", "бэкап"],
}
_TYPE_STEMS = {t: {_stem(w) for w in ws} for t, ws in TASK_TYPES.items()}


def classify(task: str) -> str:
    """A keyword classifier in English and Russian; ``general`` when nothing stands out."""
    words = [_stem(w) for w in tokenize(task)]
    scores = {t: sum(1 for w in words if any(w.startswith(s) or s.startswith(w) for s in stems if len(w) >= 3))
              for t, stems in _TYPE_STEMS.items()}
    best = max(scores.items(), key=lambda x: (x[1], -list(TASK_TYPES).index(x[0])))
    return best[0] if best[1] > 0 else "general"


class Harness:
    def __init__(self, store: Store, *, explore: bool = True, margin: float = 0.15, min_pulls: int = 5,
                 max_arms: int = 6, window: int = 0, cost_weight: float = 0.0, prior: float = 2.0) -> None:
        self.store = store
        self.explore = explore
        self.margin = margin
        self.min_pulls = min_pulls
        self.max_arms = max_arms
        self.window = int(window or 0)
        self.cost_weight = float(cost_weight or 0.0)
        self.prior = float(prior)
        store.execute("CREATE TABLE IF NOT EXISTS arm_pulls (arm_id TEXT, run_id TEXT, reward REAL, tokens INTEGER, "
                      "ts TEXT)")
        store.execute("CREATE INDEX IF NOT EXISTS arm_pulls_arm ON arm_pulls(arm_id)")

    classify = staticmethod(classify)

    def arms(self, task_type: str | None = None, *, status: str | None = "active") -> list[dict[str, Any]]:
        sql = "SELECT * FROM arms"
        where, params = [], []
        if task_type:
            where.append("task_type=?")
            params.append(task_type)
        if status:
            where.append("status=?")
            params.append(status)
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = self.store.query(sql + " ORDER BY created, rowid", params)
        for r in rows:
            r["config"] = loads(r["config"], {}) or {}
            r["mean"] = (r["reward"] / r["pulls"]) if r["pulls"] else None
        return rows

    def get(self, arm_id: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT * FROM arms WHERE id=?", [arm_id])
        if row:
            row["config"] = loads(row["config"], {}) or {}
            row["mean"] = (row["reward"] / row["pulls"]) if row["pulls"] else None
        return row

    def _add(self, task_type: str, config: dict[str, Any], parent: str | None) -> str:
        aid = f"arm_{task_type}_{short_hash(repr(sorted(config.items())) + task_type, 8)}"
        if not self.store.one("SELECT id FROM arms WHERE id=?", [aid]):
            self.store.insert("arms", {"id": aid, "task_type": task_type, "config": config, "pulls": 0, "reward": 0.0,
                                       "status": "active", "parent": parent, "created": now()})
        return aid

    def choose(self, task_type: str) -> tuple[str, dict[str, Any]]:
        arms = self.arms(task_type)
        if not arms:
            self._add(task_type, {}, None)
            arms = self.arms(task_type)
        total = sum(a["pulls"] for a in arms)
        if self.explore and total >= 3 and total % 4 == 3 and len(arms) < self.max_arms:
            child = self._mutate(task_type, arms, total)
            if child:
                arm = self.get(child)
                return arm["id"], dict(arm["config"])  # type: ignore[index]
        untried = [a for a in arms if a["pulls"] == 0]
        if untried:
            return untried[0]["id"], dict(untried[0]["config"])
        if not (self.window or self.cost_weight):
            best = max(arms, key=lambda a: (a["mean"] + math.sqrt(2 * math.log(max(total, 1)) / a["pulls"]),
                                            -arms.index(a)))
            return best["id"], dict(best["config"])
        est = {a["id"]: self.estimate(a, arms) for a in arms}
        n_total = sum(x["n"] for x in est.values()) or total
        best = max(arms, key=lambda a: (est[a["id"]]["utility"]
                                        + math.sqrt(2 * math.log(max(n_total, 1)) / max(est[a["id"]]["n"], 1)),
                                        -arms.index(a)))
        return best["id"], dict(best["config"])

    def pulls(self, arm_id: str) -> list[dict[str, Any]]:
        """An arm's pulls, newest first (only the last ``window`` when a window is set)."""
        sql = "SELECT * FROM arm_pulls WHERE arm_id=? ORDER BY rowid DESC"
        return self.store.query(sql + (f" LIMIT {self.window}" if self.window else ""), [arm_id])

    def estimate(self, arm: dict[str, Any], arms: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """The arm's windowed, pooled, cost-aware estimate: n, mean, pooled, tokens, utility, trust."""
        rows = self.pulls(arm["id"])
        if rows:
            n, total_r = len(rows), sum(float(r["reward"] or 0) for r in rows)
        else:  # pulls from before the per-pull log: the running totals
            n, total_r = int(arm["pulls"]), float(arm["reward"])
        tokens = [int(r["tokens"]) for r in rows if r.get("tokens") is not None]
        avg_tokens = sum(tokens) / len(tokens) if tokens else None
        prior = self._prior(arm)
        pooled = (total_r + self.prior * prior) / (n + self.prior)
        siblings = arms if arms is not None else self.arms(arm["task_type"])
        costs = [self._tokens(a["id"]) for a in siblings]
        peak = max([c for c in costs if c] or [0])
        share = (avg_tokens / peak) if (avg_tokens and peak) else 0.0
        return {"n": n, "mean": round(total_r / n, 4) if n else None, "pooled": round(pooled, 4),
                "tokens": round(avg_tokens) if avg_tokens is not None else None,
                "utility": round(pooled - self.cost_weight * share, 4), "trust": trust(total_r, n, target=0.7)}

    def _tokens(self, arm_id: str) -> float | None:
        row = self.store.one("SELECT AVG(tokens) AS t FROM arm_pulls WHERE arm_id=? AND tokens IS NOT NULL",
                             [arm_id])
        return float(row["t"]) if row and row["t"] is not None else None

    def _prior(self, arm: dict[str, Any]) -> float:
        """What the same configuration earned in other task types; else this task type's mean; else 0.5."""
        same = [a for a in self.arms(None) if a["task_type"] != arm["task_type"] and a["config"] == arm["config"]
                and a["pulls"] >= 3]
        if same:
            return sum(a["reward"] for a in same) / sum(a["pulls"] for a in same)
        mine = [a for a in self.arms(arm["task_type"]) if a["pulls"]]
        if mine:
            return sum(a["reward"] for a in mine) / sum(a["pulls"] for a in mine)
        return 0.5

    def _mutate(self, task_type: str, arms: list[dict[str, Any]], total: int) -> str | None:
        rng = random.Random(f"{task_type}:{total}")
        children = {a["id"]: sum(1 for b in arms if b.get("parent") == a["id"]) for a in arms}
        weights = [max(0.05, a["mean"] or 0.0) / (1 + children[a["id"]]) for a in arms]
        parent = rng.choices(arms, weights=weights, k=1)[0]
        for _ in range(12):
            knob = rng.choice(sorted(KNOBS))
            current = parent["config"].get(knob)
            options = [v for v in KNOBS[knob] if v != current]
            config = {**parent["config"], knob: rng.choice(options)}
            aid = f"arm_{task_type}_{short_hash(repr(sorted(config.items())) + task_type, 8)}"
            if not self.store.one("SELECT id FROM arms WHERE id=?", [aid]):
                return self._add(task_type, config, parent["id"])
        return None

    def reward(self, arm_id: str, reward: float, *, was: float | None = None, run_id: str | None = None,
               tokens: int | None = None) -> None:
        """Credit one pull; ``was`` is a reward already credited for the same run, which this one replaces."""
        r = max(0.0, min(1.0, float(reward)))
        if was is not None:
            self.store.execute("UPDATE arms SET reward=MAX(0, reward+?) WHERE id=?",
                               [r - max(0.0, min(1.0, float(was))), arm_id])
            if run_id:
                self.store.execute("UPDATE arm_pulls SET reward=? WHERE rowid=(SELECT MAX(rowid) FROM arm_pulls "
                                   "WHERE arm_id=? AND run_id=?)", [r, arm_id, run_id])
        else:
            self.store.execute("UPDATE arms SET pulls=pulls+1, reward=reward+? WHERE id=?", [r, arm_id])
            self.store.execute("INSERT INTO arm_pulls (arm_id, run_id, reward, tokens, ts) VALUES (?, ?, ?, ?, ?)",
                               [arm_id, run_id, r, tokens, now()])
        arm = self.get(arm_id)
        if not arm or not arm.get("parent") or arm["pulls"] < self.min_pulls:
            return
        parent = self.get(arm["parent"])
        if parent and parent["mean"] is not None and arm["mean"] < parent["mean"] - self.margin:
            self.store.update("arms", {"id": arm_id}, {"status": "retired"})

    def best(self, task_type: str) -> dict[str, Any] | None:
        arms = [a for a in self.arms(task_type) if a["pulls"] >= 3]
        return max(arms, key=lambda a: a["mean"]) if arms else None

    def set(self, task_type: str, config: dict[str, Any]) -> str:
        """Add a configuration for a task type (a person's choice) as an arm, tried next; it then competes with
        the other arms on its rewards: it is not pinned."""
        return self._add(task_type, config, None)


def new_arm_id() -> str:  # pragma: no cover - kept for API symmetry
    return new_id("arm")
