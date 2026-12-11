"""One SQLite file holds a workspace's memory: runs and their traces, the data graph, the skill graph,
feedback, the playbook, cases, harness arms and learning proposals.

SQLite ships with Python, works offline and copies as one file — the right default for a CLI that
must also run inside closed perimeters. Writes are serialized by a lock; WAL lets readers proceed.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, parent_id TEXT, root_id TEXT, kind TEXT, task TEXT, task_type TEXT,
    skill TEXT, status TEXT, output TEXT, error TEXT, harness TEXT, arm TEXT, score REAL,
    tokens INTEGER DEFAULT 0, calls INTEGER DEFAULT 0, depth INTEGER DEFAULT 0,
    started TEXT, ended TEXT, owner TEXT);
CREATE INDEX IF NOT EXISTS runs_parent ON runs(parent_id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, type TEXT, node TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id);
CREATE TABLE IF NOT EXISTS graphs (run_id TEXT PRIMARY KEY, graph TEXT);
CREATE TABLE IF NOT EXISTS thoughts (id TEXT PRIMARY KEY, run_id TEXT, node TEXT, graph TEXT);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY, run_id TEXT, node TEXT, rating REAL, comment TEXT, correction TEXT,
    source TEXT, ts TEXT, used INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS kg_nodes (
    id TEXT PRIMARY KEY, type TEXT, name TEXT, key TEXT, text TEXT, attrs TEXT, source TEXT,
    version INTEGER DEFAULT 1, hash TEXT, created TEXT, updated TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS kg_nodes_key ON kg_nodes(key);
CREATE INDEX IF NOT EXISTS kg_nodes_type ON kg_nodes(type);
CREATE TABLE IF NOT EXISTS kg_edges (
    src TEXT, dst TEXT, type TEXT, weight REAL DEFAULT 1, attrs TEXT, PRIMARY KEY (src, dst, type));
CREATE INDEX IF NOT EXISTS kg_edges_dst ON kg_edges(dst);
CREATE TABLE IF NOT EXISTS kg_vectors (id TEXT PRIMARY KEY, dim INTEGER, vec BLOB);
CREATE TABLE IF NOT EXISTS skills (
    name TEXT, version INTEGER, description TEXT, status TEXT, graph TEXT, doc TEXT, stats TEXT,
    source TEXT, created TEXT, current INTEGER DEFAULT 1, PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS skill_edges (src TEXT, dst TEXT, type TEXT, PRIMARY KEY (src, dst, type));
CREATE TABLE IF NOT EXISTS playbook (
    id TEXT PRIMARY KEY, section TEXT, text TEXT, helpful INTEGER DEFAULT 0, harmful INTEGER DEFAULT 0,
    status TEXT, source TEXT, created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY, run_id TEXT, task TEXT, task_type TEXT, summary TEXT, outcome TEXT,
    score REAL, created TEXT);
CREATE TABLE IF NOT EXISTS arms (
    id TEXT PRIMARY KEY, task_type TEXT, config TEXT, pulls INTEGER DEFAULT 0, reward REAL DEFAULT 0,
    status TEXT, parent TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS proposals (
    id TEXT PRIMARY KEY, kind TEXT, target TEXT, payload TEXT, before TEXT, status TEXT, reason TEXT,
    gate TEXT, run_id TEXT, created TEXT, decided TEXT);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY, run_id TEXT, node TEXT, kind TEXT, prompt TEXT, status TEXT, answer TEXT,
    created TEXT);
CREATE TABLE IF NOT EXISTS journal (
    id TEXT PRIMARY KEY, ts TEXT, actor_kind TEXT, actor_id TEXT, origin TEXT, scope TEXT, scope_id TEXT,
    action TEXT, target_kind TEXT, target_id TEXT, target_version TEXT, run_id TEXT, supersedes TEXT,
    entry TEXT);
CREATE INDEX IF NOT EXISTS journal_run ON journal(run_id);
CREATE INDEX IF NOT EXISTS journal_target ON journal(target_kind, target_id);
CREATE TABLE IF NOT EXISTS checklists (id TEXT PRIMARY KEY, key TEXT, version INTEGER, items TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS run_checks (run_id TEXT, checklist TEXT, summary TEXT, iteration INTEGER, ts TEXT);
CREATE INDEX IF NOT EXISTS run_checks_run ON run_checks(run_id);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY, kind TEXT, plugin TEXT, manifest TEXT, status TEXT, gate TEXT, created TEXT,
    decided TEXT);
"""


class Store:
    """A thin, thread-safe wrapper over one SQLite database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=OFF")
        self.db.executescript(SCHEMA)
        self.ensure_columns("runs", {"owner": "TEXT"})  # who executes a run (added in 1.0)

    # -- low level -------------------------------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.db.execute(sql, tuple(params))

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self.db.execute(sql, tuple(params))
            return [dict(r) for r in cur.fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def insert(self, table: str, row: dict[str, Any], *, replace: bool = False) -> int | None:
        """Insert a row; returns its rowid (an event's sequence number)."""
        cols = ",".join(row)
        marks = ",".join("?" for _ in row)
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        return self.execute(f"{verb} INTO {table} ({cols}) VALUES ({marks})", [_cell(v) for v in row.values()]).lastrowid

    def update(self, table: str, key: dict[str, Any], values: dict[str, Any]) -> None:
        sets = ",".join(f"{k}=?" for k in values)
        where = " AND ".join(f"{k}=?" for k in key)
        self.execute(f"UPDATE {table} SET {sets} WHERE {where}",
                     [_cell(v) for v in values.values()] + list(key.values()))

    def ensure_columns(self, table: str, columns: dict[str, str]) -> list[str]:
        """Add the columns a newer version needs to a table an older version created; returns those added.
        ``CREATE TABLE IF NOT EXISTS`` leaves an existing table as it was, so new columns need this."""
        with self._lock:
            have = {r["name"] for r in self.query(f"PRAGMA table_info({table})")}
            added = [c for c in columns if c not in have]
            for col in added:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {columns[col]}")
            return added

    def transaction(self):
        """``with store.transaction(): ...`` groups writes atomically."""
        return _Tx(self)

    # -- meta key/value --------------------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.one("SELECT value FROM meta WHERE key=?", [key])
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", [key, value])

    def bump(self, key: str) -> int:
        """Increment an integer counter in meta (used as a cache version for indexes)."""
        with self._lock:
            value = int(self.get_meta(key, "0") or 0) + 1
            self.set_meta(key, str(value))
            return value

    def close(self) -> None:
        with self._lock:
            self.db.close()


class _Tx:
    def __init__(self, store: Store) -> None:
        self.store = store

    def __enter__(self):
        self.store._lock.acquire()
        self.store.db.execute("BEGIN")
        return self.store

    def __exit__(self, exc_type, exc, tb):
        try:
            self.store.db.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.store._lock.release()
        return False


def _cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, bool):
        return int(value)
    return value


def loads(value: Any, default: Any = None) -> Any:
    """Decode a JSON cell (``None`` or invalid → ``default``)."""
    if value is None or value == "":
        return default
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return default
