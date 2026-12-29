"""One SQLite file holds a workspace's memory: runs and their traces, the data graph, the skill graph,
feedback, the playbook, cases, harness arms and learning proposals.

SQLite ships with Python, works offline and copies as one file — the right default for a CLI that
must also run inside closed perimeters. Writes are serialized by a lock; WAL lets readers proceed.

The file says which shape it has (``meta.schema_version``, NG-506). Opening a file of an older shape copies it
beside itself first (``<file>.v<n>.bak``) and then brings it to ``SCHEMA_VERSION`` one step at a time, each step a
migration of ``MIGRATIONS`` in a transaction of its own; a step that fails leaves the file at the step before. A
file of a newer shape than this code knows is not opened (``SchemaTooNew``): an older Neuronium would otherwise
write into tables it does not understand. A file from before versions has the first shape.

Version 2 keeps what a run needs to go on after its process died (NG-501…504): the tool loop's conversation
(``transcript``), the calls that act (``tool_calls``) and, in ``runs``, who runs it (``owner``, ``lease_until``) and
how its continuations went (``resumes``, ``settled``, ``carried``). Version 3 keeps the pictures a message of that
conversation carries (``transcript.images``, NG-905). Version 4 keeps what a graph has come to as it runs (NG-1501): the
state and the whole result of each operation and of each item of its list (``op_states``), and what the runtime counts
(``graphs.going``). Version 5 keeps, beside a result, what its rows were made of and which of them failed
(``op_states.about``, NG-1702).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

SCHEMA_VERSION = 5  # the shape this code writes; raise it together with a migration in MIGRATIONS

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, parent_id TEXT, root_id TEXT, kind TEXT, task TEXT, task_type TEXT,
    skill TEXT, status TEXT, output TEXT, error TEXT, harness TEXT, arm TEXT, score REAL,
    tokens INTEGER DEFAULT 0, calls INTEGER DEFAULT 0, depth INTEGER DEFAULT 0,
    started TEXT, ended TEXT, owner TEXT, lease_until TEXT, resumes INTEGER DEFAULT 0, settled INTEGER DEFAULT 0,
    carried TEXT);
CREATE INDEX IF NOT EXISTS runs_parent ON runs(parent_id);
CREATE INDEX IF NOT EXISTS runs_status ON runs(status);
CREATE TABLE IF NOT EXISTS transcript (
    run_id TEXT, seq INTEGER, role TEXT, content TEXT, tool_calls TEXT, tool_call_id TEXT, name TEXT, images TEXT,
    PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS tool_calls (
    run_id TEXT, seq INTEGER, n INTEGER, call_id TEXT, tool TEXT, risk TEXT, args TEXT, status TEXT,
    result TEXT, ok INTEGER, started TEXT, ended TEXT, PRIMARY KEY (run_id, seq, n));
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, type TEXT, node TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id);
CREATE TABLE IF NOT EXISTS graphs (run_id TEXT PRIMARY KEY, graph TEXT, going TEXT);
CREATE TABLE IF NOT EXISTS op_states (
    run_id TEXT, op TEXT, item INTEGER DEFAULT -1, status TEXT, output TEXT, error TEXT, attempts INTEGER DEFAULT 0,
    iter INTEGER DEFAULT 0, seconds REAL DEFAULT 0, note TEXT, started TEXT, ended TEXT, about TEXT,
    PRIMARY KEY (run_id, op, item));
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


# from version n to n + 1: fn(store), run in a transaction before the schema's CREATE statements, so a step may
# add a column the schema's indexes then use; a table it changes may not exist yet in an old file (ensure_columns
# then does nothing, and the schema creates the table whole)
RUN_COLUMNS_V2 = {"owner": "TEXT", "lease_until": "TEXT", "resumes": "INTEGER DEFAULT 0",
                  "settled": "INTEGER DEFAULT 0", "carried": "TEXT"}


def _to_v2(store: "Store") -> None:
    """Version 2: a run's owner and lease, and how its continuations went (the new tables come with the schema)."""
    store.ensure_columns("runs", RUN_COLUMNS_V2)


def _to_v3(store: "Store") -> None:
    """Version 3: the pictures a message of a run's conversation carries (NG-905)."""
    store.ensure_columns("transcript", {"images": "TEXT"})


def _to_v4(store: "Store") -> None:
    """Version 4: what the runtime counts of a graph that is under way (NG-1501; ``op_states`` comes with the schema)."""
    store.ensure_columns("graphs", {"going": "TEXT"})


def _to_v5(store: "Store") -> None:
    """Version 5: what is known of the rows of a result (NG-1702)."""
    store.ensure_columns("op_states", {"about": "TEXT"})


MIGRATIONS: dict[int, Callable[["Store"], None]] = {1: _to_v2, 2: _to_v3, 3: _to_v4, 4: _to_v5}


class SchemaTooNew(ValueError):
    """The file was written by a newer Neuronium, in a shape this code does not know."""


class Store:
    """A thin, thread-safe wrapper over one SQLite database."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.closed = False
        self.db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=OFF")
        self.migrated: list[int] = []  # the versions this opening brought the file to
        try:
            self._upgrade()
        except BaseException:
            self.db.close()
            raise

    # -- the file's shape ------------------------------------------------------------------------
    def schema_version(self) -> int | None:
        """The file's ``meta.schema_version``; None for a new file or one from before versions."""
        if not self.query("SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"):
            return None
        row = self.one("SELECT value FROM meta WHERE key='schema_version'")
        try:
            return int(row["value"]) if row else None
        except (TypeError, ValueError):
            return None

    def _upgrade(self) -> None:
        version = self.schema_version()
        if version is None:  # a new file, or one from before versions: that has the first shape
            existed = bool(self.query("SELECT name FROM sqlite_master WHERE type='table' AND name='runs'"))
            version = 1 if existed else SCHEMA_VERSION
        if version > SCHEMA_VERSION:
            raise SchemaTooNew(f"{self.path} was written by a newer Neuronium (its schema is version {version}; this "
                               f"one knows up to {SCHEMA_VERSION}): upgrade Neuronium to open it, or use another "
                               "workspace")
        if version < SCHEMA_VERSION and self.path != ":memory:":
            self.backup(f"{self.path}.v{version}.bak")
        while version < SCHEMA_VERSION:
            step = MIGRATIONS.get(version)
            if step is None:
                raise RuntimeError(f"no migration from schema version {version} to {version + 1}")
            with self.transaction():
                step(self)
                self.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
                self.set_meta("schema_version", str(version + 1))
            version += 1
            self.migrated.append(version)
        self.db.executescript(SCHEMA)
        self.set_meta("schema_version", str(version))

    def backup(self, target: str | Path) -> Path:
        """A consistent copy of the database (what the write-ahead log holds included) at ``target``."""
        target = Path(target)
        with self._lock:
            copy = sqlite3.connect(str(target))
            try:
                self.db.backup(copy)
            finally:
                copy.close()
        return target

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
            if not have:  # no such table yet: whoever creates it creates it whole
                return []
            added = [c for c in columns if c not in have]
            for col in added:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {columns[col]}")
            return added

    def transaction(self, *, durable: bool = False):
        """``with store.transaction(): ...`` groups writes atomically. ``durable``: a barrier, its commit on the disk
        (``PRAGMA synchronous=FULL``) before the block returns, whatever the connection's setting otherwise is."""
        return _Tx(self, durable)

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
            self.closed = True
            self.db.close()


class _Tx:
    def __init__(self, store: Store, durable: bool = False) -> None:
        self.store = store
        self.durable = durable
        self.before: int | None = None

    def __enter__(self):
        self.store._lock.acquire()
        try:
            if self.durable:
                self.before = int(self.store.db.execute("PRAGMA synchronous").fetchone()[0])
                if self.before < 2:
                    self.store.db.execute("PRAGMA synchronous=FULL")
            self.store.db.execute("BEGIN")
        except BaseException:
            self._restore()
            self.store._lock.release()
            raise
        return self.store

    def __exit__(self, exc_type, exc, tb):
        try:
            self.store.db.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self._restore()
            self.store._lock.release()
        return False

    def _restore(self) -> None:
        if self.before is not None and self.before < 2:
            self.store.db.execute(f"PRAGMA synchronous={self.before}")
        self.before = None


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
