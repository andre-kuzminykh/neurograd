"""The company's own file, ``company.db`` in the workspace's folder: people and their ids in each channel, roles,
groups, invitations, tokens, employees, what each person prefers, their conversations with the employees, approvals that
wait, and the record of access.

It is apart from the engine's memory on purpose. Names, addresses and preferences of people are here and nowhere
else: a run, a trace or the decision journal names a person by an opaque id. Several processes use the file at once
(a Telegram bot, a Slack bot, the HTTP API, the command line), so whatever must happen once is one ``UPDATE`` that says
whether it was the one.

Codes and tokens are kept as hashes. The record of access is only ever added to: the database itself refuses to change
or delete a line of it (a repeated refusal counts on its own line, ``times``).
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
from pathlib import Path

from ..store import Store

FILE = "company.db"
IGNORED = ("company.db*", "staff/")  # what a workspace's .gitignore must name: people, conversations, employees' memory

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS people (id TEXT PRIMARY KEY, name TEXT, role TEXT, active INTEGER, limits TEXT,
  created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS handles (channel TEXT, ident TEXT, person TEXT, added TEXT, PRIMARY KEY (channel, ident));
CREATE INDEX IF NOT EXISTS handles_person ON handles (person);
CREATE TABLE IF NOT EXISTS members (grp TEXT, person TEXT, PRIMARY KEY (grp, person));
CREATE TABLE IF NOT EXISTS roles (name TEXT PRIMARY KEY, rights TEXT, limits TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS employees (id TEXT PRIMARY KEY, data TEXT, version INTEGER, created TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS invites (id TEXT PRIMARY KEY, hash TEXT, role TEXT, grps TEXT, person TEXT, name TEXT,
  by TEXT, created TEXT, expires REAL, used TEXT, used_by TEXT);
CREATE TABLE IF NOT EXISTS tries (channel TEXT, ident TEXT, at REAL);
CREATE TABLE IF NOT EXISTS tokens (id TEXT PRIMARY KEY, name TEXT, hash TEXT, role TEXT, person TEXT, by TEXT,
  created TEXT, expires REAL, revoked TEXT, used TEXT);
CREATE TABLE IF NOT EXISTS audit (n INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, who TEXT, surface TEXT, action TEXT,
  target TEXT, verdict TEXT, reason TEXT, data TEXT, times INTEGER DEFAULT 1, last TEXT);
CREATE TRIGGER IF NOT EXISTS audit_kept BEFORE DELETE ON audit
  BEGIN SELECT RAISE(ABORT, 'the record of access is only added to'); END;
CREATE TRIGGER IF NOT EXISTS audit_fixed BEFORE UPDATE OF n, ts, who, surface, action, target, verdict, reason, data
  ON audit BEGIN SELECT RAISE(ABORT, 'the record of access is only added to'); END;
CREATE TABLE IF NOT EXISTS work (run_id TEXT PRIMARY KEY, kind TEXT, employee TEXT, person TEXT, surface TEXT,
  chat TEXT, scope TEXT, day TEXT, started TEXT, ended TEXT, status TEXT, tokens INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS work_person ON work (person, day);
CREATE INDEX IF NOT EXISTS work_employee ON work (employee, started);
CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, kind TEXT, employee TEXT, run_id TEXT, tool TEXT, risk TEXT,
  args TEXT, prompt TEXT, options TEXT, asker TEXT, approvers TEXT, surface TEXT, chat TEXT, status TEXT, answer TEXT,
  answered_by TEXT, answered_on TEXT, created TEXT, expires REAL, answered TEXT);
CREATE INDEX IF NOT EXISTS approvals_status ON approvals (status, created);
CREATE TABLE IF NOT EXISTS inbox (id INTEGER PRIMARY KEY AUTOINCREMENT, line TEXT, key TEXT, chat TEXT, person TEXT,
  payload TEXT, status TEXT, created REAL, UNIQUE (line, key));
CREATE INDEX IF NOT EXISTS inbox_waiting ON inbox (line, status);
CREATE TABLE IF NOT EXISTS talks (line TEXT, chat TEXT, key TEXT, value TEXT, PRIMARY KEY (line, chat, key));
CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY AUTOINCREMENT, line TEXT, chat TEXT, employee TEXT, person TEXT,
  question TEXT, answer TEXT, run_id TEXT, files TEXT, created REAL);
CREATE INDEX IF NOT EXISTS turns_chat ON turns (line, chat, employee, id);
CREATE INDEX IF NOT EXISTS turns_run ON turns (run_id);
CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY AUTOINCREMENT, line TEXT, chat TEXT, inbox INTEGER, text TEXT,
  extra TEXT, status TEXT, sent TEXT, created REAL);
CREATE INDEX IF NOT EXISTS outbox_waiting ON outbox (line, status);
CREATE TABLE IF NOT EXISTS preferences (id TEXT PRIMARY KEY, person TEXT, kind TEXT, text TEXT, origin TEXT,
  said TEXT, surface TEXT, created TEXT, ended TEXT);
CREATE INDEX IF NOT EXISTS preferences_person ON preferences (person, ended);
CREATE TABLE IF NOT EXISTS corrections (id TEXT PRIMARY KEY, person TEXT, employee TEXT, run_id TEXT, text TEXT,
  created TEXT, used TEXT);
CREATE TABLE IF NOT EXISTS proposals (id TEXT PRIMARY KEY, person TEXT, kind TEXT, text TEXT, evidence TEXT,
  status TEXT, created TEXT, decided TEXT);
CREATE TABLE IF NOT EXISTS taught (run_id TEXT PRIMARY KEY, employee TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, employee TEXT, old TEXT, new TEXT, report TEXT, by TEXT,
  created TEXT);
CREATE TABLE IF NOT EXISTS switches (n INTEGER PRIMARY KEY AUTOINCREMENT, employee TEXT, old TEXT, new TEXT, trial TEXT,
  forced INTEGER, reason TEXT, by TEXT, ts TEXT, undone TEXT);
"""
VERSION = 1


class CompanyTooNew(ValueError):
    """The file was written by a newer Neuronium."""


class CompanyDB(Store):
    """``store.Store``'s way with SQLite (a lock, WAL, transactions) over the company's tables."""

    def _upgrade(self) -> None:
        version = self.schema_version()
        if version is not None and version > VERSION:
            raise CompanyTooNew(f"{self.path} was written by a newer Neuronium (its version is {version}; this one "
                                f"knows up to {VERSION}): upgrade Neuronium to open it")
        self.db.executescript(SCHEMA)
        self.set_meta("schema_version", str(VERSION))


def company_file(home: Path) -> Path:
    return Path(home) / FILE


def private_folder(path: Path, *, ignored: bool = False) -> Path:
    """A folder for what people say and send: when it is made, its owner alone can read it. ``ignored``: git leaves it out
    (one that lies in the project, not in ``.neuronium``)."""
    if not path.is_dir():
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if ignored:
            (path / ".gitignore").write_text("*\n", encoding="utf-8")
    return path


def open_company(home: Path) -> CompanyDB:
    """The workspace's company file, made when there is none: readable by its owner alone, and kept out of git (the
    ``.gitignore`` of a workspace made before it is given the lines)."""
    path = company_file(home)
    fresh = not path.exists()
    db = CompanyDB(path)
    if fresh:
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
    ignore = Path(home) / ".gitignore"
    lines = ignore.read_text(encoding="utf-8").splitlines() if ignore.exists() else []
    wanted = [line for line in IGNORED if line not in lines]
    if wanted:
        ignore.write_text("\n".join([*lines, *wanted]) + "\n", encoding="utf-8")
    return db


def hashed(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def same_secret(given: str, kept_hash: str) -> bool:
    """Whether ``given`` is the secret whose hash is kept, in a time that does not tell how much of it was right."""
    return bool(kept_hash) and hmac.compare_digest(hashed(given), kept_hash)
