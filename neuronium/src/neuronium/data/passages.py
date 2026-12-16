"""Plug-ins' own data in Neuronium's search: the Retriever of the family's contracts (``neurograd.retrieval/1``).

A plug-in that keeps data of its own — Pygmalion keeps personas' records, an assistant's users among them — can
have Neuronium search it. Its passages live under the plug-in's namespace in a store of their own, never in the
data graph: a person's records are not the company's knowledge, the agent's GraphRAG never walks into them, and
forgetting an owner removes every passage of theirs in one statement.

**Filters before ranking.** A search names one owner, and may name groups (who a passage was shared with) and a
moment (only passages that began before it). The candidates are exactly the passages that pass, read by an index;
ranking happens among them alone. Taking the top of everyone's passages and filtering afterwards would return
fewer hits than asked, or none, for anyone whose passages are not among the best overall.

**Ranking** is ``Search``'s: BM25 for exact words, computed over the candidates (their count, their words' rarity
and their length among them), and vectors for meaning, fused by reciprocal rank. Vectors are kept only for an
embedding model: the offline hashing embedder knows words, which BM25 already ranks better (``search``), so its
vectors would cost space and add nothing. A vector hit counts from the embedder's similarity floor up.

**Cost.** A search reads its candidates and ranks them in Python: linear in their number, which is one owner's
passages in the groups asked — thousands for a person, not the whole namespace (``benchmarks``-style figures are in
the README). Vectors are computed once, when a passage is indexed.

**Backends.** ``SqlitePassages`` (the standard library's SQLite, a file of its own next to the workspace's
database) is the default. ``PgPassages`` keeps them in PostgreSQL with pgvector (``pip install
'neuronium[pgvector]'``, the connection string in an environment variable, never in the config): its vector
search runs in the database, exact over the filtered rows, so the filter still comes first. ``open_passages``
builds the one the config names (``passages``).
"""
from __future__ import annotations

import math
import re
import sqlite3
import threading
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..contracts import RETRIEVAL, validate
from .search import stems

_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}$")
_sumprod = getattr(math, "sumprod", None)  # Python 3.12+: a dot product in C


class Passages:
    """What every backend shares: checking passages and requests, and ranking candidates."""

    name = "neuronium.passages"
    k1 = 1.4
    b = 0.75
    rrf_k = 60

    def __init__(self, embedder: Any = None, *, min_similarity: float | None = None) -> None:
        semantic = embedder is not None and not getattr(embedder, "offline", False)
        self.embedder = embedder if semantic else None  # vectors for a model only (see the module's docstring)
        floor = min_similarity if min_similarity is not None else getattr(self.embedder, "min_similarity", 0.0)
        self.min_similarity = max(0.0, float(floor or 0.0))

    # -- the protocol ----------------------------------------------------------------------------------------------
    def index(self, namespace: str, passages: list[dict[str, Any]]) -> int:
        """Index ``neurograd.retrieval/1`` passages; one whose owner and id are there already is replaced."""
        ns = _namespace(namespace)
        rows = []
        for i, p in enumerate(passages):
            problems = validate(p, RETRIEVAL)
            if problems:
                raise ValueError(f"passage {i} is not {RETRIEVAL}: {'; '.join(problems[:3])}")
            terms, n = _terms(p["text"])
            rows.append((ns, p["owner"], p["id"], p["group"], p["at"], p.get("kind"), p["text"], terms, n))
        if not rows:
            return 0
        vectors: list[list[float] | None] = [None] * len(rows)
        if self.embedder is not None:
            vectors = [list(map(float, v)) for v in self.embedder.embed([r[6] for r in rows])]
            if len(vectors) != len(rows):
                raise ValueError(f"the embedder returned {len(vectors)} vectors for {len(rows)} passages")
        self._put(rows, vectors)
        return len(rows)

    def search(self, namespace: str, query: str, *, owner: str, k: int = 10, groups: list[str] | None = None,
               before: str | None = None) -> list[dict[str, Any]]:
        """The owner's passages in ``groups`` that began before ``before``, best first: ``[{"id", "score"}]``."""
        ns = _namespace(namespace)
        if not str(owner or "").strip():
            raise ValueError("a search names the owner whose passages it wants")
        if int(k) < 1:
            raise ValueError("k must be at least 1")
        if before is not None and not _AT.match(str(before)):
            raise ValueError(f"before is a moment written as a passage's at (YYYY-MM-DDTHH:MM:SS.ffffff), "
                             f"not {before!r}")
        if groups is not None:
            groups = [str(g) for g in groups]
            if not groups:
                return []
        terms = list(dict.fromkeys(stems(query)))
        qvec = None
        if self.embedder is not None and str(query).strip():
            [qvec] = self.embedder.embed([str(query)])
        if not terms and qvec is None:
            return []
        lexical, vector = self._rank(ns, str(owner), groups, before, terms, qvec, int(k) * 3)
        fused: dict[str, float] = defaultdict(float)
        for ranking in (lexical, vector):
            for rank, (pid, _) in enumerate(ranking):
                fused[pid] += 1.0 / (self.rrf_k + rank + 1)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:int(k)]
        return [{"id": pid, "score": round(score, 6)} for pid, score in top]

    def forget(self, namespace: str, *, owner: str, ids: list[str] | None = None) -> int:
        """Remove the owner's passages: all of them, or the ``ids`` given. Returns how many went."""
        ns = _namespace(namespace)
        if not str(owner or "").strip():
            raise ValueError("forgetting names the owner whose passages go")
        return self._drop(ns, str(owner), None if ids is None else [str(x) for x in ids])

    # -- what a backend provides ---------------------------------------------------------------------------------
    def _put(self, rows: list[tuple[Any, ...]], vectors: list[list[float] | None]) -> None:
        raise NotImplementedError

    def _rank(self, ns: str, owner: str, groups: list[str] | None, before: str | None, terms: list[str],
              qvec: list[float] | None, n: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        raise NotImplementedError

    def _drop(self, ns: str, owner: str, ids: list[str] | None) -> int:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # -- ranking among candidates ----------------------------------------------------------------------------------
    def _bm25(self, terms: list[str], rows: list[tuple[str, str, int]], n: int) -> list[tuple[str, float]]:
        """BM25 of ``rows`` (id, padded terms, length) against the query's terms, over the rows' own statistics."""
        if not rows or not terms:
            return []
        count = len(rows)
        avgdl = (sum(r[2] for r in rows) / count) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            needle = f" {term} "
            hits = [(i, _count(r[1], needle)) for i, r in enumerate(rows) if needle in r[1]]
            if not hits:
                continue
            idf = math.log(1 + (count - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                norm = 1 - self.b + self.b * rows[i][2] / avgdl
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(((rows[i][0], s) for i, s in scores.items()), key=lambda x: (-x[1], x[0]))
        return ranked[:n]

    def _cosines(self, qvec: list[float], rows: Iterable[tuple[str, bytes | None]], n: int) -> list[tuple[str, float]]:
        qn = math.sqrt(sum(x * x for x in qvec)) or 1.0
        scored = []
        for pid, blob in rows:
            if not blob:
                continue
            v = array("f")
            v.frombytes(blob)
            if len(v) != len(qvec):
                continue
            vn = math.sqrt(sum(x * x for x in v)) or 1.0
            dot = _sumprod(qvec, v) if _sumprod is not None else sum(x * y for x, y in zip(qvec, v))
            scored.append((pid, dot / (qn * vn)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [s for s in scored[:n] if s[1] > 0 and s[1] >= self.min_similarity]


class SqlitePassages(Passages):
    """Passages in a SQLite file of their own (``:memory:`` keeps them in RAM)."""

    def __init__(self, path: str | Path = ":memory:", embedder: Any = None, *,
                 min_similarity: float | None = None) -> None:
        super().__init__(embedder, min_similarity=min_similarity)
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
CREATE TABLE IF NOT EXISTS passages (
    ns TEXT NOT NULL, owner TEXT NOT NULL, id TEXT NOT NULL, grp TEXT NOT NULL, at TEXT NOT NULL, kind TEXT,
    text TEXT NOT NULL, terms TEXT NOT NULL, n INTEGER NOT NULL, vec BLOB, PRIMARY KEY (ns, owner, id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS passages_scope ON passages(ns, owner, grp, at);
""")

    def _put(self, rows: list[tuple[Any, ...]], vectors: list[list[float] | None]) -> None:
        data = [(*r, array("f", v).tobytes() if v is not None else None) for r, v in zip(rows, vectors)]
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO passages (ns, owner, id, grp, at, kind, text, terms, n, vec) "
                                 "VALUES (?,?,?,?,?,?,?,?,?,?)", data)

    def _rank(self, ns: str, owner: str, groups: list[str] | None, before: str | None, terms: list[str],
              qvec: list[float] | None, n: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        sql, args = "SELECT id, terms, n, vec FROM passages WHERE ns=? AND owner=?", [ns, owner]
        if groups is not None:
            sql += f" AND grp IN ({','.join('?' * len(groups))})"
            args += groups
        if before is not None:
            sql += " AND at<?"
            args.append(before)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        lexical = self._bm25(terms, [(r[0], r[1], r[2]) for r in rows], n)
        vector = self._cosines(qvec, ((r[0], r[3]) for r in rows), n) if qvec is not None else []
        return lexical, vector

    def _drop(self, ns: str, owner: str, ids: list[str] | None) -> int:
        with self._lock, self._db:
            if ids is None:
                return self._db.execute("DELETE FROM passages WHERE ns=? AND owner=?", (ns, owner)).rowcount
            gone = 0
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                gone += self._db.execute(f"DELETE FROM passages WHERE ns=? AND owner=? AND id IN "
                                         f"({','.join('?' * len(chunk))})", [ns, owner, *chunk]).rowcount
            return gone

    def count(self, namespace: str | None = None) -> int:
        sql, args = "SELECT count(*) FROM passages", []
        if namespace is not None:
            sql, args = sql + " WHERE ns=?", [namespace]
        with self._lock:
            return int(self._db.execute(sql, args).fetchone()[0])

    def close(self) -> None:
        self._db.close()


class PgPassages(Passages):
    """Passages in PostgreSQL with pgvector. ``dsn`` is a libpq connection string; ``connect`` (for tests) opens
    a connection instead of psycopg. Vector search is exact over the filtered rows (``<=>``, cosine distance)."""

    def __init__(self, dsn: str = "", embedder: Any = None, *, min_similarity: float | None = None,
                 connect: Callable[[str], Any] | None = None, table: str = "neuronium_passages") -> None:
        super().__init__(embedder, min_similarity=min_similarity)
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", table):
            raise ValueError(f"a table name is lowercase letters, digits and _, not {table!r}")
        if connect is None:
            if not dsn:
                raise ValueError("a PostgreSQL connection string is needed")
            try:
                import psycopg  # an optional extra: pip install 'neuronium[pgvector]'
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise RuntimeError("PostgreSQL passages need psycopg: pip install 'neuronium[pgvector]'") from exc
            connect = psycopg.connect
        self.table = table
        self._conn = connect(dsn)
        self._lock = threading.Lock()
        with self._lock, self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"CREATE TABLE IF NOT EXISTS {table} (ns TEXT NOT NULL, owner TEXT NOT NULL, id TEXT NOT NULL, "
                        "grp TEXT NOT NULL, at TEXT NOT NULL, kind TEXT, text TEXT NOT NULL, terms TEXT NOT NULL, "
                        "n INTEGER NOT NULL, vec vector, PRIMARY KEY (ns, owner, id))")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_scope ON {table} (ns, owner, grp, at)")
            self._conn.commit()

    def _put(self, rows: list[tuple[Any, ...]], vectors: list[list[float] | None]) -> None:
        data = [(*r, _pgvector(v)) for r, v in zip(rows, vectors)]
        with self._lock, self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (ns, owner, id, grp, at, kind, text, terms, n, vec) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) ON CONFLICT (ns, owner, id) DO UPDATE SET "
                "grp=EXCLUDED.grp, at=EXCLUDED.at, kind=EXCLUDED.kind, text=EXCLUDED.text, terms=EXCLUDED.terms, "
                "n=EXCLUDED.n, vec=EXCLUDED.vec", data)
            self._conn.commit()

    def _where(self, ns: str, owner: str, groups: list[str] | None, before: str | None) -> tuple[str, list[Any]]:
        where, args = "ns=%s AND owner=%s", [ns, owner]
        if groups is not None:
            where += " AND grp = ANY(%s)"
            args.append(list(groups))
        if before is not None:
            where += " AND at < %s"
            args.append(before)
        return where, args

    def _rank(self, ns: str, owner: str, groups: list[str] | None, before: str | None, terms: list[str],
              qvec: list[float] | None, n: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        where, args = self._where(ns, owner, groups, before)
        with self._lock, self._conn.cursor() as cur:
            cur.execute(f"SELECT id, terms, n FROM {self.table} WHERE {where}", args)
            rows = [(str(r[0]), str(r[1]), int(r[2])) for r in cur.fetchall()]
            vector: list[tuple[str, float]] = []
            if qvec is not None:
                cur.execute(f"SELECT id, 1 - (vec <=> %s::vector) AS sim FROM {self.table} WHERE {where} "
                            f"AND vec IS NOT NULL ORDER BY vec <=> %s::vector, id LIMIT %s",
                            [_pgvector(qvec), *args, _pgvector(qvec), n])
                vector = [(str(r[0]), float(r[1])) for r in cur.fetchall()]
            self._conn.commit()
        vector = [s for s in vector if s[1] > 0 and s[1] >= self.min_similarity]
        return self._bm25(terms, rows, n), vector

    def _drop(self, ns: str, owner: str, ids: list[str] | None) -> int:
        with self._lock, self._conn.cursor() as cur:
            if ids is None:
                cur.execute(f"DELETE FROM {self.table} WHERE ns=%s AND owner=%s", [ns, owner])
            else:
                cur.execute(f"DELETE FROM {self.table} WHERE ns=%s AND owner=%s AND id = ANY(%s)", [ns, owner, ids])
            gone = int(cur.rowcount or 0)
            self._conn.commit()
        return gone

    def close(self) -> None:
        self._conn.close()


def open_passages(cfg: Mapping[str, Any], *, home: Path, embedder: Any, secret: Callable[[str], str]) -> Passages:
    """The passages store the config names: ``{"backend": "sqlite" | "pgvector", "path", "dsn_env",
    "min_similarity"}``. The PostgreSQL connection string is read from the environment variable ``dsn_env``
    names, never from the config."""
    backend = str(cfg.get("backend") or "sqlite").lower()
    floor = cfg.get("min_similarity")
    floor = None if floor in (None, "") else float(floor)
    if backend == "sqlite":
        path = Path(str(cfg.get("path") or "passages.db")).expanduser()
        return SqlitePassages(path if path.is_absolute() else home / path, embedder, min_similarity=floor)
    if backend in ("pgvector", "postgres", "postgresql"):
        var = str(cfg.get("dsn_env") or "NEURONIUM_PG_DSN")
        dsn = secret(var)
        if not dsn:
            raise ValueError(f"the pgvector backend reads its connection string from {var}, which is not set")
        return PgPassages(dsn, embedder, min_similarity=floor)
    raise ValueError(f"passages.backend is sqlite or pgvector, not {backend!r}")


def _namespace(namespace: str) -> str:
    ns = str(namespace or "").strip()
    if not ns:
        raise ValueError("a namespace has a name")
    return ns


def _terms(text: str) -> tuple[str, int]:
    words = stems(text)
    return " " + " ".join(words) + " ", len(words)


def _count(terms: str, needle: str) -> int:
    """How often `` term `` occurs in a passage's padded terms. ``str.count`` misses a repeat right after it: the two
    share the space between them, so " rain rain " held one " rain " for it."""
    n, at = 0, terms.find(needle)
    while at >= 0:
        n += 1
        at = terms.find(needle, at + len(needle) - 1)
    return n


def _pgvector(v: list[float] | None) -> str | None:
    return None if v is None else "[" + ",".join(repr(float(x)) for x in v) + "]"


__all__ = ["Passages", "SqlitePassages", "PgPassages", "open_passages"]
