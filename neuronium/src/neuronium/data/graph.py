"""The DATA graph: documents, chunks, entities, notes and their relations — the memory an agent walks.

Nodes carry a stable ``key`` (``doc:<source>``, ``chunk:<source>#3``, ``ent:<name>``), so ingesting the
same source again updates it in place instead of duplicating it. Edges are typed: ``contains``, ``next``,
``mentions``, ``co_occurs`` or a relation a model extracted (``founded``, ``part_of`` …).

Personalized PageRank from a few seed nodes (HippoRAG) ranks everything connected to them: multi-hop recall
without a model. It is computed by local forward push, so its cost follows the neighbourhood, not the graph.
"""
from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from typing import Any, Iterable, Sequence

from ..models.embed import floats, pack
from ..store import Store, loads
from ..util import _stem, clip, new_id, now, short_hash, tokenize

# How strongly an edge type carries relevance in the random walk.
EDGE_WEIGHTS = {"contains": 0.4, "next": 0.3, "mentions": 1.0, "co_occurs": 0.5, "about": 1.0}
TEXT_TYPES = ("chunk", "note", "episode")


def norm(name: str) -> str:
    """The canonical form of a name for its key: stemmed lower-case words (``Ивана Петрова`` = ``Иван Петров``)."""
    return " ".join(_stem(w) for w in tokenize(name, keep_stop=True))


class DataGraph:
    def __init__(self, store: Store, embedder: Any = None) -> None:
        self.store = store
        self.embedder = embedder
        self._lock = threading.Lock()
        self._dirty = False
        self._adj: tuple[int, dict[str, list[tuple[str, float]]]] | None = None
        self._vec: tuple[int, list[str], list[Sequence[float]], list[float]] | None = None
        self._embedded: tuple[int, str] | None = None  # (graph version, embedder) after the last complete pass

    # -- versioning (cache invalidation across processes) --------------------------------------------
    def flush(self) -> int:
        """Publish pending writes: bump the graph version other caches (and processes) compare against."""
        with self._lock:
            if self._dirty:
                self._dirty = False
                return self.store.bump("kg_version")
        return int(self.store.get_meta("kg_version", "0") or 0)

    def version(self) -> int:
        return self.flush()

    # -- nodes ------------------------------------------------------------------------------------------
    def upsert(self, type: str, name: str, *, text: str = "", key: str | None = None,
               attrs: dict[str, Any] | None = None, source: str | None = None, merge_text: str = "replace") -> str:
        """Create or update a node by key; returns its id. ``merge_text='keep_longer'`` suits entity notes."""
        key = key or f"ent:{norm(name)}"
        row = self.store.one("SELECT * FROM kg_nodes WHERE key=?", [key])
        ts = now()
        if row:
            old_attrs = loads(row["attrs"], {}) or {}
            new_attrs = {**old_attrs, **(attrs or {})}
            if key.startswith("ent:") and name and name != row["name"]:
                aliases = list(dict.fromkeys([*(old_attrs.get("aliases") or []), name, row["name"]]))
                new_attrs["aliases"] = aliases[:12]
                if len(name) < len(row["name"] or ""):  # the shortest variant is usually the base form
                    self.store.update("kg_nodes", {"id": row["id"]}, {"name": clip(name, 300)})
            new_text = row["text"] or ""
            if text and text != new_text and (merge_text == "replace" or len(text) > len(new_text)):
                new_text = text
            if new_text != (row["text"] or "") or new_attrs != old_attrs:
                self.store.update("kg_nodes", {"id": row["id"]}, {
                    "text": new_text, "attrs": new_attrs, "version": int(row["version"] or 1) + 1,
                    "hash": short_hash(new_text), "updated": ts})
                if new_text != (row["text"] or ""):
                    self.store.execute("DELETE FROM kg_vectors WHERE id=?", [row["id"]])
                self._dirty = True
            return row["id"]
        nid = new_id("n")
        self.store.insert("kg_nodes", {"id": nid, "type": type, "name": clip(name, 300), "key": key, "text": text,
                                       "attrs": attrs or {}, "source": source, "version": 1,
                                       "hash": short_hash(text or name), "created": ts, "updated": ts})
        self._dirty = True
        return nid

    def link(self, src: str, dst: str, type: str, weight: float = 1.0, *, attrs: dict[str, Any] | None = None,
             accumulate: bool = False) -> None:
        if not src or not dst or src == dst:
            return
        update = "kg_edges.weight + excluded.weight" if accumulate else "excluded.weight"
        self.store.execute(
            "INSERT INTO kg_edges (src, dst, type, weight, attrs) VALUES (?, ?, ?, ?, ?) "
            f"ON CONFLICT(src, dst, type) DO UPDATE SET weight = {update}",
            [src, dst, type, float(weight), json.dumps(attrs or {}, ensure_ascii=False)])
        self._dirty = True

    def remove(self, key: str) -> bool:
        """Remove one node by key, with its edges and vector (a record that no longer holds)."""
        row = self.store.one("SELECT id FROM kg_nodes WHERE key=?", [key])
        if not row:
            return False
        with self.store.transaction() as db:
            db.db.execute("DELETE FROM kg_edges WHERE src=? OR dst=?", [row["id"], row["id"]])
            db.db.execute("DELETE FROM kg_vectors WHERE id=?", [row["id"]])
            db.db.execute("DELETE FROM kg_nodes WHERE id=?", [row["id"]])
        self._dirty = True
        return True

    def node(self, nid: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT * FROM kg_nodes WHERE id=?", [nid])
        return _decode(row)

    def by_key(self, key: str) -> dict[str, Any] | None:
        return _decode(self.store.one("SELECT * FROM kg_nodes WHERE key=?", [key]))

    def find(self, name: str, *, type: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        """Nodes whose name matches ``name`` exactly (canonical form) or contains it."""
        exact = self.by_key(f"ent:{norm(name)}")
        sql = "SELECT * FROM kg_nodes WHERE name LIKE ?" + (" AND type=?" if type else "") + " LIMIT ?"
        params: list[Any] = [f"%{name.strip()}%"] + ([type] if type else []) + [limit]
        rows = [_decode(r) for r in self.store.query(sql, params)]
        out = [exact] if exact and (not type or exact["type"] == type) else []
        out += [r for r in rows if r and (not exact or r["id"] != exact["id"])]
        return out[:limit]

    def nodes(self, type: str | None = None, *, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        if type:
            rows = self.store.query("SELECT * FROM kg_nodes WHERE type=? ORDER BY rowid LIMIT ? OFFSET ?",
                                    [type, limit, offset])
        else:
            rows = self.store.query("SELECT * FROM kg_nodes ORDER BY rowid LIMIT ? OFFSET ?", [limit, offset])
        return [_decode(r) for r in rows]

    def count_in(self, folder: str, type: str = "document") -> int:
        """How many nodes of a type come from the files in a folder of the project, or below it
        (``search.in_scope``)."""
        folder = folder.strip("/")
        if not folder:
            row = self.store.one("SELECT COUNT(*) AS n FROM kg_nodes WHERE type=?", [type])
        else:
            row = self.store.one("SELECT COUNT(*) AS n FROM kg_nodes WHERE type=? AND (source=? OR "
                                 "substr(source, 1, ?)=?)", [type, folder, len(folder) + 1, folder + "/"])
        return int((row or {}).get("n") or 0)

    def edges(self, ids: Iterable[str] | None = None, *, limit: int = 5000) -> list[dict[str, Any]]:
        if ids is None:
            rows = self.store.query("SELECT * FROM kg_edges LIMIT ?", [limit])
        else:
            idl = list(ids)
            if not idl:
                return []
            marks = ",".join("?" for _ in idl)
            rows = self.store.query(f"SELECT * FROM kg_edges WHERE src IN ({marks}) AND dst IN ({marks}) LIMIT ?",
                                    idl + idl + [limit])
        for r in rows:
            r["attrs"] = loads(r["attrs"], {})
        return rows

    def neighbors(self, nid: str, *, types: Iterable[str] | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Adjacent nodes with the edge that links them: ``[{"edge": type, "dir": "out"|"in", "node": {...}}]``."""
        wanted = set(types or [])
        rows = self.store.query(
            "SELECT e.type AS etype, e.weight AS w, 'out' AS dir, n.* FROM kg_edges e JOIN kg_nodes n ON n.id=e.dst "
            "WHERE e.src=? UNION ALL "
            "SELECT e.type AS etype, e.weight AS w, 'in' AS dir, n.* FROM kg_edges e JOIN kg_nodes n ON n.id=e.src "
            "WHERE e.dst=? LIMIT ?", [nid, nid, limit * 4])
        out = []
        for r in rows:
            if wanted and r["etype"] not in wanted:
                continue
            edge, direction, weight = r.pop("etype"), r.pop("dir"), r.pop("w")
            out.append({"edge": edge, "dir": direction, "weight": weight, "node": _decode(r)})
        out.sort(key=lambda x: (-float(x["weight"] or 0), x["node"]["name"] or ""))
        return out[:limit]

    def stats(self) -> dict[str, Any]:
        nodes = {r["type"]: r["n"] for r in self.store.query("SELECT type, COUNT(*) AS n FROM kg_nodes GROUP BY type")}
        edges = {r["type"]: r["n"] for r in self.store.query("SELECT type, COUNT(*) AS n FROM kg_edges GROUP BY type")}
        vectors = (self.store.one("SELECT COUNT(*) AS n FROM kg_vectors") or {}).get("n", 0)
        sources = (self.store.one("SELECT COUNT(DISTINCT source) AS n FROM kg_nodes WHERE type='document'")
                   or {}).get("n", 0)
        return {"nodes": nodes, "edges": edges, "vectors": vectors, "documents": sources,
                "total_nodes": sum(nodes.values()), "total_edges": sum(edges.values())}

    def delete_source(self, source: str) -> int:
        """Remove a source's document and chunks (entities shared with other sources stay)."""
        ids = [r["id"] for r in self.store.query("SELECT id FROM kg_nodes WHERE source=? AND type IN "
                                                  "('document','chunk')", [source])]
        if not ids:
            return 0
        with self.store.transaction() as db:
            for chunk in _batches(ids, 400):
                marks = ",".join("?" for _ in chunk)
                db.db.execute(f"DELETE FROM kg_edges WHERE src IN ({marks}) OR dst IN ({marks})", chunk + chunk)
                db.db.execute(f"DELETE FROM kg_vectors WHERE id IN ({marks})", chunk)
                db.db.execute(f"DELETE FROM kg_nodes WHERE id IN ({marks})", chunk)
            # entities nothing points to any more
            db.db.execute("DELETE FROM kg_nodes WHERE type NOT IN ('document','chunk','note','episode') AND id NOT IN "
                          "(SELECT src FROM kg_edges UNION SELECT dst FROM kg_edges)")
            db.db.execute("DELETE FROM kg_vectors WHERE id NOT IN (SELECT id FROM kg_nodes)")
        self._dirty = True
        return len(ids)

    def notes_of(self, source: str, type: str = "note") -> list[dict[str, Any]]:
        """The notes, or the episodes, of a source (``run:<id>``)."""
        return [n for n in (self.node(r["id"]) for r in self.store.query(
            "SELECT id FROM kg_nodes WHERE source=? AND type=?", [source, type])) if n is not None]

    def delete_notes(self, source: str) -> int:
        """Remove the notes and episodes of a source (a run that is forgotten: ``run:<id>``), with their links."""
        return self._delete([r["id"] for r in self.store.query(
            "SELECT id FROM kg_nodes WHERE source=? AND type IN ('note','episode')", [source])])

    def delete_of(self, person: str) -> int:
        """Remove the notes and episodes that are one person's alone (``attrs.person``, NG-1345)."""
        rows = self.store.query("SELECT id, attrs FROM kg_nodes WHERE type IN ('note','episode') AND attrs LIKE "
                                "'%\"person\"%'")
        return self._delete([r["id"] for r in rows if person and (loads(r["attrs"], {}) or {}).get("person") == person])

    def _delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        with self.store.transaction() as db:
            for nid in ids:
                db.db.execute("DELETE FROM kg_edges WHERE src=? OR dst=?", [nid, nid])
                db.db.execute("DELETE FROM kg_vectors WHERE id=?", [nid])
                db.db.execute("DELETE FROM kg_nodes WHERE id=?", [nid])
        self._dirty = True
        return len(ids)

    # -- vectors ------------------------------------------------------------------------------------------
    def embedder_id(self) -> str:
        e = self.embedder
        name = getattr(e, "name", "") or type(e).__name__
        return f"{name}:{getattr(e, 'dim', '')}" if getattr(e, "offline", False) else str(name)

    def embed_missing(self, batch: int = 64) -> int:
        """Embed every node that has no vector yet (after ingesting); returns how many were embedded.

        Vectors from another embedder (a new provider, model or size) are not comparable: when the embedder
        changes, every vector is dropped and the whole graph is embedded again, instead of silently searching
        only the nodes added since.
        """
        if self.embedder is None:
            return 0
        ident = self.embedder_id()
        if self._embedded == (self.version(), ident):  # nothing was written since the last complete pass
            return 0
        if self.store.get_meta("embedder") != ident:
            with self.store.transaction() as db:
                db.db.execute("DELETE FROM kg_vectors")
                db.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('embedder', ?)", [ident])
            self._vec = None
        rows = self.store.query("SELECT n.id, n.name, n.text, n.type FROM kg_nodes n LEFT JOIN kg_vectors v "
                                "ON v.id=n.id WHERE v.id IS NULL")
        done = 0
        for part in _batches(rows, batch):
            texts = [_embed_text(r) for r in part]
            vecs = self.embedder.embed(texts)
            with self.store.transaction() as db:
                for r, v in zip(part, vecs):
                    db.db.execute("INSERT OR REPLACE INTO kg_vectors (id, dim, vec) VALUES (?, ?, ?)",
                                  [r["id"], len(v), pack(v)])
            done += len(part)
        if done:
            self._dirty = True
        # a search calls this before every vector query: without the mark, each query scanned the whole graph for
        # nodes without a vector. version() publishes this pass's own writes, so the mark is the version after them
        self._embedded = (self.version(), ident)
        return done

    def vectors(self) -> tuple[list[str], list[Sequence[float]]]:
        ids, vecs, _ = self.vector_index()
        return ids, vecs

    def vector_index(self) -> tuple[list[str], list[Sequence[float]], list[float]]:
        """The stored vectors with their ids and lengths (never 0), read and measured once per graph version: a
        search measured every stored vector's length on every query. Held as float32 arrays (see ``floats``)."""
        version = self.version()
        cached = self._vec
        if cached and cached[0] == version:
            return cached[1], cached[2], cached[3]
        rows = self.store.query("SELECT id, vec FROM kg_vectors")
        ids = [r["id"] for r in rows]
        vecs = [floats(r["vec"]) for r in rows]
        norms = [math.sqrt(sum(x * x for x in v)) or 1.0 for v in vecs]
        self._vec = (version, ids, vecs, norms)
        return ids, vecs, norms

    # -- walking: personalized PageRank -------------------------------------------------------------------
    def adjacency(self) -> dict[str, list[tuple[str, float]]]:
        version = self.version()
        cached = self._adj
        if cached and cached[0] == version:
            return cached[1]
        adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for r in self.store.query("SELECT src, dst, type, weight FROM kg_edges"):
            w = EDGE_WEIGHTS.get(r["type"], 1.0) * min(3.0, float(r["weight"] or 1.0))
            adj[r["src"]].append((r["dst"], w))
            adj[r["dst"]].append((r["src"], w))
        self._adj = (version, dict(adj))
        return self._adj[1]

    def ppr(self, seeds: dict[str, float], *, alpha: float = 0.5, eps: float = 1e-4,
            max_pushes: int = 200_000) -> dict[str, float]:
        """Personalized PageRank from weighted seeds by local forward push (Andersen–Chung–Lang).

        ``alpha`` is the probability to keep walking; a walk restarts at the seeds otherwise. 0.5 is HippoRAG's
        damping: mass stays near the question's entities (two or three hops), instead of drifting to the
        graph's hubs as with web-search PageRank's 0.85.
        """
        adj = self.adjacency()
        total = sum(max(0.0, w) for w in seeds.values())
        if total <= 0:
            return {}
        residual: dict[str, float] = {s: w / total for s, w in seeds.items() if w > 0}
        rank: dict[str, float] = defaultdict(float)
        queue = list(residual)
        queued = set(queue)
        pushes = 0
        while queue and pushes < max_pushes:
            u = queue.pop()
            queued.discard(u)
            ru = residual.get(u, 0.0)
            nbrs = adj.get(u, [])
            if not nbrs:
                rank[u] += ru
                residual[u] = 0.0
                continue
            rank[u] += (1 - alpha) * ru
            residual[u] = 0.0
            wsum = sum(w for _, w in nbrs) or 1.0
            share = alpha * ru / wsum
            for v, w in nbrs:
                residual[v] = residual.get(v, 0.0) + share * w
                if residual[v] > eps * max(1, len(adj.get(v, ()))) and v not in queued:
                    queue.append(v)
                    queued.add(v)
            pushes += 1
        return dict(rank)

    # -- export ----------------------------------------------------------------------------------------------
    def subgraph(self, ids: Iterable[str]) -> dict[str, Any]:
        idl = list(dict.fromkeys(ids))
        nodes = [n for n in (self.node(i) for i in idl) if n]
        return {"nodes": [_public(n) for n in nodes], "edges": self.edges(idl)}

    def export(self, fmt: str = "json", *, limit: int = 500, types: Iterable[str] | None = None) -> str:
        wanted = list(types or [])
        if wanted:
            marks = ",".join("?" for _ in wanted)
            rows = self.store.query(f"SELECT * FROM kg_nodes WHERE type IN ({marks}) ORDER BY rowid LIMIT ?",
                                    wanted + [limit])
        else:
            rows = self.store.query("SELECT * FROM kg_nodes ORDER BY rowid LIMIT ?", [limit])
        nodes = [_decode(r) for r in rows]
        edges = self.edges([n["id"] for n in nodes], limit=limit * 4)
        if fmt == "mermaid":
            return to_mermaid(nodes, edges)
        return json.dumps({"nodes": [_public(n) for n in nodes], "edges": edges}, ensure_ascii=False, indent=1)


def to_mermaid(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    alias = {n["id"]: f"n{i}" for i, n in enumerate(nodes)}
    lines = ["graph LR"]
    for n in nodes:
        label = clip(n["name"] or n["type"], 40).replace('"', "'")
        shape = ('[("{}")]' if n["type"] == "document" else '["{}"]' if n["type"] in TEXT_TYPES else '(("{}"))')
        lines.append(f"  {alias[n['id']]}{shape.format(n['type'] + ': ' + label)}")
    for e in edges:
        if e["src"] in alias and e["dst"] in alias:
            lines.append(f"  {alias[e['src']]} -->|{e['type']}| {alias[e['dst']]}")
    return "\n".join(lines)


def _embed_text(row: dict[str, Any]) -> str:
    if row.get("type") in TEXT_TYPES or row.get("type") == "document":
        return f"{row.get('name') or ''}\n{row.get('text') or ''}"[:4000]
    return f"{row.get('name') or ''}: {row.get('text') or ''}"[:2000]


def _decode(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    row = dict(row)
    row["attrs"] = loads(row.get("attrs"), {}) or {}
    return row


def _public(node: dict[str, Any]) -> dict[str, Any]:
    return {k: node.get(k) for k in ("id", "type", "name", "key", "text", "attrs", "source", "version", "updated")}


def _batches(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]
