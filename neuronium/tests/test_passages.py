"""Plug-ins' own data in the search (``data/passages.py``): the family's Retriever over ``neurograd.retrieval/1``
passages, filtered by owner, groups and time before anything is ranked.

The same behaviour is checked on SQLite always, and on PostgreSQL with pgvector only when a test database is named
in ``NEURONIUM_TEST_PG_DSN`` (CI does not set it, so there they are skipped; they were run against PostgreSQL 16
with pgvector 0.6.0). Every passage below is made up."""
from __future__ import annotations

import math
import os
import uuid
from pathlib import Path
from typing import Any

import pytest

from neuronium import Engine
from neuronium.contracts import RETRIEVAL
from neuronium.data.passages import PgPassages, SqlitePassages, open_passages
from neuronium.models.embed import HashingEmbedder

PG_DSN = os.environ.get("NEURONIUM_TEST_PG_DSN", "")


def _p(pid: str, text: str, *, owner: str = "u_1", group: str = "", at: str = "2026-01-01T00:00:00.000000",
       kind: str | None = "note") -> dict[str, Any]:
    return {"format": RETRIEVAL, "id": pid, "owner": owner, "group": group, "at": at, "text": text, "kind": kind}


class Concepts:
    """A stand-in for an embedding model: a text's vector counts the concepts its words name, so texts that share
    no word can still mean the same."""

    offline = False
    min_similarity = 0.5
    CONCEPTS = {"car": 0, "automobile": 0, "vehicle": 0, "bread": 1, "loaf": 1, "bakery": 1, "rain": 2}

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0, 0.0, 0.0, 0.01]  # never all zero
            for word in text.lower().split():
                if word in self.CONCEPTS:
                    v[self.CONCEPTS[word]] += 1.0
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


@pytest.fixture(params=["sqlite", "pgvector"])
def make(request, tmp_path: Path):
    """``make(embedder=None)`` → a passages store of the backend under test, empty."""
    made: list[Any] = []

    def build(embedder: Any = None, **kw: Any):
        if request.param == "sqlite":
            store = SqlitePassages(tmp_path / f"p{len(made)}.db", embedder, **kw)
        else:
            if not PG_DSN:
                pytest.skip("no PostgreSQL test database (NEURONIUM_TEST_PG_DSN)")
            store = PgPassages(PG_DSN, embedder, table=f"t_{uuid.uuid4().hex[:12]}", **kw)
        made.append(store)
        return store

    yield build
    for store in made:
        if isinstance(store, PgPassages):
            with store._conn.cursor() as cur:
                cur.execute(f"DROP TABLE IF EXISTS {store.table}")
            store._conn.commit()
        store.close()


# == filters before ranking ============================================================================================

def test_an_owner_gets_their_best_even_when_others_rank_higher(make) -> None:
    store = make()
    store.index("pyg", [_p(f"a{i}", "invoice invoice invoice overdue", owner="u_big") for i in range(300)])
    store.index("pyg", [_p("mine", "an invoice from the landlord", owner="u_small")])
    assert store.search("pyg", "invoice", owner="u_small", k=1) == [{"id": "mine", "score": round(1 / 61, 6)}]
    assert len(store.search("pyg", "invoice", owner="u_big", k=5)) == 5


def test_a_word_repeated_right_after_itself_counts_twice(make) -> None:
    """Regression: the count of a word in a passage missed a repeat right after it (" rain rain " held one), so a
    passage that said a word twice in a row ranked as if it had said it once."""
    store = make()
    store.index("pyg", [_p("x_adjacent", "rain rain wind"), _p("b_apart", "rain wind rain"),
                        _p("a_once", "rain wind cloud")])
    assert [h["id"] for h in store.search("pyg", "rain", owner="u_1", k=3)] == ["b_apart", "x_adjacent", "a_once"]


def test_groups_and_time_narrow_the_candidates(make) -> None:
    store = make()
    store.index("pyg", [_p(f"shared{i}", "budget budget budget", group="u_2") for i in range(40)]
                + [_p("own", "the budget for the trip", group=""),
                   _p("both", "a budget call", group="u_2,u_3"),
                   _p("later", "budget again", at="2026-06-01T00:00:00.000000")])
    assert [h["id"] for h in store.search("pyg", "budget", owner="u_1", k=3, groups=[""])] == ["later", "own"]
    assert [h["id"] for h in store.search("pyg", "budget", owner="u_1", k=1, groups=["u_2,u_3"])] == ["both"]
    early = store.search("pyg", "budget", owner="u_1", k=50, groups=[""], before="2026-03-01T00:00:00.000000")
    assert [h["id"] for h in early] == ["own"]
    assert store.search("pyg", "budget", owner="u_1", groups=[]) == []  # no group: nothing, not everything
    assert len(store.search("pyg", "budget", owner="u_1", k=100)) == 43  # no groups named: every group


def test_namespaces_and_owners_are_apart_and_forgetting_follows_them(make) -> None:
    store = make()
    store.index("pyg", [_p("x", "the garden", owner="u_1"), _p("y", "the garden shed", owner="u_1"),
                        _p("x", "the garden", owner="u_2")])
    store.index("other", [_p("x", "the garden", owner="u_1")])
    assert store.forget("pyg", owner="u_1", ids=["x"]) == 1
    assert [h["id"] for h in store.search("pyg", "garden", owner="u_1")] == ["y"]
    assert store.forget("pyg", owner="u_1") == 1
    assert store.search("pyg", "garden", owner="u_1") == []
    assert [h["id"] for h in store.search("pyg", "garden", owner="u_2")] == ["x"]
    assert [h["id"] for h in store.search("other", "garden", owner="u_1")] == ["x"]
    assert store.forget("pyg", owner="u_9", ids=[]) == 0


def test_a_passage_indexed_again_is_replaced(make) -> None:
    store = make()
    store.index("pyg", [_p("n1", "a note about tulips")])
    store.index("pyg", [_p("n1", "a note about roses", group="u_2")])
    assert store.search("pyg", "tulips", owner="u_1") == []
    assert store.search("pyg", "roses", owner="u_1", groups=[""]) == []
    assert [h["id"] for h in store.search("pyg", "roses", owner="u_1", groups=["u_2"])] == ["n1"]


def test_only_the_contract_is_indexed_and_requests_are_checked(make) -> None:
    store = make()
    with pytest.raises(ValueError, match="passage 1 is not neurograd.retrieval/1"):
        store.index("pyg", [_p("ok", "fine"), {**_p("bad", "no owner"), "owner": ""}])
    with pytest.raises(ValueError, match="not neurograd.retrieval/1"):
        store.index("pyg", [_p("bad", "a date only", at="2026-01-01")])
    assert store.search("pyg", "fine", owner="u_1") == []  # a refused batch writes nothing
    with pytest.raises(ValueError, match="owner"):
        store.search("pyg", "fine", owner=" ")
    with pytest.raises(ValueError, match="k must"):
        store.search("pyg", "fine", owner="u_1", k=0)
    with pytest.raises(ValueError, match="before is a moment"):
        store.search("pyg", "fine", owner="u_1", before="2026-01-01")
    with pytest.raises(ValueError, match="namespace"):
        store.index(" ", [_p("ok", "fine")])
    with pytest.raises(ValueError, match="owner"):
        store.forget("pyg", owner="")


# == vectors ===========================================================================================================

def test_a_model_finds_by_meaning_within_the_filters(make) -> None:
    store = make(Concepts())
    store.index("pyg", [_p("car", "bought a red car"), _p("bread", "fresh bread from the bakery"),
                        _p("theirs", "an automobile show", owner="u_2")])
    assert [h["id"] for h in store.search("pyg", "automobile", owner="u_1")] == ["car"]  # no word in common
    assert [h["id"] for h in store.search("pyg", "loaf", owner="u_1")] == ["bread"]
    assert store.search("pyg", "rain", owner="u_1") == []  # below the model's similarity floor


def test_the_offline_embedder_keeps_no_vectors(tmp_path: Path) -> None:
    store = SqlitePassages(tmp_path / "p.db", HashingEmbedder())
    assert store.embedder is None
    store.index("pyg", [_p("a", "a short note")])
    assert store._db.execute("SELECT count(*) FROM passages WHERE vec IS NOT NULL").fetchone()[0] == 0
    assert [h["id"] for h in store.search("pyg", "note", owner="u_1")] == ["a"]
    store.close()
    semantic = SqlitePassages(":memory:", Concepts())
    semantic.index("pyg", [_p("a", "a car")])
    assert semantic._db.execute("SELECT count(*) FROM passages WHERE vec IS NOT NULL").fetchone()[0] == 1
    assert semantic.count("pyg") == 1 and semantic.count("other") == 0


# == configuration and the engine ======================================================================================

def test_the_config_names_the_backend_and_the_secret_stays_in_the_environment(tmp_path: Path) -> None:
    store = open_passages({}, home=tmp_path, embedder=None, secret=lambda var: "")
    assert isinstance(store, SqlitePassages) and store.path == str(tmp_path / "passages.db")
    store.close()
    with pytest.raises(ValueError, match="NEURONIUM_PG_DSN, which is not set"):
        open_passages({"backend": "pgvector"}, home=tmp_path, embedder=None, secret=lambda var: "")
    with pytest.raises(ValueError, match="MY_DSN"):
        open_passages({"backend": "pgvector", "dsn_env": "MY_DSN"}, home=tmp_path, embedder=None,
                      secret=lambda var: "")
    with pytest.raises(ValueError, match="sqlite or pgvector"):
        open_passages({"backend": "redis"}, home=tmp_path, embedder=None, secret=lambda var: "")
    with pytest.raises(ValueError, match="table name"):
        PgPassages("", connect=lambda dsn: None, table="x; DROP TABLE y")
    with pytest.raises(ValueError, match="connection string"):
        PgPassages("")


class Twin:
    """A simulator plug-in that keeps data of its own and asks the host to search it."""

    name = "twin"

    def __init__(self, retriever: Any = None) -> None:
        self.retriever = retriever

    def predict(self, persona: str, as_of: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []

    def simulate(self, persona: str, as_of: str, app: dict[str, Any]) -> dict[str, Any]:
        return {}


class Loose(Twin):
    """A plug-in that takes any options: it did not ask for a retriever, so it is not given one."""

    def __init__(self, **options: Any) -> None:
        super().__init__(options.get("retriever"))
        self.options = options


def test_a_plugin_that_names_a_retriever_gets_the_engines(engine) -> None:
    home = Path(engine.workspace.home)
    assert not (home / "passages.db").exists()  # opened when a plug-in asks for it, not before
    twin = engine.plugins.load("twin", {"use": f"{__name__}:Twin"})
    assert twin is not None and twin.retriever is engine.passages and isinstance(engine.passages, SqlitePassages)
    loose = engine.plugins.load("loose", {"use": f"{__name__}:Loose"})
    assert loose is not None and "retriever" not in loose.options
    own = object()
    assert engine.plugins.load("own", {"use": f"{__name__}:Twin", "options": {"retriever": own}}).retriever is own
    twin.retriever.index("twin", [_p("a", "a note")])
    assert (home / "passages.db").exists()


def test_an_engine_with_a_model_embedder_keeps_vectors(tmp_path: Path) -> None:
    with Engine(tmp_path, config={}, env={}) as e:
        assert e.passages.embedder is None  # the offline hashing embedder: words only
    with Engine(tmp_path / "b", config={}, env={}) as e:
        e.embedder = Concepts()  # as a configured embedding model would be, before a plug-in asks
        assert isinstance(e.passages.embedder, Concepts)
