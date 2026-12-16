"""The memory at scale (``Store``) and the host's search (``retrieval``): the same texts as ``Memory`` from a SQLite
file read one scope at a time, nothing of one user in another's context, forgetting that leaves no row behind,
consolidation as it falls due, and a host's search that is filtered by the host and checked again here.

Every persona below is synthetic; the users' ids are made up."""
from __future__ import annotations

import json
import random
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Any

import pytest

from pygmalion import (STORE_FORMAT, Index, Memory, Persona, PersonaSimulator, Selfhood, Store, passage, passages,
                       persona_time_prompt)
from pygmalion.contracts import RETRIEVAL, validate

CONSENT = {"by": "u_17", "at": "2026-02-01", "scope": "assistant memory"}
NOW = "2026-12-20T12:00"


def _fill(m: Memory | Store) -> Memory | Store:
    """The same assistant, its two users and their history, written into a ``Memory`` or a ``Store``."""
    m.add(Persona(id="asst", name="Aide", kind="assistant", born="2026-01-15", traits="Patient, precise, brief.",
                  periodization=((0.0, "pilot"), (0.5, "general availability"))))
    m.add(Persona(id="u_17", born="1990-04-12", synthetic=False, consent=CONSENT, traits="An operations lead."))
    m.add(Persona(id="u_42", born="1985-07-01", synthetic=False, consent={**CONSENT, "by": "u_42"}))
    m.meet("asst", "u_17", at="2026-02-01", role_a="user", role_b="assistant", closeness_a=0.3, closeness_b=0.2)
    m.meet("asst", "u_42", at="2026-03-01", role_a="user", role_b="assistant")
    m.record("asst", {"id": "release", "kind": "release", "text": "Got a new memory module from the developers",
                      "at": "2026-06-01", "salience": 0.7})
    m.interact("asst", "u_17", at="2026-02-03T10:00", kind="chat", interaction="digest",
               text_a="Helped plan a weekly email digest for the team",
               text_b="Asked the assistant to plan a weekly email digest", salience=0.6, valence_a=0.5)
    m.interact("asst", "u_17", at="2026-12-16T09:30", kind="chat", interaction="report",
               text_a="Drafted the quarterly report outline", text_b="Drafted a quarterly report outline")
    m.interact("asst", "u_42", at="2026-03-05", kind="chat", interaction="settlement",
               text_a="Explained a property settlement", text_b="Asked about a property settlement", salience=0.9)
    m.record("asst", {"id": "call", "kind": "group", "text": "A call with both users about the shared calendar",
                      "at": "2026-07-01", "people": ["u_17", "u_42"]})
    m.record("u_17", {"id": "promo", "kind": "job", "text": "Was promoted to head of operations",
                      "at": "2026-09-01", "salience": 0.9, "source": "u_17"})
    m.change("asst", "u_17", at="2026-10-01", closeness=0.7, role="regular user", note="Talks to it daily")
    return m


def _normal(d: dict[str, Any]) -> dict[str, Any]:
    return {**d, "summaries": sorted(d["summaries"], key=lambda s: json.dumps(s, sort_keys=True))}


def _same(m: Memory, st: Store, moment: str = NOW) -> None:
    """Everything a memory gives, the store gives too."""
    assert _normal(st.to_dict()) == _normal(m.to_dict())
    kept = st._db.execute("SELECT n FROM counts WHERE name='interactions'").fetchone()[0]
    assert kept == st._db.execute("SELECT count(*) FROM interactions").fetchone()[0]  # the count new ids start from
    links = st._db.execute("SELECT other, persona, event FROM event_links ORDER BY 1, 2, 3").fetchall()
    assert links == sorted((other, pid, e) for pid, e, grp in st._db.execute("SELECT persona, id, grp FROM events")
                           for other in grp.split(",") if other)  # one link per id of a record's group, no more
    assert {pid: st.scopes(pid) for pid in st.ids()} == {pid: m.scopes(pid) for pid in m.personas}
    for user in [pid for pid in st.ids() if pid != "asst" and st._linked("asst", pid)]:
        for query in ("", "digest report", "settlement"):
            assert st.context("asst", user, moment, query=query)["sha256"] == m.context("asst", user, moment,
                                                                                         query=query)["sha256"]
        assert st.relationship("asst", user, moment) == m.relationship("asst", user, moment)
    for pid in st.ids():
        for scope in st.scopes(pid):
            assert st.pyramid(pid, moment, scope=scope) == m.pyramid(pid, moment, scope=scope)


class Host:
    """A host's search held in a dict, with the family's Retriever methods. It filters as the contract says (owner,
    groups, before), unless ``leaky``; it ranks by the words a passage shares with the query, a synonym counting as
    the word (a stand-in for a semantic match the lexical search cannot make)."""

    def __init__(self, synonyms: dict[str, str] | None = None, *, leaky: bool = False) -> None:
        self.passages: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.searches: list[dict[str, Any]] = []
        self.synonyms = synonyms or {}
        self.leaky = leaky

    def index(self, namespace: str, items: list[dict[str, Any]]) -> int:
        for p in items:
            assert validate(p, RETRIEVAL) == [], p
            self.passages[(namespace, p["owner"], p["id"])] = p
        return len(items)

    def search(self, namespace: str, query: str, *, owner: str, k: int = 10, groups: list[str] | None = None,
               before: str | None = None) -> list[dict[str, Any]]:
        self.searches.append({"owner": owner, "groups": groups, "before": before})
        words = set(re.findall(r"\w+", query.lower()))
        words |= {self.synonyms[w] for w in words if w in self.synonyms}
        hits = []
        for (ns, o, pid), p in self.passages.items():
            if ns != namespace:
                continue
            if not self.leaky and (o != owner or (groups is not None and p["group"] not in groups)
                                   or (before is not None and p["at"] >= before)):
                continue
            score = len(words & set(re.findall(r"\w+", p["text"].lower())))
            if score:
                hits.append({"id": pid, "score": float(score)})
        return sorted(hits, key=lambda h: -h["score"])[:k]

    def forget(self, namespace: str, *, owner: str, ids: list[str] | None = None) -> int:
        gone = [key for key in self.passages if key[:2] == (namespace, owner) and (ids is None or key[2] in ids)]
        for key in gone:
            del self.passages[key]
        return len(gone)

    def owned(self, owner: str) -> dict[str, dict[str, Any]]:
        return {key[2]: p for key, p in self.passages.items() if key[1] == owner}


# == the same texts as a Memory ========================================================================================

def test_a_store_gives_what_a_memory_gives() -> None:
    m, st = _fill(Memory()), _fill(Store())
    _same(m, st)
    assert [s.to_dict() for s in st.consolidate("2026-12-01")] == [s.to_dict() for s in m.consolidate("2026-12-01")]
    m.reflect("asst", NOW, scope="self")
    st.reflect("asst", NOW, scope="self")
    _same(m, st)
    assert _normal(Store.from_memory(m).to_dict()) == _normal(m.to_dict())
    assert _normal(st.to_memory().to_dict()) == _normal(m.to_dict())


def test_a_store_and_a_memory_agree_on_random_operations() -> None:
    """A short run of the differential test the store was built against: random additions, meetings,
    interactions (some late, some with a repeated id), records, changes, consolidations, reflections and
    forgetting, on both; every answer, error and state must match."""
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()

    def call(target: Any, name: str, *args: Any, **kw: Any) -> Any:
        try:
            r = getattr(target, name)(*args, **kw)
        except (ValueError, KeyError) as e:
            return type(e).__name__, str(e)
        if isinstance(r, (tuple, list)):
            return [x.to_dict() if hasattr(x, "to_dict") else x for x in r]
        return r.to_dict() if hasattr(r, "to_dict") else r

    for seed in range(6):
        rng = random.Random(seed)
        m, st = Memory(), Store()
        now = datetime(2020 + seed, 1 + seed, 3, 9)
        people: list[str] = []

        def both(name: str, *args: Any, **kw: Any) -> None:
            assert call(st, name, *args, **kw) == call(m, name, *args, **kw), (seed, name, args, kw)

        both("add", Persona(id="asst", kind="assistant", born=now.isoformat()))
        for i in range(60):
            now += timedelta(minutes=rng.choice([30, 60 * 24, 60 * 24 * 5, 60 * 24 * 40]))
            op = rng.random()
            if op < 0.12 or not people:
                uid = f"u{len(people)}"
                both("add", Persona(id=uid, born=f"{rng.randint(1950, 2004)}-05-0{rng.randint(1, 9)}"))
                people.append(uid)
                if rng.random() < 0.85:
                    both("meet", "asst", uid, at=now.isoformat(), role_a="user", role_b="assistant")
            elif op < 0.5:
                at = now if rng.random() < 0.85 else now - timedelta(days=rng.randint(1, 300))
                said = ({"facts_b": [{"topic": rng.choice(["city", "work"]),
                                      "value": rng.choice([*words[:3], None])}]} if rng.random() < 0.2 else {})
                both("interact", "asst", rng.choice(people), at=at.isoformat(), kind="chat",
                     interaction=None if rng.random() < 0.9 else "i1", salience=round(rng.random(), 2),
                     text_a=f"Talked about {rng.choice(words)}", text_b=f"Asked about {rng.choice(words)}", **said)
            elif op < 0.62:
                who = rng.choice(people + ["asst"])
                at = now if rng.random() < 0.7 else now - timedelta(days=rng.randint(1, 900))
                fact = [{"topic": "city", "value": rng.choice(words[:3])}] if rng.random() < 0.3 else []
                both("record", who, {"kind": "life", "text": f"Private {rng.choice(words)}", "at": at.isoformat(),
                                     "salience": rng.choice([0.5, 0.9]), "facts": fact})
            elif op < 0.66 and len(people) >= 2:
                both("record", "asst", {"kind": "group", "text": "A call with two users", "at": now.isoformat(),
                                        "people": rng.sample(people, 2)})
            elif op < 0.72:
                both("change", "asst", rng.choice(people), at=now.isoformat(), closeness=round(rng.random(), 2))
            elif op < 0.84:
                both("consolidate", (now - timedelta(days=rng.choice([0, 1, 30]))).isoformat())
            elif op < 0.88:
                both("reflect", rng.choice(people + ["asst"]), now.isoformat(), scope=rng.choice(["all", "self"]))
            elif op < 0.92 and len(people) > 1:
                gone = rng.choice(people)
                both("forget", gone)
                people.remove(gone)
            else:
                who = rng.choice(people + ["asst"])
                ids = [e.id for e in m.persona(who).events]
                if ids:
                    both("forget_events", who, rng.sample(ids, min(len(ids), 2)))
            if i % 20 == 19:
                _same(m, st, now.isoformat())
        _same(m, st, now.isoformat())


# == one scope at a time ===============================================================================================

def test_a_scope_is_read_without_anyone_else() -> None:
    st, m = _fill(Store()), _fill(Memory())
    whole = m.persona("asst")
    for scope in ("self", "with:u_17", "self+u_17", "with:u_42", "self+u_42", "all"):
        read = st.persona("asst", scope)
        allowed = {"self": {""}, "with:u_17": {"u_17"}, "self+u_17": {"", "u_17"}, "with:u_42": {"u_42"},
                   "self+u_42": {"", "u_42"}}.get(scope)
        assert allowed is None or {read.group_of(e) for e in read.events} <= allowed
        assert read.view(scope).to_dict() == whole.view(scope).to_dict()  # the same view as the whole persona's
        assert read.scope_key(scope) == whole.scope_key(scope)
    assert [e.id for e in st.persona("asst", "self+u_17").events] == ["release", "digest", "report"]
    ctx = st.context("asst", "u_17", NOW, query="settlement calendar")
    assert not re.search("property settlement|shared calendar", ctx["text"])  # u_42's, and both users' together
    with pytest.raises(ValueError, match="scope"):
        st.persona("asst", "everyone")


def test_forgetting_a_user_leaves_no_row_that_names_them(tmp_path) -> None:
    path = tmp_path / "memory.db"
    with _fill(Store(path)) as st:
        st.consolidate("2026-12-31")
        st.reflect("asst", NOW, scope="with:u_17")
        counts = st.forget("u_17")
        assert counts["personas"] == 1 and counts["relations"] == 1 and counts["summaries"] > 0
        assert "u_17" not in st and st.scopes("asst") == ["self", "with:u_42", "all"]
        st.vacuum()
    db = sqlite3.connect(path)
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    rows = [(t, row) for t in tables for row in db.execute(f"SELECT * FROM {t}")]
    assert [r for r in rows if "u_17" in json.dumps(r) or "digest" in json.dumps(r)] == []
    assert any("settlement" in json.dumps(r) for r in rows)  # the other user's history stays
    db.close()


def _users(n: int) -> Store:
    """An assistant and ``n`` users with the same short history each, consolidated."""
    st = Store()
    st.add(Persona(id="asst", name="Aide", kind="assistant", born="2026-01-15"))
    for i in range(n):
        uid = f"u_{i}"
        st.add(Persona(id=uid, born="1990-04-12", synthetic=False, consent={**CONSENT, "by": uid}))
        st.meet("asst", uid, at="2026-02-01", role_a="user", role_b="assistant")
        for month in (3, 4, 5):
            st.interact("asst", uid, at=f"2026-0{month}-1{i % 9}T10:00", kind="chat",
                        text_a=f"Helped {uid} with the plan", text_b="Asked the assistant about the plan")
    st.consolidate(NOW)
    return st


def _steps(st: Store, call: Any) -> int:
    """How much work SQLite does for ``call``, in hundreds of its virtual machine's steps."""
    n = [0]

    def tick() -> int:
        n[0] += 1
        return 0

    st._db.set_progress_handler(tick, 100)
    try:
        call()
    finally:
        st._db.set_progress_handler(None, 100)
    return n[0]


def test_forgetting_costs_the_same_however_many_other_users_there_are() -> None:
    """Regression: forgetting a user read every summary and every record link in the file, and forgetting one record
    read all the assistant's summaries: 1.1 s per user among 50,000. Only rows about that user or record are read
    now."""
    small, large = _users(5), _users(60)
    for st in (small, large):
        assert st._db.execute("SELECT count(*) FROM summaries").fetchone()[0] > 0
    one = "SELECT id FROM events WHERE persona='asst' AND grp='u_1' ORDER BY at LIMIT 1"
    cost = {}
    for name, st in (("small", small), ("large", large)):
        record = st._db.execute(one).fetchone()[0]
        cost[name] = (_steps(st, lambda: st.forget_events("asst", [record])), _steps(st, lambda: st.forget("u_0")))
    assert cost["large"][0] < 2 * cost["small"][0], cost
    assert cost["large"][1] < 2 * cost["small"][1], cost


def test_forgetting_records_matches_a_memory_and_requeues_their_periods() -> None:
    m, st = _fill(Memory()), _fill(Store())
    m.consolidate("2026-12-31")
    st.consolidate("2026-12-31")
    assert st.forget_events("asst", ["digest"]) == m.forget_events("asst", ["digest"])
    _same(m, st)
    assert [s.to_dict() for s in st.consolidate("2026-12-31")] == [s.to_dict() for s in m.consolidate("2026-12-31")]
    _same(m, st)
    with pytest.raises(KeyError, match="no record"):
        st.forget_events("asst", ["never"])


# == consolidation as it falls due =====================================================================================

def test_consolidation_takes_only_what_is_due_and_follows_a_late_record() -> None:
    m, st = _fill(Memory()), _fill(Store())
    first = st.consolidate("2026-12-31")
    assert first and [s.key for s in first] == [s.key for s in m.consolidate("2026-12-31")]
    assert st.consolidate("2026-12-31") == []  # nothing is written twice
    due = [r[0] for r in st._db.execute("SELECT due FROM pending")]
    assert due and min(due) > "2026-12-31"  # what is left falls due later
    for target in (m, st):
        target.record("u_42", {"id": "late", "kind": "life", "text": "Moved to a new flat", "at": "2026-04-10"})
    late = st.consolidate("2026-12-31")
    assert late and [s.to_dict() for s in late] == [s.to_dict() for s in m.consolidate("2026-12-31")]
    assert all(s.persona == "u_42" and "late" in s.covers for s in late if s.level == "day")
    _same(m, st)


def test_a_first_meeting_and_a_second_change_the_scopes_kept() -> None:
    m, st = Memory(), Store()
    for target in (m, st):
        target.add(Persona(id="asst", kind="assistant", born="2026-01-01"))
        target.record("asst", {"id": "boot", "text": "Started", "at": "2026-01-02"})
        target.add(Persona(id="u_1", born="1990-01-01"))
        target.add(Persona(id="u_2", born="1991-01-01"))
    assert st.scopes("asst") == ["all"]
    for target in (m, st):
        target.meet("asst", "u_1", at="2026-02-01", role_a="user", role_b="assistant")
    assert st.scopes("asst") == ["self", "with:u_1", "all"]
    for target in (m, st):
        target.meet("asst", "u_2", at="2026-03-01", role_a="user", role_b="assistant")
        target.consolidate("2026-06-01")
    assert st.scopes("asst") == ["self", "with:u_1", "with:u_2"]
    _same(m, st, "2026-06-01")


# == the file ==========================================================================================================

def test_a_store_reopens_with_the_same_contexts(tmp_path) -> None:
    path = tmp_path / "memory.db"
    with _fill(Store(path)) as st:
        st.consolidate("2026-12-01")
        before = {u: st.context("asst", u, NOW, query="digest")["sha256"] for u in ("u_17", "u_42")}
        state = st.to_dict()
    with Store(path) as again:
        assert again.ids() == ["asst", "u_17", "u_42"] and len(again) == 3
        assert {u: again.context("asst", u, NOW, query="digest")["sha256"] for u in ("u_17", "u_42")} == before
        assert again.to_dict() == state
        assert again.consolidate("2026-12-01") == []  # the queue is in the file too


def test_a_file_of_another_format_is_refused(tmp_path) -> None:
    path = tmp_path / "other.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("INSERT INTO meta VALUES ('format', 'pygmalion.store/0')")
    db.commit()
    db.close()
    with pytest.raises(ValueError, match=re.escape(STORE_FORMAT)):
        Store(path)


def test_a_store_refuses_what_a_memory_refuses() -> None:
    st = _fill(Store())
    with pytest.raises(ValueError, match="already"):
        st.add(Persona(id="u_17", born="1990-01-01"))
    st.add(Persona(id="u_9", born="1990-01-01"))
    with pytest.raises(ValueError, match="have not met"):
        st.interact("asst", "u_9", at=NOW, kind="chat", text_a="a", text_b="b")
    with pytest.raises(ValueError, match="already recorded"):
        st.interact("asst", "u_17", at=NOW, kind="chat", interaction="digest", text_a="a", text_b="b")
    with pytest.raises(ValueError, match="empty store"):
        st.load([Persona(id="u_8", born="1990-01-01")])
    with pytest.raises(KeyError):
        st.persona("nobody")


# == regressions in Memory, found by the differential test =============================================================

@pytest.mark.parametrize("make", [Memory, Store])
def test_a_meeting_links_both_sides_or_neither(make) -> None:
    """Regression: when the second side of a meeting was refused, the first side kept its new relation, and the
    memory held a link only one persona knew of."""
    m = make()
    m.add(Persona(id="asst", kind="assistant", born="2026-01-01"))
    m.add(Persona.from_dict({"id": "u_1", "born": "1990-01-01", "relations": [{"id": "asst", "role": "neighbour"}]}))
    with pytest.raises(ValueError, match="relation ids repeat"):
        m.meet("asst", "u_1", at="2026-02-01", role_a="user", role_b="assistant")
    assert m.persona("asst").relations == [] and m.scopes("asst") == ["all"]


@pytest.mark.parametrize("make", [Memory, Store])
def test_consolidation_writes_nothing_when_a_persona_is_not_born_yet(make) -> None:
    """Regression: consolidating up to a date before one persona's birth wrote the summaries of the personas
    added before it, then failed: half a consolidation."""
    m = make()
    m.add(Persona(id="asst", kind="assistant", born="2026-01-01"))
    m.record("asst", {"id": "boot", "text": "Started", "at": "2026-01-02"})
    m.add(Persona(id="late", kind="assistant", born="2026-06-01"))
    with pytest.raises(ValueError, match="born"):
        m.consolidate("2026-03-01")
    assert len(m.summaries) == 0
    assert m.consolidate("2026-03-01", personas=["asst"])


# == the host's search =================================================================================================

def test_records_are_passages_of_the_family_contract(rich) -> None:
    items = passages(rich)
    assert len(items) == len(rich.events) and all(validate(p, RETRIEVAL) == [] for p in items)
    wedding = passage(rich, next(e for e in rich.events if e.id == "wedding"))
    assert wedding["owner"] == "persona_rich" and wedding["group"] == ""
    assert wedding["at"] == "2024-08-10T00:00:00.000000"
    st = _fill(Store(retriever=Host()))
    host = st.index.retriever
    assert host.owned("asst")["digest"]["group"] == "u_17" and host.owned("asst")["call"]["group"] == "u_17,u_42"
    assert host.owned("u_17")["digest"]["group"] == "asst" and host.owned("u_17")["promo"]["group"] == ""
    assert {key[0] for key in host.passages} == {"pygmalion"}


def test_the_host_finds_what_the_words_do_not() -> None:
    st = _fill(Store(retriever=Host({"bulletin": "digest"})))
    p = st.persona("u_17", "self+asst")
    alone = persona_time_prompt(p, NOW, query="bulletin", scope="self+asst")
    helped = persona_time_prompt(p, NOW, query="bulletin", scope="self+asst", retriever=st.index)
    assert "Nothing remembered bears on it" in alone["text"]
    assert "Nothing remembered bears on it" not in helped["text"] and "digest" in helped["used"]["events"]
    host = st.index.retriever
    assert host.searches[-1] == {"owner": "u_17", "groups": ["", "asst"], "before": "2026-12-20T12:00:00.000000"}
    host.searches.clear()
    st.context("asst", "u_17", NOW, query="bulletin")
    assert host.searches == [{"owner": "asst", "groups": [""], "before": "2026-12-20T12:00:00.000000"},
                             {"owner": "u_17", "groups": ["", "asst"], "before": "2026-12-20T12:00:00.000000"}]
    with pytest.raises(ValueError, match="not to both"):
        persona_time_prompt(p, NOW, query="bulletin", selfhood=Selfhood(p), retriever=st.index)


def test_a_host_that_ignores_the_filters_leaks_nothing() -> None:
    st = _fill(Store(retriever=Host(leaky=True)))
    me = Selfhood(st.persona("u_17", "self+asst"), retriever=st.index, groups=Persona.groups("self+asst"))
    assert me.search(NOW, "property settlement calendar") == []  # u_42's, and the assistant's group call
    assert set(me.foreign) == {"settlement", "call"}
    ctx = st.context("asst", "u_17", NOW, query="property settlement calendar")
    assert not re.search("a property settlement|shared calendar", ctx["text"])
    early = Selfhood(st.persona("u_17"), retriever=st.index)
    assert early.search("2026-05-01", "quarterly report outline") == [] and "report" in early.foreign  # not yet


def test_the_host_forgets_with_the_store() -> None:
    st = _fill(Store(retriever=Host()))
    host = st.index.retriever
    st.forget_events("asst", ["report"])
    assert "report" not in host.owned("asst") and "report" not in host.owned("u_17")  # both sides of it
    st.forget("u_17")
    assert host.owned("u_17") == {}
    assert all("u_17" not in p["group"] for p in host.passages.values())
    assert set(host.owned("asst")) == {"release", "settlement"} and set(host.owned("u_42")) == {"settlement"}
    host.passages.clear()
    assert st.reindex() == 3 and set(host.owned("asst")) == {"release", "settlement"}
    with pytest.raises(ValueError, match="no retriever"):
        Store().reindex()


def test_an_index_takes_only_a_retriever() -> None:
    with pytest.raises(TypeError, match="lacks forget"):
        Index(type("Half", (), {"index": lambda *a: 0, "search": lambda *a, **k: []})())
    with pytest.raises(ValueError, match="namespace"):
        Index(Host(), " ")
    odd = Host()
    odd.search = lambda *a, **k: ["digest"]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="hit"):
        Index(odd).search("digest", owner="u_17", k=3)


def test_a_simulator_keeps_the_host_in_step_with_its_file(rich_data) -> None:
    host = Host({"wedding": "wedding"})
    host.index("pygmalion", [{"format": RETRIEVAL, "id": "removed", "owner": "persona_rich", "group": "",
                              "at": "2020-01-01T00:00:00.000000", "text": "A record no longer in the file"}])
    sim = PersonaSimulator({"persona_rich": rich_data}, retriever=host)
    assert "removed" not in host.owned("persona_rich") and len(host.owned("persona_rich")) == len(rich_data["events"])
    found = sim.selfhood("persona_rich").search("2026-01-01", "wedding")
    assert found and found[0]["event"] == "wedding"


def test_a_record_is_checked_when_written_and_not_again_when_read() -> None:
    from pygmalion import Event

    st = _fill(Store())
    with pytest.raises(ValueError, match="third person"):
        st.record("u_17", {"id": "mine", "text": "I was promoted", "at": "2026-09-02"})
    with pytest.raises(ValueError, match="third person"):
        st.interact("asst", "u_17", at=NOW, kind="chat", text_a="We talked", text_b="Talked")
    st.context("asst", "u_17", NOW, query="digest")  # reads every record of the scope back
    with pytest.raises(ValueError, match="third person"):  # and the reading leaves the check on everywhere else
        Event(id="x", kind="day", text="My day", at="2026-01-01")


def test_a_record_is_parsed_once_and_a_forgotten_one_never_comes_back() -> None:
    st = _fill(Store())
    first, again = st.persona("u_17").events, st.persona("u_17").events
    assert first and all(a is b for a, b in zip(first, again, strict=True))  # read twice, parsed once
    gone = first[0].id
    st.forget_events("u_17", [gone])
    assert gone not in {e.id for e in st.persona("u_17").events}
    m = _fill(Memory())
    m.forget_events("u_17", [gone])
    _same(m, st)
