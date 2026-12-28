"""Text utilities, the safe calculator, permissions, the store (its schema version and migrations, NG-506) and the
workspace."""
from __future__ import annotations

import json
import sqlite3

import pytest

from neuronium.events import Budget, BudgetExceeded
from neuronium import store as store_mod
from neuronium.store import SCHEMA_VERSION, SchemaTooNew, Store
from neuronium.tools.builtin import confine, safe_eval_math
from neuronium.tools.base import ToolError
from neuronium.tools.policy import Policy
from neuronium.util import _stem, clip, extract_json, head_tail, share, similarity, slugify, tokenize
from neuronium.workspace import Workspace


@pytest.mark.parametrize("a,b", [("studies", "study"), ("studied", "study"), ("graphs", "graph"),
                                 ("founded", "founder"), ("ромашку", "ромашка"), ("иваном", "иван"),
                                 ("петровым", "петров"), ("компании", "компания")])
def test_stemmer_merges_inflections(a: str, b: str) -> None:
    assert _stem(a) == _stem(b)


def test_stemmer_keeps_short_and_double_s_words() -> None:
    assert _stem("class") == "class"
    assert _stem("2026") == "2026"


def test_similarity_and_tokens() -> None:
    assert similarity("apples, pears, plums", "plums, pears and apples") == 1.0
    assert similarity("the cat sat", "a dog ran") == 0.0
    assert tokenize("The QUICK brown foxes!") == ["quick", "brown", "foxes"]


def test_extract_json_from_prose_and_fences() -> None:
    assert extract_json('Sure:\n```json\n{"a": [1, 2]}\n```\nthanks') == {"a": [1, 2]}
    assert extract_json('before {"b": {"c": 1}} after') == {"b": {"c": 1}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_text_helpers() -> None:
    assert clip("abcdef", 4) == "abc…"
    assert "cut" in head_tail("a" * 100, 20)
    assert slugify("Describe each item!") == "describe-each-item"


def test_a_budget_is_shared_short_texts_whole_and_long_ones_equally() -> None:
    assert share([300, 500, 14000, 8300], 48000) == 14000  # everything fits: the cap is the longest
    assert share([300, 500, 14000, 8300], 20000) == 10900  # all whole but the longest, which gets what is left
    assert share([300, 500, 14000, 8300], 12000) == 5600  # the two short ones whole, the long ones 5,600 each
    assert share([5000, 5000, 5000], 6000) == 2000 and share([], 100) == 100 and share([10], 0) == 0


def test_calculator_is_exact_and_safe() -> None:
    assert safe_eval_math("2**10 + sqrt(16)") == 1028
    assert safe_eval_math("7 // 2") == 3
    for bad in ('__import__("os")', "().__class__", "open('x')", "10**100000"):
        with pytest.raises(ToolError):
            safe_eval_math(bad)


def test_confine_rejects_escapes(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("x")
    assert confine(tmp_path, "a.txt") == (tmp_path / "a.txt").resolve()
    for bad in ("../outside", "/etc/passwd"):
        with pytest.raises(ToolError):
            confine(tmp_path, bad)


def test_policy_modes_and_rules() -> None:
    ask = Policy("ask", allow=["fs_write:docs/*"], deny=["shell:rm *"])
    assert ask.check("fs_read", "read", {"path": "x"}) == "allow"
    assert ask.check("remember", "internal", {}) == "allow"
    assert ask.check("fs_write", "write", {"path": "docs/a.md"}) == "allow"
    assert ask.check("fs_write", "write", {"path": "src/a.py"}) == "ask"
    assert ask.check("shell", "exec", {"command": "rm -rf /"}) == "deny"
    assert Policy("auto").check("shell", "exec", {"command": "ls"}) == "allow"
    assert Policy("auto", deny=["shell"]).check("shell", "exec", {}) == "deny"
    assert Policy("read-only").check("fs_write", "write", {}) == "deny"
    with pytest.raises(ValueError):
        Policy("yolo")


def test_the_tool_shortlist_offers_the_tool_a_long_description_matches(engine) -> None:
    """Regression: the planner's tool shortlist ranked by word overlap, which counts each shared word once and
    divides by the square root of the description's length. The one tool that reads text out of an image (its
    description long, saying "text" four times) fell behind four short text tools and three built-ins, so the
    planner was never offered it. Measured on TaskBench (benchmarks/shortlist.py); BM25 ranks it third."""
    from neuronium.tools.base import Tool

    params = {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]}
    for name, description in {
        "image_to_text": "Image to text models output a text from a given image. Image captioning or optical "
                         "character recognition can be considered as the most common applications of image to text.",
        "text_generation": "Generate text from a prompt.",
        "summarization": "Summarize a text.",
        "translation": "Translate a text into another language.",
        "text_to_image": "Generate an image from a text.",
    }.items():
        engine.tools.add(Tool(name, description, params, lambda args, ctx: "ok"))
    offered = [t.name for t in engine.tools.select("Extract the text from my screenshot example.jpg.", 5)]
    assert "image_to_text" in offered
    assert engine.tools.select("Extract the text", 5, include=["calc"])[0].name == "calc"  # a forced tool stays


def test_budget_stops_the_tree() -> None:
    b = Budget(max_llm_calls=2, max_ops=10, max_seconds=60)
    b.charge_llm()
    b.charge_llm()
    with pytest.raises(BudgetExceeded):
        b.charge_llm()
    c = Budget()
    c.cancel("stop")
    with pytest.raises(BudgetExceeded, match="stop"):
        c.charge_op()


def test_store_roundtrip_and_event_ids(tmp_path) -> None:
    s = Store(tmp_path / "x.db")
    first = s.insert("events", {"run_id": "r", "ts": "t", "type": "a", "node": None, "data": {"k": 1}})
    second = s.insert("events", {"run_id": "r", "ts": "t", "type": "b", "node": None, "data": [1]})
    assert second == first + 1
    assert json.loads(s.one("SELECT data FROM events WHERE id=?", [first])["data"]) == {"k": 1}
    with s.transaction():
        s.set_meta("k", "v")
    assert s.get_meta("k") == "v"
    s.close()


def _from_before_versions(path) -> None:
    """A store as Neuronium wrote it before the file named its shape: the tables, no ``schema_version``."""
    s = Store(path)
    s.insert("runs", {"id": "run_old", "task": "kept", "status": "ok"})
    s.execute("DELETE FROM meta WHERE key='schema_version'")
    s.close()


def test_a_store_names_its_shape_and_one_from_before_versions_opens_as_the_first(tmp_path) -> None:
    s = Store(tmp_path / "new.db")
    assert s.schema_version() == SCHEMA_VERSION and s.migrated == []
    s.close()
    assert not list(tmp_path.glob("*.bak"))  # a new file: nothing to copy
    _from_before_versions(tmp_path / "old.db")
    s = Store(tmp_path / "old.db")  # the first shape, brought up to date with a copy beside it
    assert s.schema_version() == SCHEMA_VERSION and s.one("SELECT task FROM runs")["task"] == "kept"
    assert s.migrated == list(range(2, SCHEMA_VERSION + 1))
    s.close()
    assert [b.name for b in tmp_path.glob("*.bak")] == ["old.db.v1.bak"]


def test_a_store_of_the_first_shape_gains_what_a_run_needs_to_go_on(tmp_path) -> None:
    """Version 2 (NG-501…504): the transcript, the calls that act, and a run's owner, lease and continuations. Version
    4 (NG-1501): what a graph came to as it ran. Version 5 (NG-1702): what is known of the rows of a result."""
    raw = sqlite3.connect(tmp_path / "v1.db")
    raw.executescript("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);"
                      "INSERT INTO meta VALUES ('schema_version', '1');"
                      "CREATE TABLE runs (id TEXT PRIMARY KEY, parent_id TEXT, root_id TEXT, kind TEXT, task TEXT, "
                      "task_type TEXT, skill TEXT, status TEXT, output TEXT, error TEXT, harness TEXT, arm TEXT, "
                      "score REAL, tokens INTEGER DEFAULT 0, calls INTEGER DEFAULT 0, depth INTEGER DEFAULT 0, "
                      "started TEXT, ended TEXT);"
                      "INSERT INTO runs (id, task, status) VALUES ('run_v1', 'kept', 'ok');")
    raw.commit()
    raw.close()
    s = Store(tmp_path / "v1.db")
    assert s.migrated == [2, 3, 4, 5] and s.schema_version() == SCHEMA_VERSION == 5
    cols = {r["name"] for r in s.query("PRAGMA table_info(runs)")}
    assert {"owner", "lease_until", "resumes", "settled", "carried"} <= cols
    assert s.one("SELECT task, resumes, settled FROM runs") == {"task": "kept", "resumes": 0, "settled": 0}
    tables = {r["name"] for r in s.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"transcript", "tool_calls", "op_states"} <= tables
    assert "going" in {r["name"] for r in s.query("PRAGMA table_info(graphs)")}
    assert "about" in {r["name"] for r in s.query("PRAGMA table_info(op_states)")}
    s.close()


def test_an_older_store_is_copied_then_brought_up_to_date_step_by_step(tmp_path, monkeypatch) -> None:
    _from_before_versions(tmp_path / "w.db")
    steps = []

    def two(s: Store) -> None:
        steps.append(2)
        s.ensure_columns("runs", {"owner_pid": "INTEGER"})
        s.ensure_columns("no_such_table_yet", {"x": "TEXT"})  # a table an old file lacks: created whole later

    def three(s: Store) -> None:
        steps.append(3)
        s.execute("UPDATE runs SET owner_pid=0")

    monkeypatch.setattr(store_mod, "SCHEMA_VERSION", 3)
    monkeypatch.setattr(store_mod, "MIGRATIONS", {1: two, 2: three})
    s = Store(tmp_path / "w.db")
    assert steps == [2, 3] and s.migrated == [2, 3] and s.schema_version() == 3
    assert s.one("SELECT owner_pid, task FROM runs") == {"owner_pid": 0, "task": "kept"}
    s.close()
    bak = sqlite3.connect(tmp_path / "w.db.v1.bak")
    assert bak.execute("SELECT task FROM runs").fetchone() == ("kept",)  # the file as it was, before any step
    assert "owner_pid" not in [r[1] for r in bak.execute("PRAGMA table_info(runs)")]
    bak.close()
    assert Store(tmp_path / "w.db").migrated == []  # opened again: already current


def test_a_step_that_fails_leaves_the_store_at_the_step_before(tmp_path, monkeypatch) -> None:
    _from_before_versions(tmp_path / "w.db")

    def broken(s: Store) -> None:
        s.ensure_columns("runs", {"owner_pid": "INTEGER"})
        raise RuntimeError("the step is wrong")

    monkeypatch.setattr(store_mod, "SCHEMA_VERSION", 2)
    monkeypatch.setattr(store_mod, "MIGRATIONS", {1: broken})
    with pytest.raises(RuntimeError, match="the step is wrong"):
        Store(tmp_path / "w.db")
    raw = sqlite3.connect(tmp_path / "w.db")
    assert "owner_pid" not in [r[1] for r in raw.execute("PRAGMA table_info(runs)")]  # rolled back whole
    raw.close()


def test_a_store_from_a_newer_neuronium_is_not_opened(tmp_path, capsys) -> None:
    s = Store(tmp_path / "w.db")
    s.set_meta("schema_version", str(SCHEMA_VERSION + 5))
    s.close()
    with pytest.raises(SchemaTooNew, match=f"its schema is version {SCHEMA_VERSION + 5}; this one knows up to "
                                           f"{SCHEMA_VERSION}"):
        Store(tmp_path / "w.db")
    from neuronium.cli import main

    ws = Workspace.init(tmp_path / "proj")
    s = Store(ws.db_path)
    s.set_meta("schema_version", "99")
    s.close()
    assert main(["--workspace", str(ws.home), "doctor"]) == 1  # said in a sentence, not a traceback
    assert "was written by a newer Neuronium (its schema is version 99" in capsys.readouterr().err


def test_workspace_init_find_and_secrets(tmp_path, monkeypatch) -> None:
    ws = Workspace.init(tmp_path)
    assert (tmp_path / ".neuronium" / "config.json").exists()
    assert "neuronium.db" in (tmp_path / ".neuronium" / ".gitignore").read_text()
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    found = Workspace.find(sub, env={})
    assert found.home == ws.home and found.project_root == tmp_path.resolve()
    found.set("harness.max_depth", 2)
    assert Workspace.find(sub, env={}).config["harness"]["max_depth"] == 2
    over = Workspace.find(sub, env={"NEURONIUM_MODEL": "m", "KEY": "v"})
    assert over.config["model"]["name"] == "m"
    assert over.secret("KEY") == "v" and over.secret("MISSING") == ""
    assert over.expand("Bearer ${KEY}") == "Bearer v"


def test_legacy_workspace_and_variables_still_work(tmp_path) -> None:
    """The engine was called Neurograd before it became Neuronium: an existing ``.neurograd/`` folder, its
    ``neurograd.db`` and the ``NEUROGRAD_*`` variables are still honoured, and the new names win."""
    legacy = tmp_path / "proj" / ".neurograd"
    legacy.mkdir(parents=True)
    (legacy / "neurograd.db").write_bytes(b"")
    nested = tmp_path / "proj" / "src"
    nested.mkdir()
    ws = Workspace.find(nested, env={"NEUROGRAD_MODEL": "old-name", "NEUROGRAD_API_KEY": "k1"})
    assert ws.home == legacy and ws.db_path.name == "neurograd.db"
    assert ws.config["model"]["name"] == "old-name"
    assert ws.secret("NEURONIUM_API_KEY") == "k1"
    both = Workspace.find(nested, env={"NEUROGRAD_MODEL": "old", "NEURONIUM_MODEL": "new"})
    assert both.config["model"]["name"] == "new"
    fresh = Workspace.init(tmp_path / "fresh")
    assert fresh.home.name == ".neuronium" and fresh.db_path.name == "neuronium.db"


def test_skill_md_with_the_legacy_graph_fence_imports(tmp_path) -> None:
    """Regression: SKILL.md files exported before the rename use a ``neurograd-graph`` fence."""
    from neuronium.skills.library import SkillLibrary

    md = tmp_path / "old-skill" / "SKILL.md"
    md.parent.mkdir()
    md.write_text('---\nname: old-skill\ndescription: an old export\n---\n\nDoc.\n\n```neurograd-graph\n'
                  '{"ops": [{"id": "s1", "kind": "llm", "prompt": "Say it: {{task}}"}], "edges": [], "output": "s1"}\n'
                  '```\n', encoding="utf-8")
    skill = SkillLibrary(Store()).import_md(md)
    assert skill.graph["ops"][0]["prompt"] == "Say it: {{task}}" and "neurograd-graph" not in skill.doc
