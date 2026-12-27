"""What a run changed in the working folder (DeepSeek Harness backlog NG-306): files added, modified and deleted by
any tool, ``shell`` included, with the lines the file tools changed; in the run's answer, as an event, over HTTP and
in the CLI; a run that only reads never walks the folder."""
from __future__ import annotations

import json
import os
from typing import Any

from neuronium.changes import MAX_FILES, Changes, line_delta, snapshot
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, ToolError, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


def _call(name: str, **args: Any) -> dict:
    return {"tool_calls": [{"name": name, "arguments": args}]}


def _rows(changes: dict | None) -> dict[str, dict]:
    return {f["path"]: f for f in (changes or {}).get("files") or []}


def test_shell_and_fs_edit_both_show_in_the_runs_changes(make_engine) -> None:
    """The backlog's own check: a file a command made and a file fs_edit changed are both in the summary."""
    e, _ = make_engine({"loop": [_call("shell", command="echo x > a.txt"), _call("fs_read", path="b.txt"),
                                 _call("fs_edit", path="b.txt", old="two\n", new="TWO\nTWO and a half\n"), "Done."],
                        "verify": PASS}, NO_EXPLORE)
    e.approver = lambda request: True
    (e.tools.root / "b.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (e.tools.root / "keep.txt").write_text("as it was\n", encoding="utf-8")
    r = e.run("Make a.txt and fix b.txt", mode="loop")
    assert r.ok
    rows = _rows(r.changes)
    assert set(rows) == {"a.txt", "b.txt"}  # keep.txt and the workspace's own files are not changes
    assert rows["a.txt"]["change"] == "added" and rows["a.txt"]["size_before"] is None
    assert rows["a.txt"]["size_after"] == 2 and "added" not in rows["a.txt"]  # a command's change: no line counts
    assert rows["b.txt"]["change"] == "modified" and (rows["b.txt"]["added"], rows["b.txt"]["removed"]) == (2, 1)
    assert (r.changes["added"], r.changes["modified"], r.changes["deleted"]) == (1, 1, 0)
    assert r.changes["lines"] == {"added": 2, "removed": 1} and r.changes["complete"] is True
    [event] = [ev["data"] for ev in e.events.of_run(r.run_id, ("workspace.changes",))]
    assert {k: v for k, v in event.items() if k != "depth"} == json.loads(json.dumps(r.changes))
    assert r.to_dict()["changes"] == r.changes


def test_a_run_that_only_reads_never_walks_the_folder(make_engine, monkeypatch) -> None:
    import neuronium.changes as changes

    walks: list[str] = []
    real = changes.snapshot
    monkeypatch.setattr(changes, "snapshot", lambda root, limit=MAX_FILES: walks.append(str(root)) or real(root, limit))
    e, _ = make_engine({"loop": [_call("fs_read", path="b.txt"), "It says one."], "verify": PASS}, NO_EXPLORE)
    (e.tools.root / "b.txt").write_text("one\n", encoding="utf-8")
    r = e.run("What does b.txt say?", mode="loop")
    assert r.ok and r.changes is None and walks == []
    assert not e.events.of_run(r.run_id, ("workspace.changes",))


def test_a_failed_run_still_says_what_it_changed(make_engine) -> None:
    def boom(args: dict, t: Any) -> str:
        raise ToolError("the printer is on fire")
    graph = SkillGraph.from_plan({"steps": [
        {"id": "w", "kind": "tool", "tool": "fs_write", "args": {"path": "out.txt", "content": "half\n"}},
        {"id": "p", "kind": "tool", "tool": "boom", "args": {}, "after": ["w"]}], "output": "p"})
    e, _ = make_engine({"repair": "not json"}, NO_EXPLORE)
    e.tools.add(Tool("boom", "Print it.", schema({}), boom, risk="write"))
    e.approver = lambda request: True
    r = e.run("write, then print", graph=graph, harness={"verify": False})
    assert r.status == "failed"
    assert _rows(r.changes)["out.txt"] == {"path": "out.txt", "change": "added", "size_before": None,
                                           "size_after": 5, "added": 1, "removed": 0}


def test_a_sub_agents_changes_count_in_the_runs_summary(make_engine) -> None:
    e, _ = make_engine({"loop": [_call("delegate", task="Write the notes"),
                                 _call("fs_write", path="notes.md", content="# Notes\n- one\n"), "Written.",
                                 "The sub-agent wrote them."], "verify": PASS}, NO_EXPLORE)
    e.approver = lambda request: True
    r = e.run("Have the notes written", mode="loop")
    assert r.ok and _rows(r.changes)["notes.md"]["added"] == 2


def test_off_in_the_harness_and_in_a_shadow_run(make_engine) -> None:
    write = _call("fs_write", path="a.txt", content="x\n")
    for harness in ({"changes": False}, {"_shadow": True}):
        e, _ = make_engine({"loop": [write, "Done."], "verify": PASS}, NO_EXPLORE)
        e.approver = lambda request: True
        r = e.run("Write a.txt", mode="loop", harness=harness)
        assert r.ok and r.changes is None and not e.events.of_run(r.run_id, ("workspace.changes",))


def test_the_cli_says_what_a_run_changed(make_engine) -> None:
    from neuronium.cli import App, Style, _changes_line

    e, _ = make_engine({"loop": [_call("fs_write", path="a.txt", content="x\ny\n"), "Done."], "verify": PASS},
                       NO_EXPLORE)
    e.approver = lambda request: True
    r = e.run("Write a.txt", mode="loop")
    app = App.__new__(App)
    app.style = Style(color=False)
    assert _changes_line(app, r.changes) == "  changed: a.txt (new)"
    modified = {"files": [{"path": "b.txt", "change": "modified", "added": 2, "removed": 1},
                          {"path": "c.txt", "change": "deleted"}], "more": 3}
    assert _changes_line(app, modified) == "  changed: b.txt (+2 −1) · c.txt (deleted) · 3 more"
    assert _changes_line(app, None) == "" and _changes_line(app, {"files": []}) == ""


def test_line_delta_counts_as_git_does() -> None:
    assert line_delta("a\nb\nc\n", "a\nB\nc\nd\n") == (2, 1)
    assert line_delta(None, "one\ntwo\n") == (2, 0)
    assert line_delta("one\ntwo\n", "") == (0, 2)
    assert line_delta("same\n", "same\n") == (0, 0)


def test_the_walk_skips_tool_folders_and_a_partial_one_claims_no_additions(tmp_path) -> None:
    for folder in (".git", "node_modules/pkg", ".neuronium", "src"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref\n")
    (tmp_path / "node_modules" / "pkg" / "i.js").write_text("x\n")
    (tmp_path / ".neuronium" / "neuronium.db").write_text("x\n")
    (tmp_path / "src" / "main.py").write_text("print(1)\n")
    (tmp_path / "README.md").write_text("# hi\n")
    assert sorted(snapshot(tmp_path).files) == ["README.md", "src/main.py"]
    part = snapshot(tmp_path, limit=1)
    assert part.complete is False and len(part.files) == 1
    ch = Changes(tmp_path, limit=1)
    ch.prepare()
    [only] = list(ch.before.files)
    assert only == "README.md"  # a folder's files in name order, then its folders
    (tmp_path / "zzz-new.txt").write_text("new\n")  # past the walk's end: not an addition it can tell
    target = tmp_path / only
    target.write_text(target.read_text() + "more\n")
    os.utime(target, ns=(1, 1))  # changed, whatever the clock's resolution
    summary = ch.summary()
    assert summary["complete"] is False and [f["path"] for f in summary["files"]] == [only]
    assert summary["files"][0]["change"] == "modified"
