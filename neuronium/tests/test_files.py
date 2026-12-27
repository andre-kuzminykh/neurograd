"""The files and pages a task goes through, and the project's folder as a graph (NG-1404): ``files``, what the events of
a call say of them, the graph of operations that keeps them, and the routes a page reads the folder through."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest

from neuronium.files import FOUND, Folder, about, place, places
from neuronium.opgraph import OpGraph
from neuronium.serve.http import Api
from neuronium.tools.base import Tool, ToolRegistry, schema
from neuronium.tools.builtin import builtin_tools
from neuronium.tools.search import search_tools

from test_documents import _workbook  # noqa: E402
from test_opgraph import fold  # noqa: E402
from test_pictures import png  # noqa: E402
from test_watch import KEY, TOKEN, ask  # noqa: E402

PASS = {"pass": True, "score": 0.9, "issues": []}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A small project: two documents, a table, some code, and what a listing leaves out."""
    for path, text in {
        "README.md": "# Bakery\nPrices are in [the table](data/prices.csv), the plan is [[plan]]. See also config.",
        "notes/plan.md": "Ask for flour first. Totals: data/prices.csv and https://example.com/prices.csv",
        "data/prices.csv": "item,price\nflour,3\n", "app/__init__.py": "", "app/store.py": "import json\n",
        "app/main.py": "from .store import load\nfrom . import store\nimport os\n", "web/a.js": "import {b} from './b'\n",
        "web/b.js": "export const b = 1\n", "one/config.md": "one", "two/config.md": "two",
        ".env": "SECRET_KEY=abcdefghijkl", ".git/config": "[core]", "node_modules/x/index.js": "x"}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    return tmp_path


# == what a call is about =======================================================================================
def test_a_call_says_which_file_or_page_it_is_about(root: Path) -> None:
    tools = {t.name: t for t in builtin_tools()}

    def said(name: str, **args: Any) -> list[dict[str, str]]:
        return about(tools[name], args, root)

    assert said("fs_read", path="./notes/../README.md") == [{"path": "README.md", "how": "read"}]
    assert said("fs_read", path=str(root / "data" / "prices.csv")) == [{"path": "data/prices.csv", "how": "read"}]
    assert said("fs_read", path="none.txt") == []  # it reads nothing: there is no such file
    assert said("fs_write", path="out/new.md", content="x") == [{"path": "out/new.md", "how": "wrote"}]
    assert said("fs_edit", path="README.md", old="a", new="b") == [{"path": "README.md", "how": "wrote"}]
    assert said("fs_write", path="../out.md", content="x") == said("fs_write", path="notes", content="x") == []
    assert said("fs_read", path=".env") == said("fs_list", path="notes") == said("calc", expression="1+1") == []
    assert said("http_get", url="https://me:secret@example.com:8443/a?b=1#part") == \
        [{"url": "https://example.com:8443/a?b=1", "how": "read"}]
    sent = Tool("send_file", "", schema({"path": "string"}), lambda a, t: "", "internal", meta={"how": "sent"})
    assert about(sent, {"path": "README.md"}, root) == [{"path": "README.md", "how": "sent"}]
    screen = Tool("look", "", schema({"path": "string"}), lambda a, t: "", meta={"sensitive": True})
    assert about(screen, {"path": "README.md"}, root) == []  # nothing of a screen is kept


def test_a_search_says_which_files_and_pages_it_came_to(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[tuple[str, dict[str, Any]]] = []

    class Seen:
        run_id = node = None
        harness: dict[str, Any] = {}
        emit = staticmethod(lambda type, **data: said.append((type, data)))
        h = staticmethod(lambda key, default=None: default)

    registry = ToolRegistry(root=root)
    for tool in [*builtin_tools(), *search_tools({"provider": "searxng", "base_url": "http://search.example"}, str, lambda *a: (
            200, b'{"results": [{"title": "A", "url": "https://a.example/1"}, {"title": "B", "url": "https://b.example/"}]}'))]:
        registry.add(tool)
    registry.policy.mode = "auto"
    assert registry.call("fs_grep", {"pattern": "prices"}, ctx=Seen()).ok  # type: ignore[arg-type]
    assert said[-1][1]["files"] == [{"path": "README.md", "how": "found"}, {"path": "notes/plan.md", "how": "found"}]
    assert registry.call("web_search", {"query": "flour"}, ctx=Seen()).ok  # type: ignore[arg-type]
    assert [f["url"] for f in said[-1][1]["files"]] == ["https://a.example/1", "https://b.example/"]
    assert registry.call("fs_read", {"path": "README.md"}, ctx=Seen()).ok  # type: ignore[arg-type]
    assert said[-2][1]["files"] == said[-1][1]["files"] == [{"path": "README.md", "how": "read"}]
    assert registry.call("calc", {"expression": "1+1"}, ctx=Seen()).ok  # type: ignore[arg-type]
    assert "files" not in said[-1][1] and "files" not in said[-2][1]


def test_places_are_told_once_and_not_without_end(root: Path) -> None:
    assert places(root, ["README.md", "./README.md", "a note", None, "http://", "https://x.example#a"]) == \
        [{"path": "README.md", "how": "found"}, {"url": "https://x.example/", "how": "found"}]
    assert len(places(root, [f"https://x.example/{i}" for i in range(50)])) == FOUND
    assert place(root, "README.md\n") == {"path": "README.md"} and place(root, "x" * 5000) is None


# == the project's folder =======================================================================================
def test_the_folder_shows_its_files_and_which_name_which(root: Path) -> None:
    folder = Folder(root)
    seen = folder.listing()
    paths = [f["path"] for f in seen["files"]]
    assert paths == sorted(paths) and seen["total"] == len(paths) == 10 and seen["complete"]
    assert not [p for p in paths if p.startswith((".", "node_modules"))]
    assert seen["links"] == [["README.md", "data/prices.csv"], ["README.md", "notes/plan.md"],
                             ["app/main.py", "app/store.py"], ["data/prices.csv", "notes/plan.md"],
                             ["web/a.js", "web/b.js"]]  # (a name two files have, such as config, joins nothing)
    (root / "notes" / "plan.md").write_text("Nothing to see. " * 3, encoding="utf-8")
    assert ["data/prices.csv", "notes/plan.md"] not in folder.listing()["links"]  # read anew: the file has changed
    assert [f["path"] for f in folder.listing(limit=1)["files"]] == ["notes/plan.md"]  # the one changed last


def test_a_file_is_read_as_what_it_is(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = Folder(root)
    assert folder.read("notes/../data/prices.csv") == {
        "path": "data/prices.csv", "size": 19, "modified": round((root / "data/prices.csv").stat().st_mtime, 3),
        "kind": "text", "text": "item,price\nflour,3\n", "cut": False}
    _workbook(root / "orders.xlsx")
    assert folder.read("orders.xlsx")["kind"] == "text" and "Acme Corp, Ltd" in folder.read("orders.xlsx")["text"]
    (root / "logo.png").write_bytes(png(4, 3))
    picture = folder.read("logo.png")
    assert (picture["kind"], picture["type"], picture["width"], picture["height"]) == ("picture", "image/png", 4, 3)
    assert base64.b64decode(picture["data"]) == png(4, 3) and "text" not in picture
    (root / "pack.bin").write_bytes(b"\x1f\x8b\x00\x01\x02")
    assert folder.read("pack.bin")["what"] == "a gzip archive"
    monkeypatch.setenv("SHOP_API_KEY", "sk-very-secret-value")
    (root / "log.txt").write_text("called with sk-very-secret-value", encoding="utf-8")
    assert folder.read("log.txt")["text"] == "called with [hidden]"


def test_what_the_folder_does_not_show_is_not_read(root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    outside = tmp_path_factory.mktemp("outside") / "private.txt"
    outside.write_text("private", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    folder = Folder(root)
    assert "link.txt" not in [f["path"] for f in folder.listing()["files"]]
    for path in (".env", ".git/config", "../x", str(outside), "link.txt", "notes", "", "none.md", "a\0b"):
        with pytest.raises(FileNotFoundError, match="no such file"):
            folder.read(path)


# == the graph keeps them =======================================================================================
def test_the_graph_says_what_each_step_did_with_which_file(make_engine) -> None:
    turns = [{"tool_calls": [{"name": "fs_grep", "arguments": {"pattern": "flour"}}]},
             {"tool_calls": [{"name": "fs_read", "arguments": {"path": "plan.md"}},
                             {"name": "http_get", "arguments": {"url": "https://127.0.0.1:1/prices"}}]},
             {"tool_calls": [{"name": "fs_write", "arguments": {"path": "out/list.md", "content": "flour\n"}}]}, "Done."]
    e, _ = make_engine({"loop": turns, "verify": PASS}, {"learn": {"explore": False}, "permissions": {"mode": "auto"}})
    (e.workspace.project_root / "plan.md").write_text("Buy flour", encoding="utf-8")
    events = e.events.of_tree(e.run("Make a list", mode="loop").run_id)
    graph = OpGraph()
    patches = graph.take_all(events)
    assert [*fold(patches)["file"].values()] == graph.scene()["files"]
    files = {f["id"]: f for f in graph.scene()["files"]}
    assert [*files] == ["plan.md", "https://127.0.0.1:1/prices", "out/list.md"]
    plan, page, made = files.values()
    assert plan["kind"] == "file" and plan["found"] == plan["read"] == 1 and graph.nodes[plan["by"]]["does"] == "fs_read"
    assert page["kind"] == "page" and page["missed"] == 1 and "read" not in page  # it was not read: nobody answered
    assert (made["wrote"], made["change"], made["added"]) == (1, "added", 1)
    now = [(p["file"]["id"], p["file"]["now"]) for p in patches if "now" in p.get("file", {})]
    assert ("plan.md", "read") in now and ("plan.md", None) in now  # while it is read, then not any more
    assert not [f for f in files.values() if f.get("now")]


def test_what_a_command_changed_is_known_at_the_end(make_engine) -> None:
    code = {"tool_calls": [{"name": "python", "arguments": {"code": "open('made.txt', 'w').write('x')"}}]}
    e, _ = make_engine({"loop": [code, "Done."], "verify": PASS}, {"permissions": {"mode": "auto"}})
    graph = OpGraph()
    graph.take_all(e.events.of_tree(e.run("Make it", mode="loop").run_id))
    assert [(f["id"], f["wrote"], f["change"]) for f in graph.files.values()] == [("made.txt", 1, "added")]


def test_a_search_of_the_memory_says_which_documents_it_read(make_engine) -> None:
    e, _ = make_engine({"rag.plan": {"queries": []}, "rag.judge": {"sufficient": True, "relevant": [1]},
                        "rag.answer": "In Porto [1]."})
    (e.workspace.project_root / "beta.md").write_text("Beta Ltd is in Porto.", encoding="utf-8")
    e.ingest(e.workspace.project_root / "beta.md")
    graph = OpGraph()
    graph.take_all(e.events.of_tree(e.ask("Where is Beta Ltd?")["run_id"]))
    assert [(f["id"], f["found"], f["read"]) for f in graph.files.values()] == [("beta.md", 1, 1)]


# == the routes =================================================================================================
def test_the_owner_sees_the_folder_over_the_api_and_nobody_else_does(engine) -> None:
    root = engine.workspace.project_root
    (root / "a.md").write_text("see b.md", encoding="utf-8")
    (root / "b.md").write_text("# B", encoding="utf-8")
    api = Api(engine, token=TOKEN)
    status, body = ask(api, "GET", "/v1/files", **KEY)
    assert status == 200 and [f["path"] for f in body["files"]] == ["a.md", "b.md"] and body["links"] == [["a.md", "b.md"]]
    assert ask(api, "GET", "/v1/files/content?path=b.md", **KEY)[1]["text"] == "# B"
    assert ask(api, "GET", "/v1/files")[0] == ask(api, "GET", "/v1/files/content?path=b.md")[0] == 401
    assert ask(api, "GET", "/v1/files/content", **KEY)[0] == 400
    for path in ("../../etc/passwd", ".neuronium/config.json", "none.md"):
        assert ask(api, "GET", f"/v1/files/content?path={path}", **KEY)[0] == 404
    assert api.rights["GET", "/v1/files$"] == api.rights["GET", "/v1/files/content$"] == "workspace"  # not an employee's
