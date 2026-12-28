"""A run to look at as a graph of operations (NG-1403): the page and what is put into it, the routes it reads, the same
graph in lines of text, and ``neuronium watch``."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from neuronium import opgraph
from neuronium.cli import main
from neuronium.cli_watch import _open, _ours, _screen, language
from neuronium.learn.ways import VERDICTS
from neuronium.opgraph import STAGES, OpGraph, Reader
from neuronium.serve.http import Api, build_server, operations
from neuronium.web import outline, page, recording, words

from scripts import LIST_SCRIPT, NO_EXPLORE  # noqa: E402

TOKEN = "test-token-123"
KEY = {"Authorization": f"Bearer {TOKEN}"}


def ask(api: Api, method: str, path: str, body: Any = None, **headers: str) -> tuple[int, Any]:
    resp = api.dispatch(method, path, json.dumps(body).encode() if body is not None else b"", headers)
    return resp.status, resp.body


def patches_of(frames: Any) -> list[dict[str, Any]]:
    """What a stream of a run's graph told, whole."""
    text = b"".join(frames).decode()
    return [p for block in text.split("\n\n") if "event: patches" in block
            for p in json.loads(block.split("data: ", 1)[1])]


# == the page ===================================================================================================
def test_the_page_is_one_file_that_asks_nothing_of_another_host() -> None:
    text = page()
    assert "/*style*/" not in text and "/*script*/" not in text and "/*words*/" not in text
    assert set(re.findall(r"https?://[^\s'\"`)<]+", text)) == {"http://www.w3.org/2000/svg"}  # the name of SVG
    assert not re.findall(r"<(?:link|img|iframe)\b|\bsrc=|@import|url\((?!#)", text)
    assert "default-src 'none'" in text and "connect-src 'self'" in text
    assert "innerHTML" not in text and "insertAdjacentHTML" not in text  # what a run says is never read as a page


@pytest.mark.skipif(not shutil.which("node"), reason="no node here to read the script with")
def test_the_script_of_the_page_can_be_read(tmp_path: Path) -> None:
    script = page().rsplit("<script>", 1)[1].split("</script>")[0]
    (tmp_path / "graph.js").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(tmp_path / "graph.js")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_every_code_of_the_graph_is_said_in_both_languages() -> None:
    """The reducer says stages, changes and lines by code; the page, the terminal and Telegram say them in words."""
    known, source = words()["words"], Path(opgraph.__file__).read_text(encoding="utf-8")
    codes = {"c_" + code for _, code in STAGES.values()} | {"x_" + c for c in ("method", "retry", "replace", "replan")}
    codes |= {"x_" + c for c in re.findall(r'self\._change\(\s*flow, "(\w+)"', source)}
    codes |= set(re.findall(r'self\._line\([^"\n]*"(\w+)"', source)) - {"skill"}
    codes |= {"waiting", "running", "asking", "done", "failed", "skipped", "ok", "cancelled", "interrupted"}
    codes |= {f"v_{v}" for v in (*VERDICTS, "merged")} | {f"d_{d}" for d in ("adopt", "merge", "keep", "open")}
    codes |= {"task", "answer", "llm", "think", "tool", "code", "agent", "skill", "human", "plan", "check", "recall",
              "learn", "way", "step", "unsaid", "unmarked"}
    assert not codes - set(known)
    assert all(len(pair) == 2 and all(pair) for pair in known.values())
    for en, ru in words()["counts"].values():
        assert len(en) == 2 and len(ru) == 3


def test_nothing_a_run_says_gets_out_of_a_recording() -> None:
    """What a page of the web said to a run stays text: in the data, in the title and in the plain lines."""
    bad = "</script><script>alert(1)</script><!-- <img src=x onerror=alert(2)>"
    text = recording([{"t": 0, "e": 1, "node": {"id": "r1.task", "name": bad}}], title=bad, plain=bad)
    assert "<script>alert" not in text and "<img" not in text and text.count("</script>") == page().count("</script>")
    inside = re.search(r'<script type="application/json" id="record">(.*?)</script>', text, re.S)
    assert json.loads(inside.group(1))["patches"][0]["node"]["name"] == bad


# == the graph in lines of text =================================================================================
def test_the_outline_tells_the_run_in_order_with_each_rebuild_in_its_place(make_engine) -> None:
    e, _ = make_engine({"plan": {"steps": [
        {"id": "a", "kind": "tool", "tool": "fs_read", "args": {"path": "none.txt"}, "name": "Read the notes"},
        {"id": "b", "kind": "llm", "prompt": "Sum up {{a}}", "name": "Sum up"}], "output": "b"},
                        "repair": {"action": "replace", "why": "there is no such file", "step": {
                            "id": "a", "kind": "llm", "prompt": "Recall the notes", "name": "Recall the notes"}},
                        "thought": "ANSWER: a sum", "verify": {"pass": True, "score": 0.9, "issues": []}}, NO_EXPLORE)
    reader = Reader(e, e.run("Sum up the notes", mode="plan").run_id)
    reader.news()
    lines = [line.strip() for line in outline(reader.graph)]
    where = {what: next(i for i, line in enumerate(lines) if what in line) for what in (
        "Task: Sum up the notes", "Plan: 2 steps", "✗ Read the notes (Read a file)", "Step repair", "⟳ The step is replaced",
        "✓ Recall the notes", "✓ Sum up", "✓ Check of the answer", "✓ Answer: a sum")}
    assert list(where.values()) == sorted(where.values())
    assert "+1 −1" in lines[where["⟳ The step is replaced"]]
    assert "dropped from the plan" in lines[where["✗ Read the notes (Read a file)"]]
    assert any(line.startswith("✓ Задача") for line in outline(reader.graph, "ru"))
    short = outline(reader.graph, limit=5)
    assert len(short) == 5 and short[0].startswith("✓ Task") and "…" in short[2] and "Answer" in short[-1]


def test_what_a_sub_agent_did_is_told_inside_its_step(make_engine) -> None:
    e, _ = make_engine({"plan": {"steps": [{"id": "s1", "kind": "code", "name": "split", "code": "text.split",
                                            "args": {"text": "{{task}}", "sep": ","}},
                                           {"id": "s2", "kind": "agent", "name": "Find each", "task": "Find {{item}}",
                                            "foreach": "{{s1}}"}], "output": "s2"},
                        "loop": "Found it.", "verify": {"pass": True, "score": 0.9, "issues": []}}, NO_EXPLORE)
    reader = Reader(e, e.run("apples, pears", mode="plan").run_id)
    reader.news()
    lines = outline(reader.graph)
    step = next(i for i, line in enumerate(lines) if "Find each" in line)
    below = [line for line in lines[step + 1:] if line.startswith(" ")]
    assert not lines[step].startswith(" ") and {b.strip() for b in below if "┄" in b} == {"┄ Find apples", "┄ Find pears"}
    assert sum(1 for line in below if line.startswith("    ✓ What to do next: Found it.")) == 2


# == the routes =================================================================================================
def test_the_page_is_open_and_the_runs_are_not(engine) -> None:
    api = Api(engine, token=TOKEN)
    resp = api.dispatch("GET", "/watch", b"", {})
    assert resp.status == 200 and resp.body == page().encode() and resp.headers["Content-Type"].startswith("text/html")
    assert "frame-ancestors 'none'" in resp.headers["Content-Security-Policy"]
    assert api.dispatch("GET", "/", b"", {}).headers["Location"] == "/watch"
    assert ask(api, "GET", "/v1/runs/last/operations")[0] == ask(api, "GET", "/v1/runs/last/operations/stream")[0] == 401
    assert ask(api, "GET", "/v1/runs/none/operations", **KEY)[0] == 404


def test_the_page_of_this_server_may_give_a_task_without_a_token_and_no_other_page_may(engine) -> None:
    """Regression: the server's own page could read runs but not give a task, answer a question or stop a run: a
    browser names the page's origin with every POST, and no origin was let in without ``--cors``."""
    api = Api(engine)
    own = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
    assert ask(api, "POST", "/v1/runs", {"task": "Name two primes"}, **own)[0] == 200
    assert ask(api, "POST", "/v1/runs", {"task": "x"}, Host="localhost:8765", Origin="http://localhost:8765")[0] == 200
    for host, origin in (("127.0.0.1:8765", "http://127.0.0.1:3000"), ("127.0.0.1:8765", "http://evil.example"),
                         ("evil.example:8765", "http://evil.example:8765"), ("127.0.0.1:8765", "null")):
        assert ask(api, "POST", "/v1/runs", {"task": "x"}, Host=host, Origin=origin)[0] == 403, (host, origin)


def test_the_operations_of_a_run_add_up_to_its_graph_with_the_whole_answer(make_engine) -> None:
    long = "word " * 400
    e, _ = make_engine({**LIST_SCRIPT, "thought.cot": "ANSWER: " + long}, NO_EXPLORE)
    run = e.run("apples, pears, plums", mode="plan")
    status, body = ask(Api(e, token=TOKEN), "GET", f"/v1/runs/{run.run_id}/operations", **KEY)
    nodes: dict[str, dict[str, Any]] = {}
    for p in body["patches"]:
        if "node" in p:
            nodes.setdefault(p["node"]["id"], {}).update(p["node"])
    graph = OpGraph()
    graph.take_all(e.events.of_tree(run.run_id))
    assert status == 200 and body["ended"] and body["last"] == e.events.of_tree(run.run_id)[-1]["id"]
    assert set(nodes) == set(graph.nodes) and nodes["r1.answer"]["out"] == run.text()
    assert len(graph.nodes["r1.answer"]["out"]) < 700 < len(nodes["r1.answer"]["out"])  # an event keeps its beginning


def test_a_run_of_another_process_is_seen_as_it_works(make_engine, tmp_path: Path) -> None:
    """The bot or a terminal works; the page's server only reads the store: here a second engine on the same one."""
    gate = threading.Event()
    e, _ = make_engine({"loop": lambda r: gate.wait(20) and "Done."}, NO_EXPLORE)
    from neuronium import Engine, ScriptedModel

    other = Engine(workspace=e.workspace, model=ScriptedModel({"*": "ok"}), env={})
    try:
        worker = threading.Thread(target=lambda: e.run("Wait for it", mode="loop", harness={"verify": False}))
        worker.start()
        until = time.monotonic() + 20
        while other.runs.resolve("last") is None and time.monotonic() < until:
            time.sleep(0.01)
        rid = other.runs.resolve("last")["id"]
        frames = operations(other, rid, every=0.01)
        seen = b""
        while b'"status": "running"' not in seen or b"r1.turn" not in seen:
            seen += next(frames)
        assert b"event: end" not in seen and b"Done." not in seen
        gate.set()
        rest = b"".join(frames)
        worker.join(20)
        assert b"Done." in rest and rest.endswith(b"event: end\ndata: {}\n\n")
        whole = patches_of([seen, rest])
        middle = whole[len(whole) // 2]["e"]
        assert patches_of(operations(other, rid, after=middle)) == [p for p in whole if p["e"] > middle]
    finally:
        gate.set()
        other.close()


def test_the_stream_of_a_run_whose_process_died_ends(make_engine) -> None:
    e, _ = make_engine()
    ctx = e.open_run("Left in the middle")
    e.live.pop(ctx.run_id, None)
    e.runs.set(ctx.run_id, status="interrupted")
    assert b"".join(operations(e, ctx.run_id, every=0.01)).endswith(b"event: end\ndata: {}\n\n")


# == neuronium watch ============================================================================================
@pytest.fixture
def ws(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.delenv("NEURONIUM_API_TOKEN", raising=False)
    assert main(["init", str(tmp_path)]) == 0
    assert main(["-w", str(tmp_path), "-q", "run", "Name two primes"]) == 0
    return tmp_path


def test_watch_tells_the_last_run_in_text_and_in_a_file(ws, capsys) -> None:
    capsys.readouterr()
    assert main(["-w", str(ws), "watch", "--text", "--lang", "ru"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "✓ Задача: Name two primes" and lines[1] == "✓ План: 1 шаг" and lines[-1].startswith("✓ Ответ")
    assert main(["-w", str(ws), "watch", "last", "--html", str(ws / "run.html"), "--lang", "en"]) == 0
    assert capsys.readouterr().out.strip() == str(ws / "run.html")
    text = (ws / "run.html").read_text(encoding="utf-8")
    assert "<title>Name two primes</title>" in text and "✓ Task: Name two primes" in text and '"patches":[{' in text
    assert main(["-w", str(ws), "watch", "nothing", "--text"]) == 1


def test_watch_shows_a_workspace_that_is_served_already_on_its_page(ws, capsys, monkeypatch) -> None:
    from neuronium import Engine

    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 5 10.0.0.1 22")  # no browser is opened by a test
    e = Engine(ws)
    server, _ = build_server(e, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert _ours(port, "", str(e.workspace.home)) and not _ours(port, "", "/another/.neuronium")
        capsys.readouterr()
        assert main(["-w", str(ws), "watch", "last", "--port", str(port)]) == 0  # it ends: that server goes on
        said = capsys.readouterr().err
        assert f"http://127.0.0.1:{port}/watch#run_" in said and f"ssh -L {port}:127.0.0.1:{port} " in said
    finally:
        server.shutdown()
        server.server_close()
        e.close()


def test_a_browser_is_opened_only_where_it_is_seen_and_a_token_never_shows(tmp_path: Path, monkeypatch) -> None:
    for name in ("SSH_CONNECTION", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.platform", "linux")
    assert not _screen()
    monkeypatch.setenv("DISPLAY", ":0")
    assert _screen()
    monkeypatch.setenv("SSH_TTY", "/dev/pts/0")
    assert not _screen()
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    _open(tmp_path, "http://127.0.0.1:8765/watch#run_1", "")
    _open(tmp_path, "http://127.0.0.1:8765/watch#run_1", "se&cret")
    assert opened[0] == "http://127.0.0.1:8765/watch#run_1" and opened[1] == (tmp_path / "watch.html").resolve().as_uri()
    door = tmp_path / "watch.html"
    assert "#token=se&amp;cret" in door.read_text() and (door.stat().st_mode & 0o777) == 0o600


def test_the_language_is_the_systems_unless_one_is_asked_for(monkeypatch) -> None:
    for name in ("LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANG", "ru_RU.UTF-8")
    assert language() == "ru" and language("en") == "en"
    monkeypatch.setenv("LANG", "C.UTF-8")
    assert language() == "en"


def test_the_page_has_a_word_for_all_it_says_and_a_place_for_all_it_shows():
    """A word that is missing would be shown as its code, an element that is missing would stop the page."""
    from neuronium.web import HERE, words
    script = "".join((HERE / f).read_text(encoding="utf-8") for f in ("graph.js", "files.js"))
    html, known = (HERE / "graph.html").read_text(encoding="utf-8"), words()
    asked = set(re.findall(r"\bt\('([a-z_0-9]+)'\)", script)) | set(re.findall(r"\b(?:fact|parts\.add)\('([a-z]+)'", script))
    assert len(asked) > 40 and not sorted(asked - known["words"].keys())
    assert not sorted(set(re.findall(r"\bmany\([^,()]+, '([a-z]+)'\)", script)) - known["counts"].keys())
    assert not sorted(set(re.findall(r"\$\('([a-z-]+)'\)", script)) - set(re.findall(r'id="([a-z-]+)"', html)))


def test_every_kind_of_work_a_person_gives_is_in_the_list_of_the_page():
    """Regression: the runs of a process were left out of the page's list, so one could be opened by its id only."""
    from neuronium.web import HERE
    kinds = re.search(r"\.filter\(r => \[([^\]]+)\]\.includes\(r\.kind\)\)", (HERE / "graph.js").read_text(encoding="utf-8"))
    assert kinds and {"agent", "run", "skill", "process", "think", "ask", "records"} == set(re.findall(r"'([a-z]+)'", kinds[1]))


def test_the_page_draws_files_and_never_loads_one():
    """What a file says is set as text, and a picture is drawn from its bytes: nothing a run read can call out."""
    text = page()
    assert "/*files*/" not in text and "createImageBitmap" in text and "'/files/content?path='" in text
    assert not re.search(r"new Image\b|innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function", text)
    assert text.count("noopener noreferrer") >= 2  # a link to a page of the web opens beside the page and knows nothing of it
