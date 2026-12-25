"""Integrations: neuronium as an MCP server, neuronium's MCP client (against that server), declarative HTTP
API tools against a local server, and the built-in tools."""
from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from neuronium import Engine
from neuronium.serve.mcp_server import McpServer
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import ToolCtx, ToolError
from neuronium.tools.builtin import builtin_tools
from neuronium.tools.http_api import api_tools
from neuronium.tools.mcp import McpClient, McpError, risk_of, tool_name

REPO = str(Path(__file__).resolve().parents[1] / "src")


def rpc(engine, *messages: dict) -> dict:
    out = io.StringIO()
    McpServer(engine, out).serve(io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n"))
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    return {r.get("id"): r for r in replies}


def test_mcp_server_protocol(engine) -> None:
    replies = rpc(engine,
                  {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                  {"jsonrpc": "2.0", "method": "notifications/initialized"},
                  {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                  {"jsonrpc": "2.0", "id": 3, "method": "ping"},
                  {"jsonrpc": "2.0", "id": 4, "method": "nope"},
                  {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "neuronium_run",
                                                                                 "arguments": {"task": "Say hi"}}},
                  {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "neuronium_run",
                                                                                 "arguments": {}}},
                  {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "missing"}})
    assert replies[1]["result"]["protocolVersion"] == "2025-03-26"
    assert {t["name"] for t in replies[2]["result"]["tools"]} >= {"neuronium_run", "neuronium_ask", "neuronium_feedback"}
    assert replies[3]["result"] == {} and replies[4]["error"]["code"] == -32601
    text = replies[5]["result"]["content"][0]["text"]
    assert "[offline model] Say hi" in text and "run_id run_" in text and replies[5]["result"]["isError"] is False
    assert replies[6]["result"]["isError"] is True and "required" in replies[6]["result"]["content"][0]["text"]
    assert replies[7]["error"]["code"] == -32602


def test_mcp_feedback_teaches_the_engine(engine) -> None:
    r = engine.run("Draft a status update")
    replies = rpc(engine, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "neuronium_feedback", "arguments": {"run_id": r.run_id, "rating": "-", "comment": "mention blockers"}}})
    assert "playbook_add pitfall: applied" in replies[1]["result"]["content"][0]["text"]
    assert engine.playbook.list()[0]["text"] == "mention blockers"


def test_mcp_names_and_risk() -> None:
    assert tool_name("git hub", "create/issue") == "mcp__git_hub__create_issue"
    assert risk_of({"annotations": {"readOnlyHint": True}}) == "read"
    assert risk_of({"annotations": {"readOnlyHint": True, "openWorldHint": True}}) == "network"
    assert risk_of({}) == "write"


@pytest.fixture
def mcp_env(tmp_path):
    return {"PYTHONPATH": REPO, "NEURONIUM_HOME": str(tmp_path / "server-home")}


def test_mcp_client_against_the_neuronium_server(tmp_path, mcp_env) -> None:
    client = McpClient("ng", sys.executable, ["-m", "neuronium", "mcp", "serve"], mcp_env, str(tmp_path), 60).start()
    try:
        tools = {t["name"]: t for t in client.list_tools()}
        assert "neuronium_remember" in tools and tools["neuronium_ask"]["annotations"]["readOnlyHint"] is True
        text, err = client.call_tool("neuronium_remember", {"text": "The deploy window is Tuesday 14:00 UTC."})
        assert not err and text.startswith("remembered as")
        text, err = client.call_tool("neuronium_ask", {"question": "When is the deploy window?"})
        assert not err and "Tuesday" in text
    finally:
        client.close()


def test_an_engine_uses_mcp_tools_from_its_config(tmp_path, mcp_env) -> None:
    config = {"mcp_servers": {"ng": {"command": sys.executable, "args": ["-m", "neuronium", "mcp", "serve"],
                                     "env": mcp_env, "timeout": 60}}}
    e = Engine(tmp_path / "client", config=config, env={})
    try:
        assert "mcp__ng__neuronium_skills" in e.tools.names()
        assert e.tools.get("mcp__ng__neuronium_skills").risk == "read"
        g = SkillGraph.from_plan({"steps": [{"id": "s", "kind": "tool", "tool": "mcp__ng__neuronium_skills",
                                             "args": {}}], "output": "s"})
        r = e.run("list remote skills", graph=g)
        assert r.ok and r.output == "no skills yet"
        assert ("mcp:ng", True, "7 tools") in e.doctor(check_mcp=True)
    finally:
        e.close()


def test_a_broken_mcp_server_is_reported_not_fatal(tmp_path) -> None:
    e = Engine(tmp_path, config={"mcp_servers": {"bad": {"command": "/no/such/binary"}}}, env={})
    try:
        assert not any(n.startswith("mcp__bad") for n in e.tools.names())
        assert "bad" in e.mcp_errors
    finally:
        e.close()


def test_a_server_that_ends_is_not_waited_for(tmp_path) -> None:
    """Regression: whoever asked a server that had ended, as it started or in the middle of a call, waited the whole
    timeout, 30 seconds for each server; a line it prints beside the protocol ended the reading."""
    started = time.monotonic()
    e = Engine(tmp_path, config={"mcp_servers": {"bad": {"command": sys.executable, "args": ["-c", "raise SystemExit(3)"]}}},
               env={})
    try:
        assert not any(n.startswith("mcp__bad") for n in e.tools.names())
        assert re.search(r"ended \(exit code 3\)|closed its input", e.mcp_errors["bad"])
    finally:
        e.close()
    dies = ("import json, sys\nprint('[1]', flush=True)\n"
            "for line in sys.stdin:\n    m = json.loads(line)\n"
            "    if m['method'] == 'initialize': print(json.dumps({'id': m['id'], 'result': {}}), flush=True)\n"
            "    if m['method'] == 'tools/call': sys.exit(4)\n")
    client = McpClient("dies", sys.executable, ["-c", dies]).start()
    try:
        with pytest.raises(McpError, match=r"ended \(exit code 4\)"):
            client.call_tool("any", {})
        with pytest.raises(McpError, match="ended"):  # and so does every later call
            client.list_tools()
    finally:
        client.close()
    assert time.monotonic() - started < 15


class _Api(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = json.dumps({"path": self.path, "auth": self.headers.get("Authorization")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def test_declarative_api_tool(monkeypatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), _Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        spec = {"crm_find": {"description": "find a client", "url": f"http://127.0.0.1:{server.server_address[1]}"
                                                                    "/clients?q={query}",
                             "headers": {"Authorization": "Bearer ${CRM_TOKEN}"}}}
        tool = api_tools(spec, lambda s: s.replace("${CRM_TOKEN}", "tok"))[0]
        assert tool.name == "api__crm_find" and tool.risk == "network"
        out = json.loads(tool.fn({"query": "Acme & Co", "limit": 5}, ToolCtx(Path("."), None)))
        assert out["path"] == "/clients?q=Acme%20%26%20Co&limit=5" and out["auth"] == "Bearer tok"
    finally:
        server.shutdown()


def test_builtin_file_tools_are_confined(tmp_path) -> None:
    tools = {t.name: t for t in builtin_tools()}
    ctx = ToolCtx(tmp_path, None)
    tools["fs_write"].fn({"path": "notes/a.txt", "content": "alpha\nbeta"}, ctx)
    assert tools["fs_read"].fn({"path": "notes/a.txt"}, ctx).endswith("beta")
    assert "notes/a.txt" in tools["fs_list"].fn({"path": ".", "pattern": "**/*.txt"}, ctx)
    assert "notes/a.txt:2" in tools["fs_grep"].fn({"pattern": "bet+a"}, ctx)
    with pytest.raises(ToolError):
        tools["fs_read"].fn({"path": "../../etc/passwd"}, ctx)
    assert tools["calc"].fn({"expression": "(2+3)*4"}, ctx) == "20"
    assert tools["python"].risk == "exec" and tools["shell"].risk == "exec"
    assert "42" in tools["python"].fn({"code": "print(6*7)"}, ctx)


def test_python_runs_code_that_came_in_a_markdown_fence(tmp_path) -> None:
    """A plan passes a step's reply on as code ({"code": "{{s3}}"}), and models wrap code in fences: the fence made
    the step a syntax error (found in the Business Bench pilot). The code inside one fence runs, and says so; code
    that is Python as given runs as given, even with a fence inside a string."""
    from neuronium.tools.base import ToolCtx
    from neuronium.tools.builtin import builtin_tools, unfence

    run = {t.name: t for t in builtin_tools()}["python"].fn
    fenced = "Here is the script:\n```python\ntotal = 6 * 7\nprint(total)\n```\n"
    out = run({"code": fenced}, ToolCtx(tmp_path))
    assert out.startswith("exit 0\n42") and out.endswith("the code inside it was run")
    assert unfence('print("```python\\nx\\n```")') is None  # Python as given: untouched
    assert unfence("```\nprint(1)\n```\n```\nprint(2)\n```") is None  # two blocks: which to run is a guess
    assert "SyntaxError" in run({"code": "print(1"}, ToolCtx(tmp_path))  # not code, and no fence to explain it
    assert "20,000 characters" in {t.name: t for t in builtin_tools()}["python"].description
    from neuronium import prompts

    system, _ = prompts.plan("t", context="", tools="", code_ops="", depth=0, max_depth=1, max_ops=12)
    assert 'code an llm step wrote runs as python\'s {"code": "{{sN}}"} (tell that step to reply with the code' in system


def test_doctor_calls_the_model_instead_of_trusting_the_config(make_engine) -> None:
    """Regression: doctor said "ok" for a model it never contacted, so a wrong address, key or model name
    surfaced only in the middle of the first task."""
    e, model = make_engine({"doctor": "ok"})
    rows = {label: (ok, detail) for label, ok, detail in e.doctor()}
    assert rows["call"][0] and rows["call"][1].startswith("scripted answered in ") and rows["call"][1].endswith("'ok'")
    assert model.purposes() == ["doctor"]
    assert "call" not in {label for label, _, _ in e.doctor(call=False)}  # --no-call: the configuration only

    def refused(request):
        raise ConnectionError("connection refused")

    e, _ = make_engine({"doctor": refused})
    assert ("call", False, "ConnectionError: connection refused") in e.doctor()
