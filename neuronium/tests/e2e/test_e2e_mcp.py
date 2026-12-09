"""End-to-end journey through the MCP server: ``neuronium mcp serve`` over stdio, as Claude Code, Cursor or any
MCP client starts it — newline-delimited JSON-RPC, the model behind it a real socket."""
from __future__ import annotations

import re

from conftest import McpSession, make_project, model_env

DOC = "Acme Corp was founded by Jane Roe in 1999. Acme Corp makes industrial robots."


def test_an_mcp_client_uses_neuronium_as_a_tool(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake), {"learn": {"explore": False}})
    mcp = McpSession(cli)
    try:
        init = mcp.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "e2e", "version": "1"}})["result"]
        assert init["serverInfo"]["name"] == "neuronium" and init["protocolVersion"] == "2025-06-18"
        mcp.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools = {t["name"]: t for t in mcp.request("tools/list")["result"]["tools"]}
        assert set(tools) == {"neuronium_run", "neuronium_ask", "neuronium_remember", "neuronium_ingest_text",
                              "neuronium_feedback", "neuronium_skills", "neuronium_think"}
        assert tools["neuronium_ask"]["annotations"]["readOnlyHint"] is True

        assert mcp.call("neuronium_ingest_text", text=DOC, source="notes")[0].startswith("ingested: 1 chunk(s)")
        answer, error = mcp.call("neuronium_ask", question="Who founded Acme Corp?")
        assert not error and "Jane Roe" in answer and "Sources:" in answer

        text, error = mcp.call("neuronium_run", task="Summarize the meeting notes about Acme")
        assert not error and "[run_id run_" in text and "verified score 0.90" in text
        rid = re.search(r"\[run_id (run_\w+)", text).group(1)  # type: ignore[union-attr]
        rated, _ = mcp.call("neuronium_feedback", run_id=rid, rating="+")
        assert f"feedback stored on {rid}" in rated
        assert mcp.call("neuronium_skills")[0].startswith("summarize-meeting-notes v1 (")
        again, _ = mcp.call("neuronium_run", task="Summarize the meeting notes about Beta")
        assert "skill summarize-meeting-notes" in again  # the learned skill, reused through the client

        assert mcp.call("neuronium_think", problem="What is 17*23?", strategy="got")[0].strip() == "391"
        missing, error = mcp.call("neuronium_run", task="")
        assert error and "'task' is required" in missing  # a tool error the client's model can read
        assert mcp.request("nope/nope")["error"]["code"] == -32601
    finally:
        code = mcp.close()
    assert code == 0  # stdin closed: the server exits cleanly
