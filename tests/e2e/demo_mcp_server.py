"""A minimal MCP server on stdio (newline-delimited JSON-RPC) with one read-only tool: a company registry.

The end-to-end tests configure it under ``mcp_servers`` so the engine starts it as a real subprocess, lists
its tools and calls one from a planned graph — the same path as any third-party MCP server.
"""
from __future__ import annotations

import json
import sys

REGISTRY = {"acme corp": "Acme Corp: registered 1999, founder Jane Roe, registry id 12345."}

TOOLS = [{"name": "registry_lookup", "description": "Look a company up in the public company registry",
          "annotations": {"readOnlyHint": True},
          "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}]


def reply(rid: object, result: object = None, error: object = None) -> None:
    msg = {"jsonrpc": "2.0", "id": rid}
    msg.update({"error": error} if error is not None else {"result": result})
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if rid is None:
            continue  # notifications
        if method == "initialize":
            reply(rid, {"protocolVersion": params.get("protocolVersion") or "2025-06-18",
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "demo-registry", "version": "1.0"}})
        elif method == "tools/list":
            reply(rid, {"tools": TOOLS})
        elif method == "tools/call":
            name = str((params.get("arguments") or {}).get("name") or "")
            found = REGISTRY.get(name.lower())
            reply(rid, {"content": [{"type": "text", "text": found or f"{name}: not in the registry"}],
                        "isError": found is None})
        elif method == "ping":
            reply(rid, {})
        else:
            reply(rid, error={"code": -32601, "message": f"method not found: {method}"})


if __name__ == "__main__":
    main()
