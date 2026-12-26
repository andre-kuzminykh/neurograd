"""A Model Context Protocol client over stdio: any MCP server becomes a set of tools.

Configure servers in ``config.json``::

    "mcp_servers": {"github": {"command": "github-mcp-server", "args": ["stdio"],
                               "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}}}

Messages are newline-delimited JSON-RPC 2.0. Servers start on first use; one that fails to start is
reported and skipped, never fatal. A tool's risk comes from its annotations (``readOnlyHint``), else it is
treated as a write so the default policy asks before it runs.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
from typing import Any, Callable

from .._version import __version__
from .base import Tool, ToolCtx, ToolError, ToolRegistry

PROTOCOL_VERSION = "2025-06-18"


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict[str, str] | None = None,
                 cwd: str | None = None, timeout: float = 30.0) -> None:
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._next = 0
        self._pending: dict[int, queue.Queue] = {}
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._ended = ""  # why no answer can come any more
        self.server_info: dict[str, Any] = {}

    # -- lifecycle --------------------------------------------------------------------------------
    def start(self) -> "McpClient":
        try:
            self.proc = subprocess.Popen([self.command, *self.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, cwd=self.cwd, env={**os.environ, **self.env})
        except OSError as exc:
            raise McpError(f"cannot start MCP server {self.name!r}: {exc}") from exc
        threading.Thread(target=self._reader, name=f"mcp-{self.name}", daemon=True).start()
        result = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                             "clientInfo": {"name": "neuronium", "version": __version__}})
        self.server_info = result or {}
        self.notify("notifications/initialized")
        return self

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # -- JSON-RPC -------------------------------------------------------------------------------------
    def _send(self, message: dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            raise McpError(f"MCP server {self.name!r} is not running")
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise McpError(f"MCP server {self.name!r} closed its input") from exc

    def request(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        with self._lock:
            if self._ended:
                raise McpError(self._ended)
            self._next += 1
            rid = self._next
            box: queue.Queue = queue.Queue(maxsize=1)
            self._pending[rid] = box
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            msg = box.get(timeout=timeout or self.timeout)
        except queue.Empty as exc:
            raise McpError(f"MCP server {self.name!r} did not answer {method} in time") from exc
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        if msg is None:
            raise McpError(self._ended)
        if "error" in msg:
            err = msg["error"] or {}
            raise McpError(f"{self.name}: {method} failed: {err.get('message', err)}")
        return msg.get("result")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def _reader(self) -> None:
        proc = self.proc
        if not proc or not proc.stdout:
            return
        try:
            self._read(proc)
        finally:  # Regression: a server that ended as it started was waited for, the whole timeout long
            try:
                code: int | None = proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = None
            with self._lock:
                self._ended = f"MCP server {self.name!r} " + (
                    "closed its output" if code is None else f"ended (exit code {code})")
                for box in self._pending.values():
                    if box.empty():
                        box.put(None)

    def _read(self, proc: subprocess.Popen) -> None:
        for raw in proc.stdout or ():
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):  # a line some server prints beside the protocol
                continue
            if "id" in msg and ("result" in msg or "error" in msg):
                with self._lock:
                    box = self._pending.get(msg["id"])
                if box is not None:
                    box.put(msg)
            elif "id" in msg and "method" in msg:  # a request from the server
                reply: dict[str, Any] = {"jsonrpc": "2.0", "id": msg["id"]}
                if msg["method"] == "ping":
                    reply["result"] = {}
                else:
                    reply["error"] = {"code": -32601, "message": "not supported by neuronium"}
                try:
                    self._send(reply)
                except McpError:
                    return

    # -- MCP methods --------------------------------------------------------------------------------------
    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(50):
            result = self.request("tools/list", {"cursor": cursor} if cursor else {}) or {}
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        result = self.request("tools/call", {"name": name, "arguments": arguments}) or {}
        return content_text(result), bool(result.get("isError"))


def content_text(result: dict[str, Any]) -> str:
    parts = []
    for block in result.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind == "resource":
            res = block.get("resource") or {}
            parts.append(res.get("text") or f"[resource {res.get('uri', '')}]")
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} {block.get('mimeType', '')}]")
        elif kind == "resource_link":
            parts.append(f"[link {block.get('uri', '')}]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def tool_name(server: str, tool: str) -> str:
    name = f"mcp__{server}__{tool}"
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return name[:64]


def risk_of(tool: dict[str, Any]) -> str:
    ann = tool.get("annotations") or {}
    if ann.get("readOnlyHint") is True:
        return "network" if ann.get("openWorldHint") else "read"
    return "write"


def mcp_loader(servers: dict[str, dict[str, Any]], expand: Callable[[str], str], cwd: str,
               on_error: Callable[[str, str], None] | None = None,
               clients: dict[str, McpClient] | None = None) -> Callable[[ToolRegistry], None]:
    """A registry loader that starts each configured server and registers its tools."""
    started = clients if clients is not None else {}

    def load(registry: ToolRegistry) -> None:
        for name, cfg in (servers or {}).items():
            if not cfg or cfg.get("disabled"):
                continue
            env = {k: expand(str(v)) for k, v in (cfg.get("env") or {}).items()}
            client = McpClient(name, expand(str(cfg.get("command", ""))), [expand(str(a)) for a in cfg.get("args") or []],
                               env, cfg.get("cwd") or cwd, float(cfg.get("timeout") or 30))
            try:
                client.start()
                specs = client.list_tools()
            except McpError as exc:
                client.close()
                if on_error:
                    on_error(name, str(exc))
                continue
            started[name] = client
            for spec in specs:
                registry.add(_adapter(client, spec))

    return load


def _adapter(client: McpClient, spec: dict[str, Any]) -> Tool:
    remote = spec.get("name", "")

    def run(args: dict[str, Any], t: ToolCtx) -> str:
        try:
            text, is_error = client.call_tool(remote, args)
        except McpError as exc:
            raise ToolError(str(exc)) from exc
        if is_error:
            raise ToolError(text or f"{remote} reported an error")
        return text

    return Tool(tool_name(client.name, remote), spec.get("description") or remote,
                spec.get("inputSchema") or {"type": "object", "properties": {}}, run, risk_of(spec),
                source=f"mcp:{client.name}", meta={"server": client.name, "remote": remote, "timed": True})
