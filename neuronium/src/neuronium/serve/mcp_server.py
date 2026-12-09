"""neuronium as an MCP server (stdio, JSON-RPC 2.0, one JSON message per line).

    neuronium mcp serve          # register this command with any MCP client (an IDE, another agent)

Tools: ``neuronium_run`` (solve a task with the self-improving agent), ``neuronium_ask`` (answer from the
data graph with citations), ``neuronium_remember``, ``neuronium_ingest_text``, ``neuronium_feedback`` (rate a
run — the engine learns from it), ``neuronium_skills``, ``neuronium_think``.

stdout is the protocol channel, so nothing else writes to it; logs go to stderr. Nobody can be asked to
approve a risky tool call here: such calls follow the workspace permissions (``auto`` / allow rules) or are
denied. A ``notifications/cancelled`` for a running ``neuronium_run`` stops that run.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, TextIO

from .._version import __version__
from ..util import clip, new_id

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Engine

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


TOOLS: list[dict[str, Any]] = [
    {"name": "neuronium_run",
     "description": "Solve a task with neuronium's self-improving agent: it reuses a learned skill when one fits, "
                    "otherwise plans a graph of operations (model calls, code, tools, sub-agents), runs and verifies "
                    "it. Returns the answer and a run_id to rate with neuronium_feedback.",
     "inputSchema": _schema({"task": {"type": "string"}, "skill": {"type": "string"},
                             "context": {"type": "string", "description": "background for the task"}}, ["task"])},
    {"name": "neuronium_ask", "annotations": {"readOnlyHint": True, "openWorldHint": False},
     "description": "Answer a question from neuronium's knowledge graph (ingested documents and notes) with "
                    "agentic GraphRAG; every claim cites a numbered source.",
     "inputSchema": _schema({"question": {"type": "string"}}, ["question"])},
    {"name": "neuronium_remember",
     "description": "Store a fact in neuronium's knowledge graph for later tasks and questions.",
     "inputSchema": _schema({"text": {"type": "string"}, "title": {"type": "string"}}, ["text"])},
    {"name": "neuronium_ingest_text",
     "description": "Add a document's text to the knowledge graph (chunked, linked to the entities it mentions).",
     "inputSchema": _schema({"text": {"type": "string"}, "source": {"type": "string"}, "title": {"type": "string"}},
                            ["text", "source"])},
    {"name": "neuronium_feedback",
     "description": "Rate a neuronium run (+ / - or 1..5), say what was wrong, give the right answer: neuronium "
                    "learns from it (lessons, eval cases, skill edits checked against evals).",
     "inputSchema": _schema({"run_id": {"type": "string"}, "rating": {"type": "string"},
                             "comment": {"type": "string"}, "correction": {"type": "string"}}, ["run_id", "rating"])},
    {"name": "neuronium_skills", "annotations": {"readOnlyHint": True, "openWorldHint": False},
     "description": "List the skills neuronium has learned or imported (name, status, reliability, description).",
     "inputSchema": _schema({}, [])},
    {"name": "neuronium_think", "annotations": {"readOnlyHint": True, "openWorldHint": False},
     "description": "Reason about a problem with an explicit thought graph (graph-of-thoughts by default); no tools.",
     "inputSchema": _schema({"problem": {"type": "string"},
                             "strategy": {"type": "string", "enum": ["direct", "cot", "sc", "tot", "got", "heavy"]}},
                            ["problem"])},
]


class McpServer:
    def __init__(self, engine: "Engine", out: TextIO | None = None) -> None:
        self.engine = engine
        engine.approver = None  # nobody to ask: permissions decide, the rest is denied
        self.out = out or sys.stdout
        self.write_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp")
        self.running: dict[Any, str] = {}  # request id → run id

    # -- transport -------------------------------------------------------------------------------------------
    def send(self, message: dict[str, Any]) -> None:
        with self.write_lock:
            self.out.write(json.dumps(message, ensure_ascii=False, default=str) + "\n")
            self.out.flush()

    def reply(self, rid: Any, result: Any = None, error: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid}
        if error is not None:
            msg["error"] = error
        else:
            msg["result"] = result
        self.send(msg)

    def serve(self, inp: TextIO | None = None) -> int:
        inp = inp or sys.stdin
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self.reply(None, error={"code": -32700, "message": "parse error"})
                continue
            for one in msg if isinstance(msg, list) else [msg]:
                self.handle(one)
        self.pool.shutdown(wait=True)
        return 0

    # -- protocol --------------------------------------------------------------------------------------------
    def handle(self, msg: dict[str, Any]) -> None:
        if not isinstance(msg, dict) or "method" not in msg:
            return  # a response to something we never asked, or junk
        method, rid, params = msg["method"], msg.get("id"), msg.get("params") or {}
        if rid is None:  # a notification
            if method == "notifications/cancelled":
                run_id = self.running.get(params.get("requestId"))
                if run_id:
                    self.engine.cancel(run_id, str(params.get("reason") or "cancelled by the client"))
            return
        if method == "initialize":
            asked = str(params.get("protocolVersion") or "")
            self.reply(rid, {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                             "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": {"name": "neuronium", "version": __version__},
                             "instructions": "neuronium: a self-improving agent with a knowledge graph. Use "
                                             "neuronium_run for tasks, neuronium_ask for questions about ingested "
                                             "knowledge, and neuronium_feedback to teach it."})
        elif method == "ping":
            self.reply(rid, {})
        elif method == "tools/list":
            self.reply(rid, {"tools": TOOLS})
        elif method == "tools/call":
            self.pool.submit(self._call, rid, str(params.get("name") or ""), params.get("arguments") or {})
        elif method in ("resources/list", "prompts/list"):
            self.reply(rid, {method.split("/")[0]: []})
        else:
            self.reply(rid, error={"code": -32601, "message": f"method not found: {method}"})

    def _call(self, rid: Any, name: str, args: dict[str, Any]) -> None:
        try:
            fn = self._tools().get(name)
            if fn is None:
                self.reply(rid, error={"code": -32602, "message": f"unknown tool {name!r}"})
                return
            text, is_error = fn(rid, args)
            self.reply(rid, {"content": [{"type": "text", "text": text}], "isError": is_error})
        except Exception as exc:  # a tool failure is a result the client's model can read, not a crash
            self.reply(rid, {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True})
        finally:
            self.running.pop(rid, None)

    def _tools(self) -> dict[str, Callable[[Any, dict[str, Any]], tuple[str, bool]]]:
        e = self.engine

        def need(args: dict[str, Any], key: str) -> str:
            value = str(args.get(key) or "").strip()
            if not value:
                raise ValueError(f"{key!r} is required")
            return value

        def run(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            run_id = new_id("run")
            self.running[rid] = run_id
            result = e.run(need(args, "task"), skill=args.get("skill") or None, context=args.get("context") or None,
                           run_id=run_id)
            score = "" if result.score is None else f", verified score {result.score:.2f}"
            tail = f"\n\n[run_id {result.run_id}: {result.status}{score}" + \
                   (f", skill {result.skill}" if result.skill else "") + "]"
            if not result.ok:
                return f"the run {result.status}: {result.error}{tail}", True
            return result.text() + tail, False

        def ask(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            res = e.ask(need(args, "question"))
            sources = "\n".join(f"[{x['n']}] {x.get('source') or x.get('type')}: {clip(x.get('text') or '', 200)}"
                                for x in res.get("evidence") or [])
            return res["answer"] + (f"\n\nSources:\n{sources}" if sources else ""), not res.get("answer")

        def remember(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            return f"remembered as {e.remember(need(args, 'text'), source='mcp', title=args.get('title'))}", False

        def ingest(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            rep = e.ingest(text=need(args, "text"), source=need(args, "source"), title=args.get("title"))
            return ("unchanged" if rep.get("unchanged") else
                    f"ingested: {rep.get('chunks', 0)} chunk(s), {rep.get('entities', 0)} entity link(s)"), False

        def feedback(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            rep = e.feedback(need(args, "run_id"), need(args, "rating"), comment=str(args.get("comment") or ""),
                             correction=str(args.get("correction") or ""), source="mcp")
            learn = rep.get("learn") or {}
            lines = [f"feedback stored on {rep['feedback']['run_id']}"]
            lines += [f"- {u}" for u in learn.get("updates") or []]
            lines += [f"- {p['kind']} {p['target']}: {p['status']}" for p in learn.get("proposals") or []]
            return "\n".join(lines), False

        def skills(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            rows = e.skills.list()
            if not rows:
                return "no skills yet", False
            return "\n".join(f"{s.name} v{s.version} ({s.status}, reliability {s.reliability():.2f}): {s.description}"
                             for s in rows), False

        def think(rid: Any, args: dict[str, Any]) -> tuple[str, bool]:
            return e.think(need(args, "problem"), strategy=str(args.get("strategy") or "got"))["answer"], False

        return {"neuronium_run": run, "neuronium_ask": ask, "neuronium_remember": remember,
                "neuronium_ingest_text": ingest, "neuronium_feedback": feedback, "neuronium_skills": skills,
                "neuronium_think": think}


def serve_stdio(engine: "Engine") -> int:
    return McpServer(engine).serve()
