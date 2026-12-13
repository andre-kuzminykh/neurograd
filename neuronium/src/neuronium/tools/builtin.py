"""Built-in tools: files inside the project, search, a calculator, web pages and the shell.

File tools are confined to the project root (a path that resolves outside it is refused). ``http_get``
and ``shell`` are risky by declaration, so in the default ``ask`` mode a person approves each call.
"""
from __future__ import annotations

import ast
import html
import math
import operator
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from ..util import clip, head_tail
from .base import Tool, ToolCtx, ToolError, schema
from .documents import decode_text, is_binary, kind_of, read_document

SKIP_DIRS = {".git", ".neuronium", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
             ".pytest_cache", "dist", "build"}
MAX_READ = 40_000


def confine(root: Path, path: str) -> Path:
    base = root.resolve()
    target = (base / (path or ".")).resolve()
    if target != base and base not in target.parents:
        raise ToolError(f"{path!r} is outside the workspace")
    return target


def fs_read(args: dict[str, Any], t: ToolCtx) -> str:
    """A file as text: a text file in its encoding, or the text of a workbook, document, slide deck or PDF
    (``documents``). Any other binary file is refused with what it is, rather than read as noise."""
    path = confine(t.root, args["path"])
    if not path.is_file():
        raise ToolError(f"no such file: {args['path']}")
    text = read_document(path)
    if text is None:
        data = path.read_bytes()
        if is_binary(data[:8192]):
            raise ToolError(f"{args['path']} is {kind_of(data[:8])} ({len(data)} bytes), not text; fs_read reads "
                            "text, workbooks (xlsx), documents (docx), slides (pptx) and PDFs: open this one with "
                            "the python tool")
        text = decode_text(data)
    lines = text.splitlines()
    start = max(1, int(args.get("offset") or 1))
    limit = int(args.get("limit") or 2000)
    chunk = "\n".join(lines[start - 1:start - 1 + limit])
    if len(lines) > start - 1 + limit:
        chunk += f"\n… [{len(lines) - (start - 1 + limit)} more lines; read with offset]"
    return head_tail(chunk, MAX_READ)


def fs_list(args: dict[str, Any], t: ToolCtx) -> str:
    base = confine(t.root, args.get("path") or ".")
    if not base.is_dir():
        raise ToolError(f"not a folder: {args.get('path')}")
    pattern = args.get("pattern") or "*"
    recursive = bool(args.get("recursive"))
    out = []
    walker = base.rglob(pattern) if recursive else base.glob(pattern)
    for p in sorted(walker):
        if any(part in SKIP_DIRS for part in p.relative_to(base).parts):
            continue
        rel = p.relative_to(t.root.resolve())
        out.append(f"{rel}/" if p.is_dir() else f"{rel} ({p.stat().st_size} B)")
        if len(out) >= 300:
            out.append("… (more entries)")
            break
    return "\n".join(out) or "(empty)"


def fs_write(args: dict[str, Any], t: ToolCtx) -> str:
    path = confine(t.root, args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    content = str(args.get("content", ""))
    if (args.get("mode") or "overwrite") == "append":
        with path.open("a", encoding="utf-8") as fh:
            fh.write(content)
    else:
        path.write_text(content, encoding="utf-8")
    return f"wrote {len(content.encode('utf-8'))} bytes to {args['path']}"


def fs_grep(args: dict[str, Any], t: ToolCtx) -> str:
    try:
        rx = re.compile(args["pattern"], re.I)
    except re.error as exc:
        raise ToolError(f"bad pattern: {exc}") from exc
    base = confine(t.root, args.get("path") or ".")
    glob = args.get("glob") or "*"
    files = [base] if base.is_file() else sorted(base.rglob(glob))
    hits = []
    for f in files:
        if not f.is_file() or any(part in SKIP_DIRS for part in f.parts):
            continue
        try:
            if f.stat().st_size > 2_000_000:
                continue
            data = f.read_bytes()
            if is_binary(data[:8192]):  # a workbook, a PDF or an image: its bytes would match as noise
                continue
            for n, line in enumerate(decode_text(data).splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{f.relative_to(t.root.resolve())}:{n}: {clip(line.strip(), 200)}")
                    if len(hits) >= int(args.get("limit") or 60):
                        return "\n".join(hits) + "\n… (limit reached)"
        except OSError:
            continue
    return "\n".join(hits) or "no matches"


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FN = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt, "log": math.log,
       "log10": math.log10, "exp": math.exp, "sin": math.sin, "cos": math.cos, "tan": math.tan,
       "floor": math.floor, "ceil": math.ceil}
_CONST = {"pi": math.pi, "e": math.e}


def safe_eval_math(expression: str) -> float | int:
    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ToolError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONST:
            return _CONST[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FN:
            return _FN[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"unsupported expression: {ast.dump(node)[:80]}")

    try:
        return ev(ast.parse(expression.replace("^", "**"), mode="eval"))
    except (SyntaxError, ZeroDivisionError, ValueError, TypeError) as exc:
        raise ToolError(f"cannot evaluate {expression!r}: {exc}") from exc


def calc(args: dict[str, Any], t: ToolCtx) -> str:
    value = safe_eval_math(str(args["expression"]))
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return str(value)


_TAGS = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)


def http_get(args: dict[str, Any], t: ToolCtx) -> str:
    url = str(args["url"])
    if not url.startswith(("http://", "https://")):
        raise ToolError("only http(s) URLs")
    req = urllib.request.Request(url, headers={"User-Agent": "neuronium/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=float(args.get("timeout") or 20)) as resp:
            raw = resp.read(3_000_000).decode("utf-8", errors="replace")
            ctype = resp.headers.get("Content-Type", "")
    except Exception as exc:
        raise ToolError(f"cannot fetch {url}: {exc}") from exc
    if "html" in ctype or raw.lstrip().lower().startswith("<!doctype html") or "<html" in raw[:500].lower():
        raw = html.unescape(_TAGS.sub(" ", raw))
        raw = re.sub(r"\s+\n", "\n", re.sub(r"[ \t]+", " ", raw))
    return head_tail(raw.strip(), int(args.get("max_chars") or 20_000))


def shell(args: dict[str, Any], t: ToolCtx) -> str:
    command = str(args["command"])
    timeout = float(args.get("timeout") or 60)
    try:
        proc = subprocess.run(["/bin/sh", "-c", command], cwd=str(t.root), capture_output=True, text=True,
                              timeout=timeout, env={**os.environ, "NEURONIUM": "1"})
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"timed out after {timeout:.0f}s") from exc
    out = f"exit {proc.returncode}\n{proc.stdout}"
    if proc.stderr.strip():
        out += f"\n[stderr]\n{proc.stderr}"
    return head_tail(out, 20_000)


FENCED = re.compile(r"```[\w+.-]*[^\n]*\n(.*?)```", re.DOTALL)


def unfence(code: str) -> str | None:
    """The code inside a markdown fence, when the text as given is not Python and holds exactly one fenced block:
    models wrap code in fences, and a plan passes a step's reply on as code (``{"code": "{{s3}}"}``), where a
    fence made the whole step a syntax error. Text that compiles is never touched."""
    try:
        compile(code, "<code>", "exec")
        return None
    except SyntaxError:
        blocks = FENCED.findall(code)
        return blocks[0] if len(blocks) == 1 else None
    except ValueError:  # a null byte: not code a fence could explain
        return None


def python_run(args: dict[str, Any], t: ToolCtx) -> str:
    """Run Python code in a new interpreter (``-I``: no environment, user site or current folder on its path), in
    the project folder: files it writes stay there. Code that came in a markdown fence runs from inside it."""
    import sys

    timeout = min(600, int(args.get("timeout") or 60))
    code = str(args["code"])
    inner = unfence(code)
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", inner if inner is not None else code], cwd=str(t.root),
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ToolError(f"python: timed out after {timeout}s") from None
    out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    note = "\n[note] the code came in a markdown fence; the code inside it was run" if inner is not None else ""
    return head_tail(f"exit {proc.returncode}\n{out}".strip(), 20_000) + note


def builtin_tools() -> list[Tool]:
    return [
        Tool("fs_read", "Read a file of the project as text, optionally from a line offset: a text file, or the "
                        "text of a workbook (xlsx: each sheet as CSV), a document (docx), slides (pptx) or a PDF.",
             schema({"path": "string", "offset": "integer", "limit": "integer"}, ["path"]), fs_read, "read"),
        Tool("fs_list", "List files and folders of the project; pattern is a glob, recursive walks sub-folders.",
             schema({"path": "string", "pattern": "string", "recursive": "boolean"}), fs_list, "read"),
        Tool("fs_grep", "Search the project's text files for a regular expression; returns file:line matches.",
             schema({"pattern": "string", "path": "string", "glob": "string", "limit": "integer"}, ["pattern"]),
             fs_grep, "read"),
        Tool("fs_write", "Write (or append to) a text file in the project.",
             schema({"path": "string", "content": "string", "mode": {"type": "string", "enum": ["overwrite", "append"]}},
                    ["path", "content"]), fs_write, "write"),
        Tool("calc", "Evaluate an arithmetic expression exactly: + - * / // % **, round, min, max, abs, sqrt, log, "
             "sin, cos … (a total, a difference, the lowest or the highest of several numbers).",
             schema({"expression": "string"}, ["expression"]), calc, "read"),
        Tool("http_get", "Fetch a web page or API over HTTP(S) and return its text.",
             schema({"url": "string", "max_chars": "integer"}, ["url"]), http_get, "network"),
        Tool("shell", "Run a shell command in the project folder and return its exit code and output (past 20,000 "
                      "characters its middle is cut).",
             schema({"command": "string", "timeout": "number"}, ["command"]), shell, "exec"),
        Tool("python", "Run Python code in a new interpreter in the project folder and return what it prints (past "
                       "20,000 characters its middle is cut: print what matters, or write it to a file and read that "
                       "in parts); files it writes stay in the project.",
             schema({"code": "string", "timeout": "number"}, ["code"]), python_run, "exec"),
    ]
