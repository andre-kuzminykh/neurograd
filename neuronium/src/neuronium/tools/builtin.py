"""Built-in tools: files inside the project, search, a calculator, web pages and the shell.

File tools are confined to the project root (a path that resolves outside it is refused). ``http_get``
and ``shell`` are risky by declaration, so in the default ``ask`` mode a person approves each call.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import html
import math
import operator
import os
import re
import secrets
import signal
import stat
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..changes import changes_of
from ..models.base import MAX_IMAGE_BYTES, image_of
from ..util import clip, head_tail
from .base import SPILL_DIR, Shown, Tool, ToolCtx, ToolError, schema, spill
from .documents import decode_text, is_binary, kind_of, read_document

SKIP_DIRS = {".git", ".neuronium", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
             ".pytest_cache", "dist", "build"}
MAX_READ = 40_000


def confine(root: Path, path: str) -> Path:
    """The path inside the workspace, or ``ToolError``. Neuronium's own folder (``.neuronium``: its settings, the
    keys in ``secrets.env``, its records) is out of bounds too, but for the run's spilled outputs: a tool that could
    read the keys or rewrite the permissions would hand a prompt injection both."""
    base = root.resolve()
    target = (base / (path or ".")).resolve()
    if target != base and base not in target.parents:
        raise ToolError(f"{path!r} is outside the workspace")
    own, spilled = base / ".neuronium", (base / SPILL_DIR).resolve()
    if (target == own or own in target.parents) and not (target == spilled or spilled in target.parents):
        raise ToolError(f"{path!r} is in Neuronium's own folder (its settings, keys and records), which tools do "
                        "not read or change")
    return target


class FileLedger:
    """What a run of the tool loop has read of each file (NG-302): a change of a file that exists is refused unless
    the run has read it, and refused again when the file changed after the read (a command, another program, a
    person), so the model never writes over text it has not seen. What the run writes itself stays read. Each run
    keeps its own: what a parent read, its sub-agent has not seen. ``harness.read_before_edit`` false: none."""

    def __init__(self) -> None:
        self._seen: dict[Path, tuple[int, str]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _state(data: bytes) -> tuple[int, str]:
        return len(data), hashlib.sha256(data).hexdigest()

    def saw(self, path: Path, data: bytes | None = None) -> None:
        """``path`` as the run now knows it: the bytes it read or wrote, or else what is on disk."""
        try:
            state = self._state(path.read_bytes() if data is None else data)
        except OSError:
            return
        with self._lock:
            self._seen[path] = state

    def forget(self, path: Path) -> None:
        with self._lock:
            self._seen.pop(path, None)

    def fresh(self, path: Path) -> bool:
        """Whether the run read ``path`` and it has not changed since."""
        with self._lock:
            seen = self._seen.get(path)
        try:
            return seen is not None and self._state(path.read_bytes()) == seen
        except OSError:
            return False

    def check(self, path: Path, shown: str) -> None:
        """``ToolError`` unless the run read ``path`` and it has not changed since."""
        with self._lock:
            known = path in self._seen
        if not known:
            raise ToolError(f"{shown} exists and this run has not read it: read it with fs_read first, then change "
                            "it (a new file can be written without reading)")
        if not self.fresh(path):
            raise ToolError(f"{shown} changed after this run read it (a command, another program or a person changed "
                            "it): read it again, then change it")


def _ledger(t: ToolCtx) -> FileLedger | None:
    return getattr(t.ctx, "files", None) if t.ctx is not None else None


def edit_check(args: dict[str, Any], t: ToolCtx) -> None:
    """Before the permissions and a person are asked: a change of a file that exists, which this run has not read
    or which changed after it read it, is refused (NG-302). Appending is not a change of what is there."""
    ledger = _ledger(t)
    if ledger is None or (args.get("mode") or "overwrite") == "append":
        return
    path = confine(t.root, str(args.get("path") or ""))
    if path.is_file():
        ledger.check(path, str(args.get("path")))


def fs_read(args: dict[str, Any], t: ToolCtx) -> str | Shown:
    """A file as text: a text file in its encoding, or the text of a workbook, document, slide deck or PDF
    (``documents``). A picture (PNG, JPEG, WebP, GIF) is shown to a tool loop whose model sees pictures (NG-905).
    Any other binary file, and a picture for a model that does not see, is refused with what it is, rather than
    read as noise."""
    path = confine(t.root, args["path"])
    if not path.is_file():
        raise ToolError(f"no such file: {args['path']}")
    text, data = read_document(path), None
    if text is None:
        data = path.read_bytes()
        if is_binary(data[:8192]):
            image = image_of(data, str(args["path"]))
            if image is not None:
                shown = _picture(image, len(data), t)
                if _ledger(t) is not None:
                    _ledger(t).saw(path, data)  # type: ignore[union-attr]
                return shown
            raise ToolError(f"{args['path']} is {kind_of(data[:8])} ({len(data)} bytes), not text; fs_read reads "
                            "text, workbooks (xlsx), documents (docx), slides (pptx) and PDFs: open this one with "
                            "the python tool")
        text = decode_text(data)
    ledger = _ledger(t)
    if ledger is not None:
        ledger.saw(path, data)
    lines = text.splitlines()
    start = max(1, int(args.get("offset") or 1))
    limit = int(args.get("limit") or 2000)
    chunk = "\n".join(lines[start - 1:start - 1 + limit])
    if len(lines) > start - 1 + limit:
        chunk += f"\n… [{len(lines) - (start - 1 + limit)} more lines; read with offset]"
    return head_tail(chunk, MAX_READ)


def _picture(image: Any, size: int, t: ToolCtx) -> Shown:
    """A picture ``fs_read`` read: shown to a model that sees (``Ctx.vision``), else refused with what it is."""
    what = f"{image.name} is a {image.media_type.split('/')[1].upper()} picture" + (
        f" of {image.width}×{image.height} pixels" if image.width and image.height else "") + f" ({size} bytes)"
    if not getattr(t.ctx, "vision", False):
        router = getattr(getattr(t.ctx, "engine", None), "router", None)
        if router is not None and router.vision(t.ctx.role_for("loop"), t.ctx.preset):  # type: ignore[union-attr]
            raise ToolError(f"{what}; pictures are shown to the model in the tool loop only (mode loop), and this "
                            "step reads text: say so if the task needs what it shows")
        raise ToolError(f"{what}; this model does not see pictures (a model that does is marked vision: true in the "
                        "models' config), so say so if the task needs what it shows, or read its data with the "
                        "python tool")
    if size > MAX_IMAGE_BYTES:
        raise ToolError(f"{what}, larger than the {MAX_IMAGE_BYTES // 1_000_000} MB a picture may be: make a smaller "
                        "copy with the python tool and read that")
    return Shown(f"{what}.", [image])  # the picture goes beside the text, in each provider's format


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
    """Write a file whole, or append to it. In the tool loop a file that exists is written over only when the run
    has read it and it has not changed since (``edit_check``); what the run wrote counts as read."""
    path = confine(t.root, args["path"])
    content = str(args.get("content", ""))
    append = (args.get("mode") or "overwrite") == "append"
    ledger = _ledger(t)
    if ledger is not None and not append and path.is_file():
        ledger.check(path, str(args["path"]))
    changes = changes_of(t.ctx)  # the run's summary of changes counts the lines (NG-306)
    before = _text_of(path) if changes is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    if append:
        known = ledger is not None and ledger.fresh(path)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(content)
        if ledger is not None:  # what it knew, and what it added; a file it had not read stays unread
            ledger.saw(path) if known else ledger.forget(path)
    else:
        write_atomic(path, content)
        if ledger is not None:
            ledger.saw(path)
    if changes is not None:
        changes.edited(path, before, (before or "") + content if append else content)
    return f"wrote {len(content.encode('utf-8'))} bytes to {args['path']}"


def _text_of(path: Path) -> str | None:
    """A file's text as the file tools read it, for counting the lines a change makes; None for no file, or not
    text."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if is_binary(data[:8192]):
        return None
    codec, bom = text_codec(data)
    try:
        return data[len(bom):].decode(codec)
    except UnicodeDecodeError:
        return None


def text_codec(data: bytes) -> tuple[str, bytes]:
    """The encoding a text file is written back in, and its byte order mark, as ``decode_text`` reads it: UTF-8
    (with its mark or none), UTF-16 with a mark, else Windows-1252."""
    for bom, codec in ((b"\xef\xbb\xbf", "utf-8"), (b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be")):
        if data.startswith(bom):
            return codec, bom
    try:
        data.decode("utf-8")
        return "utf-8", b""
    except UnicodeDecodeError:
        return "cp1252", b""


def fs_edit(args: dict[str, Any], t: ToolCtx) -> str:
    """Replace an exact piece of a text file (NG-303): ``old`` must occur once, or ``replace_all`` replaces every
    one. The file keeps its encoding and its line endings: a file whose lines end in CR LF is matched and written
    with them, though the model writes LF as ``fs_read`` shows it. The answer is the lines around the change,
    numbered, three before and three after. In the tool loop the file must have been read, and not changed since."""
    shown = str(args["path"])
    path = confine(t.root, shown)
    if not path.is_file():
        raise ToolError(f"no such file: {shown} (fs_edit changes a file that exists; fs_write makes a new one)")
    old, new = str(args["old"]), str(args.get("new") or "")
    if not old:
        raise ToolError("old is empty: give the exact text to replace, as fs_read shows it")
    ledger = _ledger(t)
    if ledger is not None:
        ledger.check(path, shown)
    data = path.read_bytes()
    if data.startswith((b"%PDF", b"PK\x03\x04")) or is_binary(data[:8192]):
        raise ToolError(f"{shown} is {kind_of(data[:8])}, not a text file: fs_edit changes text; use python for it")
    codec, bom = text_codec(data)
    try:
        text = data[len(bom):].decode(codec)
    except UnicodeDecodeError:
        raise ToolError(f"{shown} is not in an encoding fs_edit can write back as it was: change it with python"
                        ) from None
    crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    body = text.replace("\r\n", "\n") if crlf else text
    old, new = (old.replace("\r\n", "\n"), new.replace("\r\n", "\n")) if crlf else (old, new)
    found = body.count(old)
    if not found:
        squash = " ".join(old.split())
        hint = (" The words are there with other spaces or line breaks: copy them exactly." if squash and squash in
                " ".join(body.split()) else " Read the file again and copy the text exactly.")
        if "\r\n" in text and not crlf:
            hint += " Its lines end in CR LF and in LF both: replace one line at a time."
        raise ToolError(f"the text to replace is not in {shown}.{hint}")
    if found > 1 and not args.get("replace_all"):
        raise ToolError(f"the text to replace occurs {found} times in {shown}: give more of the text around it so it "
                        "occurs once, or set replace_all to change every one")
    if old == new:
        raise ToolError("old and new are the same: nothing would change")
    at, was = body.index(old), body
    body = body.replace(old, new) if args.get("replace_all") else body.replace(old, new, 1)
    try:
        payload = bom + (body.replace("\n", "\r\n") if crlf else body).encode(codec)
    except UnicodeEncodeError:
        raise ToolError(f"the new text has characters {shown}'s encoding ({codec}) cannot hold") from None
    write_atomic(path, payload)
    if ledger is not None:
        ledger.saw(path, payload)
    changes = changes_of(t.ctx)
    if changes is not None:
        changes.edited(path, was, body)
    lines, first = body.split("\n"), body.count("\n", 0, at)
    span = max(1, new.count("\n") + (0 if new.endswith("\n") else 1))  # the lines the new text takes
    lo, hi = max(0, first - 3), min(len(lines), first + span + 3)
    around = "\n".join(f"{n + 1:>6}\t{lines[n]}" for n in range(lo, hi))
    many = f" in {found} places (the first shown)" if found > 1 else ""
    return f"edited {shown}{many}:\n{around}"


def write_atomic(path: Path, content: str | bytes) -> None:
    """Replace a file's text all at once: a temporary file beside it is written and synced, then renamed over
    it, so a reader sees the old text or the new, never part of it. The file keeps its permissions; a new one gets
    the usual ones (0o666 less the umask), not a temporary file's 0o600. Text is written as UTF-8; bytes as they are.
    Regression: ``write_text`` empties the file before it writes, so a process stopped in between left it cut."""
    try:
        mode: int | None = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)  # the umask applies, as for a new file
    try:
        with (os.fdopen(fd, "wb") if isinstance(content, bytes) else os.fdopen(fd, "w", encoding="utf-8")) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    with contextlib.suppress(OSError):  # the rename itself is durable once the folder is synced
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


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
        if not f.is_file() or (f != base and any(part in SKIP_DIRS for part in f.relative_to(base).parts)):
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
    return spill(raw.strip(), t, "http_get", int(args.get("max_chars") or 20_000))


SAFE_ENV = {"PATH", "HOME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "TERM", "USER", "LOGNAME", "SHELL"}
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|COOKIE|AUTH", re.I)
LEFT = "\n[note] processes the command left running in the background were stopped"


def child_env(t: ToolCtx) -> dict[str, str]:
    """The environment of a command or a program the model wrote: a few harmless variables (the path, the home
    folder, the locale, the time zone…), ``NEURONIUM=1``, and those the harness setting ``shell_env`` names. A
    name that looks like a secret (KEY, TOKEN, SECRET, PASSWORD…) never passes, even named there; naming one
    is recorded (``tool.env_refused``).
    Regression: ``shell`` passed the whole environment and ``python`` inherited it (``-I`` drops only PYTHON*
    variables), so code a model wrote could read and print the provider's API key."""
    named = [str(n) for n in ((t.ctx.h("shell_env", []) if t.ctx is not None else []) or [])]
    refused = sorted(n for n in named if SECRET_NAME.search(n))
    if refused and t.ctx is not None:
        t.ctx.emit("tool.env_refused", names=refused)
    passed = SAFE_ENV | {n for n in named if n not in refused}
    env = {k: v for k, v in os.environ.items()
           if (k in passed or k.startswith("LC_")) and not SECRET_NAME.search(k)}
    env["NEURONIUM"] = "1"
    return env


def _group_alive(pgid: int) -> bool:
    """Whether a process of the group still runs: a zombie, which no init reaps in some containers, does not."""
    proc = Path("/proc")
    if not proc.is_dir():
        try:
            os.killpg(pgid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            return True
    return False


def _stop_group(pgid: int, grace: float = 2.0) -> bool:
    """Stop every process of the group, gently, then by force after ``grace`` seconds; whether any was left."""
    if not _group_alive(pgid):
        return False
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and _group_alive(pgid):
        time.sleep(0.05)
    if _group_alive(pgid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
    return True


def run_process(argv: list[str], cwd: Path, timeout: float, env: dict[str, str]) -> tuple[int, str, str, bool]:
    """Run a command in a process group of its own, its output going to files rather than pipes, and stop the whole
    group when the command ends or at the timeout: (exit code, output, errors, whether processes were left).
    Regression: a command that left a process in the background (``sleep 30 & echo hi``) held the output pipe
    open, so the call waited for the timeout and said it timed out, and the process lived on; at a timeout, the
    processes the command had started lived on too."""
    if os.name != "posix":  # no process groups to stop: the plain run, with the same environment
        try:
            done = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"timed out after {timeout:.0f}s") from exc
        return done.returncode, done.stdout or "", done.stderr or "", False
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_group(proc.pid)
            proc.wait()
            raise ToolError(f"timed out after {timeout:.0f}s; it and the processes it started were stopped"
                            ) from None
        left = _stop_group(proc.pid)
        out.seek(0)
        err.seek(0)
        return code, out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace"), left


def shell(args: dict[str, Any], t: ToolCtx) -> str:
    command = str(args["command"])
    timeout = float(args.get("timeout") or 60)
    code, stdout, stderr, left = run_process(["/bin/sh", "-c", command], t.root, timeout, child_env(t))
    out = f"exit {code}\n{stdout}"
    if stderr.strip():
        out += f"\n[stderr]\n{stderr}"
    return spill(out, t, "shell", 20_000) + (LEFT if left else "")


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
        status, stdout, stderr, left = run_process([sys.executable, "-I", "-c", inner if inner is not None else code],
                                                   t.root, timeout, child_env(t))
    except ToolError as exc:
        raise ToolError(f"python: {exc}") from None
    out = stdout + (("\n[stderr]\n" + stderr) if stderr else "")
    note = "\n[note] the code came in a markdown fence; the code inside it was run" if inner is not None else ""
    return spill(f"exit {status}\n{out}".strip(), t, "python", 20_000) + note + (LEFT if left else "")


def builtin_tools() -> list[Tool]:
    return [
        Tool("fs_read", "Read a file of the project as text, optionally from a line offset: a text file, or the "
                        "text of a workbook (xlsx: each sheet as CSV), a document (docx), slides (pptx) or a PDF; "
                        "a picture (png, jpg, webp, gif) is shown to a model that sees pictures.",
             schema({"path": "string", "offset": "integer", "limit": "integer"}, ["path"]), fs_read, "read"),
        Tool("fs_list", "List files and folders of the project; pattern is a glob, recursive walks sub-folders.",
             schema({"path": "string", "pattern": "string", "recursive": "boolean"}), fs_list, "read"),
        Tool("fs_grep", "Search the project's text files for a regular expression; returns file:line matches.",
             schema({"pattern": "string", "path": "string", "glob": "string", "limit": "integer"}, ["pattern"]),
             fs_grep, "read"),
        Tool("fs_write", "Write a text file of the project whole, or append to it. To change a part of a file, use "
                         "fs_edit; to write over a file that exists, read it first.",
             schema({"path": "string", "content": "string", "mode": {"type": "string", "enum": ["overwrite", "append"]}},
                    ["path", "content"]), fs_write, "write", check=edit_check),
        Tool("fs_edit", "Replace an exact piece of a text file of the project with new text: old must occur in the "
                        "file once, copied as fs_read shows it (or set replace_all to change every one). Read the "
                        "file first. Returns the changed lines with three lines around them.",
             schema({"path": "string", "old": "string", "new": "string", "replace_all": "boolean"},
                    ["path", "old", "new"]), fs_edit, "write", check=edit_check),
        Tool("calc", "Evaluate an arithmetic expression exactly: + - * / // % **, round, min, max, abs, sqrt, log, "
             "sin, cos … (a total, a difference, the lowest or the highest of several numbers).",
             schema({"expression": "string"}, ["expression"]), calc, "read"),
        Tool("http_get", "Fetch a web page or API over HTTP(S) and return its text.",
             schema({"url": "string", "max_chars": "integer"}, ["url"]), http_get, "network",
             meta={"timed": True}),
        Tool("shell", "Run a shell command in the project folder and return its exit code and output (past 20,000 "
                      "characters its middle is cut).",
             schema({"command": "string", "timeout": "number"}, ["command"]), shell, "exec", meta={"timed": True}),
        Tool("python", "Run Python code in a new interpreter in the project folder and return what it prints (past "
                       "20,000 characters its middle is cut: print what matters, or write it to a file and read that "
                       "in parts); files it writes stay in the project.",
             schema({"code": "string", "timeout": "number"}, ["code"]), python_run, "exec", meta={"timed": True}),
    ]
