"""``neuronium watch``: a run as a graph of operations (NG-1403) — on a page that follows it while it works, in a file
that plays it again, or in lines of text in the terminal."""
from __future__ import annotations

import contextlib
import getpass
import html
import json
import os
import shutil
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .opgraph import Reader
from .util import clip

if TYPE_CHECKING:  # pragma: no cover
    from .cli import App

COLOURS = {"done": "32", "failed": "31", "running": "36", "asking": "35", "change": "33", "gone": "2", "skipped": "2",
           "waiting": "2", "run": "1"}


def add_command(add: Callable[..., Any]) -> None:
    sp = add("watch", cmd_watch, "a run as a graph of operations: a page that follows it live, --html FILE that plays "
                                 "it again, --text in the terminal")
    sp.add_argument("run", nargs="?", help="a run (its id, the beginning of it, or `last`); none: the one that works "
                                           "now, or a page to give a task on")
    sp.add_argument("--html", metavar="FILE", help="write the run into one file that needs no server")
    sp.add_argument("--text", action="store_true", help="in lines of text, here; a run that works is followed")
    sp.add_argument("--port", type=int, help="the page's port on this computer (config server.port, 8765)")
    sp.add_argument("--no-open", action="store_true", help="say the page's address and open no browser")
    sp.add_argument("--lang", choices=["en", "ru"], help="the language of the file and of the text (else the system's)")


def language(asked: str | None = None) -> str:
    """The person's language, as their system says it."""
    system = next((os.environ[k] for k in ("LC_ALL", "LC_MESSAGES", "LANG") if os.environ.get(k)), "")
    return asked or ("ru" if system.lower().startswith("ru") else "en")


def recorded(engine: Any, run: dict[str, Any], lang: str = "", *, play: bool = True) -> str:
    """A run in one page that plays it again, with its outline as the text of it."""
    from .web import outline, recording

    reader = Reader(engine, run.get("root_id") or run["id"])
    patches = reader.news()
    return recording(patches, title=clip(" ".join(str(run.get("task") or "").split()), 80), lang=lang, play=play,
                     plain="\n".join(outline(reader.graph, lang, width=160)))


def cmd_watch(app: "App") -> int:
    a = app.args
    e = app.open(trace=False)
    run = None
    if a.run or a.html or a.text:
        run = e.runs.resolve(a.run or "last")
        if run is None:
            sys.stderr.write(f"no run {a.run!r}\n" if a.run else "no runs yet\n")
            return 1
    if a.html:
        path = Path(a.html).expanduser()
        path.write_text(recorded(e, run, language(a.lang)), encoding="utf-8")
        print(path)
        return 0
    if a.text:
        return _text(app, e, run, language(a.lang))
    return _page(app, e, run)


# == in the terminal ============================================================================================
def _text(app: "App", e: Any, run: dict[str, Any], lang: str) -> int:
    from .web import outline

    reader, live = Reader(e, run.get("root_id") or run["id"]), sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    colour = live and not os.environ.get("NO_COLOR")
    drawn = 0

    def paint(text: str, how: str) -> str:
        return f"\033[{COLOURS[how]}m{text}\033[0m" if colour and how in COLOURS else text

    while True:
        reader.news()
        over = reader.graph.ended or (e.runs.get(reader.root) or {}).get("status") != "running"
        width, height = shutil.get_terminal_size((110, 40))
        lines = outline(reader.graph, lang, width=max(40, width - 1) if live else 160, paint=paint,
                        limit=0 if over else max(8, height - 2))
        if over or live:
            sys.stdout.write(("\033[{}F\033[J".format(drawn) if drawn else "") + "\n".join(lines) + "\n")
            sys.stdout.flush()
            drawn = len(lines)
        if over:
            return 0
        time.sleep(0.4)


# == on a page ==================================================================================================
def _page(app: "App", e: Any, run: dict[str, Any] | None) -> int:
    from .serve.http import serve

    a, cfg = app.args, e.workspace.config.get("server") or {}
    token = e.workspace.secret(str(cfg.get("token_env") or "NEURONIUM_API_TOKEN")) or ""
    port, name = int(a.port or cfg.get("port") or 8765), f"#{run['root_id'] or run['id']}" if run else ""

    def show(base: str) -> None:
        url = f"{base}/watch{name}"
        sys.stderr.write(f"the graph of operations: {url}\n")
        if a.no_open or not _screen():
            where = base.rsplit(":", 1)[1]
            sys.stderr.write("" if a.no_open else
                             "this computer has no screen of its own. On yours, run\n"
                             f"  ssh -L {where}:127.0.0.1:{where} {getpass.getuser()}@<the address you connect to it by>\n"
                             "and open the page above in a browser there.\n")
        else:
            _open(e.workspace.home, url, token)

    if _ours(port, token, str(e.workspace.home)):  # this workspace is served already: its page shows every run
        show(f"http://127.0.0.1:{port}")
        return 0
    return serve(e, host="127.0.0.1", port=port, ready=show, spare=a.port is None)


def _ours(port: int, token: str, home: str) -> bool:
    """Whether a server of this workspace listens on the port already."""
    ask = urllib.request.Request(f"http://127.0.0.1:{port}/v1/info",
                                 headers={"Authorization": f"Bearer {token}"} if token else {})
    with contextlib.suppress(OSError, ValueError):
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=2) as r:
            return json.loads(r.read()).get("workspace") == home
    return False


def _screen() -> bool:
    """Whether a browser opened here would be seen by whoever typed the command."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return sys.platform in ("darwin", "win32") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open(home: Path, url: str, token: str) -> None:
    """Open the page in the person's browser. A token goes there through a file only they can read: a command's words are
    seen by everybody on the computer."""
    if token:
        door, there = home / "watch.html", html.escape(url.split("#")[0] + "#token=" + token, quote=True)
        door.touch(mode=0o600)
        door.chmod(0o600)
        door.write_text(f'<!DOCTYPE html><meta http-equiv="refresh" content="0;url={there}">', encoding="utf-8")
        url = door.resolve().as_uri()
    with contextlib.suppress(webbrowser.Error, OSError):
        webbrowser.open(url)
