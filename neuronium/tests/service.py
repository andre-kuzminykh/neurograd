"""A service of a test's own on this computer: it keeps what it was sent and answers as the test says."""
from __future__ import annotations

import json
import re
import threading
import urllib.parse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Sent:
    """One request that came."""

    method: str
    path: str
    query: dict[str, Any]  # a value, or a list where a name comes several times
    headers: dict[str, str]
    body: bytes

    @property
    def line(self) -> str:
        return f"{self.method} {self.path}"

    @property
    def json(self) -> Any:
        return json.loads(self.body) if self.body else None

    @property
    def form(self) -> dict[str, Any]:
        return _flat(self.body.decode())

    @property
    def parts(self) -> dict[str, Any]:
        """The parts of a body in several: a text, or (name of the file, type, bytes)."""
        out: dict[Any, Any] = {}
        mark = b"--" + self.headers["content-type"].partition("boundary=")[2].strip('"').encode()
        for i, one in enumerate(self.body.split(mark)[1:-1]):
            head, _, data = one.removeprefix(b"\r\n").removesuffix(b"\r\n").partition(b"\r\n\r\n")
            said = head.decode()
            name, file, kind = (m and m.group(1) for m in (re.search(p, said, re.I) for p in (r'[ ;]name="([^"]*)"', r'filename="([^"]*)"', r"content-type:\s*([^\s;]+)")))
            out[name or i] = (file, kind, data) if file else data.decode()
        return out


def _flat(said: str) -> dict[str, Any]:
    found = urllib.parse.parse_qs(said, keep_blank_values=True)
    return {k: v[0] if len(v) == 1 else v for k, v in found.items()}


class Service:
    """``on("GET /users/.*", {...}, {...})``: what it answers one after another (the last one stays). An answer is JSON, bytes
    (a file), a pair or three of status, body and headers, or a function of the request that gives one of these."""

    def __init__(self) -> None:
        self.seen: list[Sent] = []
        self.rules: list[tuple[re.Pattern[str], list[Any]]] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def one(self) -> None:
                path, _, query = self.path.partition("?")
                sent = Sent(self.command, urllib.parse.unquote(path), _flat(query), {k.lower(): v for k, v in self.headers.items()},
                            self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                service.seen.append(sent)
                self.give(service.answer(sent))

            def give(self, said: Any) -> None:
                status, said, headers = (*said, {})[:3] if isinstance(said, tuple) else (200, said, {})
                body = said if isinstance(said, bytes) else b"" if said is None else json.dumps(said, ensure_ascii=False).encode()
                kind = "application/octet-stream" if isinstance(said, bytes) else "application/json"
                self.send_response(status)
                for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), **headers}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = one
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def on(self, line: str, *answers: Any) -> "Service":
        self.rules.insert(0, (re.compile(line), list(answers)))
        return self

    def answer(self, sent: Sent) -> Any:
        for pattern, answers in self.rules:
            if pattern.fullmatch(sent.line):
                said = answers.pop(0) if len(answers) > 1 else answers[0]
                return said(sent) if callable(said) else said
        return {}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
