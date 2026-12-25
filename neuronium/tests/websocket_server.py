"""The server's side of a WebSocket for the tests, written apart from the client it checks (``channels/websocket.py``):
frames read strictly (a client's have to be masked) and written as the test wants them, wrong ones too."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import socket
import threading
from typing import Any, Callable

TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1(f"{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11".encode()).digest()).decode()


def exactly(read: Callable[[int], bytes], size: int) -> bytes:
    out = b""
    while len(out) < size:
        more = read(size - len(out))
        if not more:
            raise EOFError("the client hung up")
        out += more
    return out


def read_frame(read: Callable[[int], bytes]) -> tuple[bool, int, bytes, bytes]:
    """(whether it is the last of its message, its kind, its data, its mask)."""
    first, second = exactly(read, 2)
    assert not first & 0x70, "a client that was granted no extension used one"
    assert second & 0x80, "a client's frame has to be masked"
    size = second & 0x7F
    if size == 126:
        size = int.from_bytes(exactly(read, 2), "big")
        assert size > 125, "a length in more bytes than it needs"
    elif size == 127:
        size = int.from_bytes(exactly(read, 8), "big")
        assert size > 65535, "a length in more bytes than it needs"
    mask, data = exactly(read, 4), exactly(read, size)
    return bool(first & 0x80), first & 0x0F, bytes(c ^ mask[i % 4] for i, c in enumerate(data)), mask


def frame(kind: int, data: bytes | str = b"", *, last: bool = True, bits: int = 0, masked: bool = False) -> bytes:
    data = data.encode() if isinstance(data, str) else data
    size = len(data)
    head = bytes([(0x80 if last else 0) | bits | kind])
    head += bytes([(0x80 if masked else 0) | (size if size < 126 else 126 if size < 65536 else 127)])
    head += b"" if size < 126 else size.to_bytes(2 if size < 65536 else 8, "big")
    return head + (b"\0\0\0\0" if masked else b"") + data


class Peer:
    """One connection of a client: its request, and frames both ways."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.masks: list[bytes] = []
        data = b""
        while b"\r\n\r\n" not in data:
            data += exactly(sock.recv, 1)
        first, *lines = data.decode().rstrip("\r\n").split("\r\n")
        self.request, self.headers = first, {k.lower(): v for k, v in (line.split(": ", 1) for line in lines)}

    def welcome(self, **more: str) -> None:
        self.answer("101 Switching Protocols", Upgrade="websocket", Connection="Upgrade", **{
            "Sec-WebSocket-Accept": accept_key(self.headers["sec-websocket-key"]), **more})

    def answer(self, status: str, **headers: str) -> None:
        self.sock.sendall("\r\n".join([f"HTTP/1.1 {status}", *(f"{k}: {v}" for k, v in headers.items()), "", ""]).encode())

    def send(self, kind: int, data: bytes | str = b"", **kw: Any) -> None:
        self.sock.sendall(frame(kind, data, **kw))

    def read(self) -> tuple[int, bytes]:
        last, kind, data, mask = read_frame(self.sock.recv)
        assert last
        self.masks.append(mask)
        return kind, data


class Server:
    """Listens on 127.0.0.1 and gives each connection to ``serve``, in a thread. What a thread did not like is raised by
    ``stop``."""

    def __init__(self, serve: Callable[[socket.socket], Any], wrap: Callable[[socket.socket], socket.socket] | None = None
                 ) -> None:
        self.serve, self.wrap, self.failed = serve, wrap, []  # type: ignore[var-annotated]
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.threads = [threading.Thread(target=self._listen, daemon=True)]
        self.threads[0].start()

    def _listen(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            thread = threading.Thread(target=self._one, args=(conn,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def _one(self, conn: socket.socket) -> None:
        conn.settimeout(10)
        try:
            with contextlib.closing(self.wrap(conn) if self.wrap else conn) as sock:
                self.serve(sock)
        except (EOFError, OSError):
            pass
        except BaseException as exc:  # noqa: BLE001 - the test says it
            self.failed.append(exc)

    def stop(self) -> None:
        self.sock.close()
        for thread in self.threads[1:]:
            thread.join(10)
        if self.failed:
            raise self.failed[0]
