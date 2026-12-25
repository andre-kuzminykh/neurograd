"""A small WebSocket client (RFC 6455) on the standard library: what Slack's Socket Mode speaks (NG-1320).

Text messages both ways: fragments put together, pings answered, a close answered, the size of a message limited, and a
server that breaks the protocol told so and left. Through the environment's HTTP proxy (CONNECT) where there is one. No
extension and no subprotocol is asked for, so none is accepted. One thread uses a connection: it sends between two reads.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import os
import re
import socket
import ssl
import time
from typing import Any, NoReturn
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies, proxy_bypass

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455, section 1.3
MORE, TEXT, BINARY, CLOSE, PING, PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA  # kinds of frames
LIMIT = 8 * 1024 * 1024  # bytes of one message, its fragments together
HEAD = 32 * 1024  # bytes of an HTTP answer before its body
SENDING = 20.0  # seconds a send may take


class SocketError(Exception):
    """The connection did not open, or it is over. ``code``: how it was closed (0: it was lost)."""

    def __init__(self, message: str, code: int = 0) -> None:
        super().__init__(message)
        self.code = code


class WebSocket:
    """An open connection. ``rest``: what came right after the handshake."""

    def __init__(self, sock: Any, rest: bytes = b"", *, limit: int = LIMIT) -> None:
        self.sock, self.limit = sock, limit
        self.buffer = bytearray(rest)
        self.kind = 0  # what the message being put together is: TEXT or BINARY; 0 when there is none
        self.parts = bytearray()
        self.heard = time.monotonic()  # when the server last sent anything at all
        self.open = True

    # -- out -----------------------------------------------------------------------------------------------------------
    def send(self, text: str) -> None:
        self._send(TEXT, text.encode("utf-8"))

    def ping(self) -> None:
        self._send(PING, b"")

    def close(self, code: int = 1000, why: str = "") -> None:
        """Says goodbye and hangs up; what the server still sends is not read."""
        if self.open:
            try:
                self._send(CLOSE, code.to_bytes(2, "big") + why.encode("utf-8")[:120])
            except SocketError:
                pass
        self._hang_up()

    def _send(self, kind: int, data: bytes) -> None:
        if not self.open:
            raise SocketError("the connection is closed")
        size, mask = len(data), os.urandom(4)  # (a client's frames are masked, each with a key of its own)
        head = bytes([0x80 | kind, 0x80 | (size if size < 126 else 126 if size < 65536 else 127)])
        if size >= 126:
            head += size.to_bytes(2 if size < 65536 else 8, "big")
        try:
            self.sock.settimeout(SENDING)
            self.sock.sendall(head + mask + masked(data, mask))
        except OSError as exc:  # half a frame may be out: nothing can follow it
            self._hang_up()
            raise SocketError(f"the connection was lost: {exc}") from None

    def _hang_up(self) -> None:
        self.open = False
        try:
            self.sock.close()
        except OSError:
            pass

    def _fail(self, code: int, why: str) -> NoReturn:
        self.close(code)
        raise SocketError(why, code)

    # -- in ------------------------------------------------------------------------------------------------------------
    def receive(self, timeout: float) -> str | None:
        """The next text message, or None when no whole one came within ``timeout`` seconds (what came of it is kept).
        Raises ``SocketError`` once the connection is over."""
        end = time.monotonic() + timeout
        while True:
            message = self._message()
            if message is not None:
                return message
            left = end - time.monotonic()
            if left <= 0:
                return None
            self._read(left)

    def _read(self, timeout: float) -> None:
        if not self.open:
            raise SocketError("the connection is closed")
        try:
            self.sock.settimeout(timeout)
            data = self.sock.recv(65536)
        except TimeoutError:
            return
        except OSError as exc:
            self._hang_up()
            raise SocketError(f"the connection was lost: {exc}") from None
        if not data:
            self._hang_up()
            raise SocketError("the connection was lost")
        self.heard = time.monotonic()
        self.buffer += data

    def _message(self) -> str | None:
        """Works through the frames that are here, up to the end of a text message."""
        while (frame := self._frame()) is not None:
            last, kind, data = frame
            if kind == PING:
                self._send(PONG, data)
            elif kind == CLOSE:
                self._closed(data)
            elif kind != PONG:
                if (kind == MORE) != bool(self.kind):
                    self._fail(1002, "the server broke the protocol: a fragment out of its place")
                self.kind = self.kind or kind
                self.parts += data
                if last:
                    whole, was = bytes(self.parts), self.kind
                    self.kind, self.parts = 0, bytearray()
                    if was == TEXT:  # (nothing binary is spoken here: such a message is left)
                        try:
                            return whole.decode("utf-8")
                        except UnicodeDecodeError:
                            self._fail(1007, "the server sent a text that is none")
        return None

    def _frame(self) -> tuple[bool, int, bytes] | None:
        """One frame off the buffer: (whether it is a message's last, its kind, its data); None while it is not all here."""
        b = self.buffer
        if len(b) < 2:
            return None
        last, kind, size, at = bool(b[0] & 0x80), b[0] & 0x0F, b[1] & 0x7F, 2
        if b[0] & 0x70 or b[1] & 0x80 or kind not in (MORE, TEXT, BINARY, CLOSE, PING, PONG) or (
                kind >= CLOSE and (not last or size > 125)):
            self._fail(1002, "the server broke the protocol: a frame there is not")
        if size > 125:
            at += 2 if size == 126 else 8
            if len(b) < at:
                return None
            size = int.from_bytes(b[2:at], "big")
        if kind < CLOSE and len(self.parts) + size > self.limit:
            self._fail(1009, "the server sent too long a message")
        if len(b) < at + size:
            return None
        data = bytes(b[at:at + size])
        del b[:at + size]
        return last, kind, data

    def _closed(self, data: bytes) -> NoReturn:
        """The server said goodbye: it is answered with the same code."""
        code = int.from_bytes(data[:2], "big") if len(data) > 1 else 1005
        if len(data) == 1 or not (1000 <= code <= 1003 or 1005 == code and not data or 1007 <= code <= 1014
                                  or 3000 <= code <= 4999):
            self._fail(1002, "the server broke the protocol: a close with no reason there is")
        try:
            self._send(CLOSE, data[:2])
        except SocketError:
            pass
        self._hang_up()
        why = " ".join(data[2:].decode("utf-8", "replace").split())
        raise SocketError(f"the server closed the connection ({code}{': ' + why if why else ''})", code)


def masked(data: bytes, mask: bytes) -> bytes:
    """``data`` with every byte turned over by the four of ``mask``, in turn."""
    size = len(data)
    key = (mask * (size // 4 + 1))[:size]
    return (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(size, "big")


# == opening one ===================================================================================================

def connect(url: str, *, timeout: float = 10.0, proxy: str | None = None, context: ssl.SSLContext | None = None,
            limit: int = LIMIT) -> WebSocket:
    """Opens ``wss://…`` (``ws://…`` only to this computer itself), within ``timeout`` seconds in all. ``proxy``: None for
    the one the environment names, "" for none. What fails is said without the address: a ticket may be in it."""
    try:
        to = urlsplit(url)
        host, port = to.hostname or "", to.port or (443 if to.scheme == "wss" else 80)
    except ValueError:
        raise SocketError("not an address of a WebSocket") from None
    if to.scheme not in ("wss", "ws") or not host or re.search(r"[\s\x00-\x1f]", url):
        raise SocketError("not an address of a WebSocket")
    if to.scheme == "ws" and not this_computer(host):
        raise SocketError("a WebSocket without TLS is for this computer only")
    end = time.monotonic() + timeout
    through = proxy_for(url) if proxy is None else proxy
    sock: Any = None
    try:
        sock = _tunnel(through, host, port, end) if through else socket.create_connection((host, port), _left(end))
        if to.scheme == "wss":
            sock.settimeout(_left(end))
            sock = (context or ssl.create_default_context()).wrap_socket(sock, server_hostname=host)
        rest = _shake_hands(sock, to, host, port, end)
    except (OSError, SocketError) as exc:
        if sock is not None:
            sock.close()
        if isinstance(exc, SocketError):
            raise
        raise SocketError(f"cannot reach {host}: {exc}") from None
    return WebSocket(sock, rest, limit=limit)


def proxy_for(url: str) -> str:
    """The proxy the environment names for an address ("" for none), as Python's own HTTP client finds it."""
    to = urlsplit(url)
    found = getproxies().get("https" if to.scheme == "wss" else "http") or ""
    return "" if not found or proxy_bypass(to.hostname or "") else found


def this_computer(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _left(end: float) -> float:
    left = end - time.monotonic()
    if left <= 0:
        raise SocketError("no answer in time")
    return left


def _tunnel(proxy: str, host: str, port: int, end: float) -> socket.socket:
    """A connection to ``host`` through an HTTP proxy (CONNECT)."""
    try:
        at = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
        name, number = at.hostname or "", at.port or 80
    except ValueError:
        name = ""
    if not name or at.scheme != "http":  # (its address may hold a password: it is not shown)
        raise SocketError("the proxy's address is not one this client can use: it has to be http://host:port")
    to = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    lines = [f"CONNECT {to} HTTP/1.1", f"Host: {to}"]
    if at.username:
        user = f"{unquote(at.username)}:{unquote(at.password or '')}"
        lines.append(f"Proxy-Authorization: Basic {base64.b64encode(user.encode()).decode()}")
    try:
        sock = socket.create_connection((name, number), _left(end))
    except OSError as exc:
        raise SocketError(f"cannot reach the proxy {name}:{number}: {exc}") from None
    try:
        sock.settimeout(_left(end))
        sock.sendall("\r\n".join([*lines, "", ""]).encode())
        status, _, rest = _answer(sock, end)
        if status != 200 or rest:
            raise SocketError(f"the proxy {name}:{number} did not open the way to {host} (HTTP {status})")
    except (OSError, SocketError):
        sock.close()
        raise
    return sock


def _shake_hands(sock: Any, to: Any, host: str, port: int, end: float) -> bytes:
    """The opening handshake (RFC 6455, section 4); what the server sent right after it."""
    key = base64.b64encode(os.urandom(16)).decode()
    name = f"[{host}]" if ":" in host else host
    if port != (443 if to.scheme == "wss" else 80):
        name += f":{port}"
    path = (to.path or "/") + (f"?{to.query}" if to.query else "")
    sock.settimeout(_left(end))
    sock.sendall("\r\n".join([f"GET {path} HTTP/1.1", f"Host: {name}", "Upgrade: websocket", "Connection: Upgrade",
                              f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13", "", ""]).encode())
    status, headers, rest = _answer(sock, end)
    if status != 101:
        raise SocketError(f"{host} did not open a WebSocket (HTTP {status})")
    want = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    if headers.get("upgrade", "").lower() != "websocket" or "upgrade" not in re.split(
            r"\s*,\s*", headers.get("connection", "").lower()) or not hmac.compare_digest(
            headers.get("sec-websocket-accept", "").encode(), want.encode()):
        raise SocketError(f"{host} answered, but not as a WebSocket")
    if headers.get("sec-websocket-extensions") or headers.get("sec-websocket-protocol"):
        raise SocketError(f"{host} wants to speak what it was not asked for")
    return rest


def _answer(sock: Any, end: float) -> tuple[int, dict[str, str], bytes]:
    """An HTTP answer up to its body: (its status, its headers by their names in lower case, what came after them)."""
    data = bytearray()
    while (cut := data.find(b"\r\n\r\n")) < 0:
        if len(data) > HEAD:
            raise SocketError("the answer is not a WebSocket's")
        sock.settimeout(_left(end))
        try:
            more = sock.recv(4096)
        except TimeoutError:
            raise SocketError("no answer in time") from None
        if not more:
            raise SocketError("the connection was closed before an answer")
        data += more
    first, *lines = bytes(data[:cut]).decode("latin-1").split("\r\n")
    status = re.match(r"HTTP/1\.[01] (\d{3})\b", first)
    if status is None:
        raise SocketError("the answer is not HTTP")
    headers: dict[str, str] = {}
    for line in lines:
        name, _, value = line.partition(":")
        name = name.strip().lower()
        headers[name] = f"{headers[name]}, {value.strip()}" if name in headers else value.strip()
    return int(status.group(1)), headers, bytes(data[cut + 4:])
