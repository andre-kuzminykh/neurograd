"""The WebSocket client (NG-1320; RFC 6455) against a server on 127.0.0.1 that reads its frames strictly: the handshake,
messages of every length, fragments, pings, closes, what a server must not do, a proxy, TLS."""
from __future__ import annotations

import base64
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from websocket_server import BINARY, CLOSE, PING, PONG, TEXT, Peer, Server, exactly, frame

from neuronium.channels import websocket
from neuronium.channels.websocket import SocketError, WebSocket, connect, masked, proxy_for


@pytest.fixture
def serve():
    """``serve(talk)``: a server that does the handshake and gives ``talk`` the client; ``serve(raw=…)`` gives it the bare
    connection. Returns the address."""
    made: list[Server] = []

    def start(talk: Callable[[Peer], Any] | None = None, *, raw: Callable[[socket.socket], Any] | None = None,
              **kw: Any) -> str:
        def welcomed(sock: socket.socket) -> None:
            peer = Peer(sock)
            peer.welcome()
            assert talk is not None
            talk(peer)
        made.append(Server(raw or welcomed, **kw))
        return f"ws://127.0.0.1:{made[-1].port}/link/?ticket=secret-ticket&app_id=1"

    yield start
    for server in made:
        server.stop()


def opened(url: str, **kw: Any) -> WebSocket:
    return connect(url, proxy="", **{"timeout": 5, **kw})


def first(seen: list[Peer], masks: int = 0) -> Peer:
    """The client as the server's thread saw it, once it has seen ``masks`` frames: on a busy machine the thread may
    begin only after the client is done."""
    until = time.monotonic() + 5
    while (not seen or len(seen[0].masks) < masks) and time.monotonic() < until:
        time.sleep(0.01)
    return seen[0]


# -- the handshake -------------------------------------------------------------------------------------------------------
def test_the_handshake_asks_as_the_rfc_says(serve) -> None:
    seen: list[Peer] = []
    ws = opened(serve(lambda peer: (seen.append(peer), peer.read())))
    ws.close()
    peer = first(seen)
    assert peer.request == "GET /link/?ticket=secret-ticket&app_id=1 HTTP/1.1"
    assert re.fullmatch(r"127\.0\.0\.1:\d+", peer.headers["host"])
    assert (peer.headers["upgrade"], peer.headers["connection"]) == ("websocket", "Upgrade")
    assert len(base64.b64decode(peer.headers["sec-websocket-key"], validate=True)) == 16
    assert peer.headers["sec-websocket-version"] == "13" and "sec-websocket-extensions" not in peer.headers


@pytest.mark.parametrize("answer, why", [
    (b"HTTP/1.1 403 Forbidden\r\n\r\n", "HTTP 403"),
    (b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n", "not as a WebSocket"),
    (b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
     b"Sec-WebSocket-Accept: AAAAAAAAAAAAAAAAAAAAAAAAAAA=\r\n\r\n", "not as a WebSocket"),
    (b"SSH-2.0-OpenSSH_9.6\r\n\r\n", "not HTTP"),
    (b"HTTP/1.1 101 Switching Protocols\r\nX: " + b"x" * 40000, "not a WebSocket's"),
    (b"", "closed before an answer"),
])
def test_an_answer_that_is_no_websocket_is_refused(serve, answer: bytes, why: str) -> None:
    def talk(sock: socket.socket) -> None:
        Peer(sock)
        sock.sendall(answer)
    with pytest.raises(SocketError, match=re.escape(why)) as exc:
        opened(serve(raw=talk))
    assert "secret-ticket" not in str(exc.value)  # the address opens a connection: it is not shown


def test_nothing_that_was_not_asked_for_is_accepted(serve) -> None:
    for more in ({"Sec-WebSocket-Extensions": "permessage-deflate"}, {"Sec-WebSocket-Protocol": "chat"}):
        with pytest.raises(SocketError, match="not asked for"):
            opened(serve(raw=lambda sock, more=more: Peer(sock).welcome(**more)))


def test_a_server_that_says_nothing_is_not_waited_for_longer_than_asked(serve) -> None:
    gone = threading.Event()
    url = serve(raw=lambda sock: (Peer(sock), gone.wait(5)))
    begun = time.monotonic()
    with pytest.raises(SocketError, match="no answer in time"):
        opened(url, timeout=0.3)
    gone.set()
    assert time.monotonic() - begun < 3


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "wss://", "ws://example.com/link", "ws://10.0.0.5/link", "ws://127.0.0.1:99999/", "",
    "ws://127.0.0.1/a b", "wss://example.com/x\r\nHost: evil"])
def test_an_address_that_will_not_do_is_refused_before_anything_is_opened(url: str, monkeypatch) -> None:
    monkeypatch.setattr(websocket.socket, "create_connection", lambda *a, **kw: pytest.fail("it was opened"))
    with pytest.raises(SocketError, match="not an address|this computer only"):
        connect(url, proxy="")


# -- messages ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("size", [0, 1, 125, 126, 127, 65535, 65536, 300_000])
def test_messages_of_every_length_go_both_ways(serve, size: int) -> None:
    text = ("д" + "x" * size)[:size]

    def echo(peer: Peer) -> None:
        kind, data = peer.read()
        peer.send(kind, data)
        peer.read()
    ws = opened(serve(echo))
    ws.send(text)
    assert ws.receive(5) == text
    ws.close()


def test_every_frame_of_the_client_has_a_mask_of_its_own(serve) -> None:
    seen: list[Peer] = []

    def talk(peer: Peer) -> None:
        seen.append(peer)
        for _ in range(5):
            peer.read()
    ws = opened(serve(talk))
    for _ in range(4):
        ws.send("the same")
    ws.close()
    assert len(set(first(seen, masks=5).masks)) == 5
    assert masked(masked(b"hello there", b"\x01\x02\x03\x04"), b"\x01\x02\x03\x04") == b"hello there"
    assert masked(b"\x00\x00\x00\x00\x00", b"\x01\x02\x03\x04") == b"\x01\x02\x03\x04\x01"


def test_fragments_are_put_together_with_pings_answered_in_between(serve) -> None:
    pongs: list[tuple[int, bytes]] = []

    def talk(peer: Peer) -> None:
        whole = "Привет, Slack".encode()
        peer.send(TEXT, whole[:3], last=False)  # (cut inside a letter)
        peer.send(PING, b"are you there")
        pongs.append(peer.read())
        peer.send(0, whole[3:9], last=False)
        peer.send(PONG, b"nobody asked")
        peer.send(0, whole[9:])
        peer.send(BINARY, b"\x00\x01")  # nothing binary is spoken: left
        peer.send(TEXT, "next")
        peer.read()
    ws = opened(serve(talk))
    assert (ws.receive(5), ws.receive(5)) == ("Привет, Slack", "next")
    assert pongs == [(PONG, b"are you there")]
    ws.close()


def test_what_came_with_the_handshake_is_not_lost(serve) -> None:
    def talk(sock: socket.socket) -> None:
        peer = Peer(sock)
        send, both = sock.sendall, bytearray()
        peer.sock = type("Sock", (), {"sendall": lambda _s, data: both.extend(data)})()  # both in one packet
        peer.welcome()
        peer.send(TEXT, "hello")
        send(bytes(both))
        exactly(sock.recv, 8)
    ws = opened(serve(raw=talk))
    assert ws.receive(5) == "hello"
    ws.close()


def test_half_a_message_waits_for_its_rest(serve) -> None:
    go = threading.Event()

    def talk(peer: Peer) -> None:
        whole = frame(TEXT, "x" * 500)
        peer.sock.sendall(whole[:100])
        go.wait(5)
        peer.sock.sendall(whole[100:])
        peer.read()
    ws = opened(serve(talk))
    assert ws.receive(0.2) is None and ws.open
    go.set()
    assert ws.receive(5) == "x" * 500
    ws.close()


def test_it_knows_when_the_server_was_last_heard(serve) -> None:
    go = threading.Event()

    def talk(peer: Peer) -> None:
        kind, data = peer.read()
        go.wait(5)
        peer.send(PONG, data)
        assert kind == PING
        peer.read()
    ws = opened(serve(talk))
    before = ws.heard
    ws.ping()
    assert ws.receive(0.1) is None and ws.heard == before
    go.set()
    assert ws.receive(0.5) is None and ws.heard > before
    ws.close()


# -- the end ---------------------------------------------------------------------------------------------------------------
def test_a_goodbye_is_answered_and_told(serve) -> None:
    said: list[tuple[int, bytes]] = []

    def talk(peer: Peer) -> None:
        peer.send(TEXT, "the last word")
        peer.send(CLOSE, (1001).to_bytes(2, "big") + b"going away")
        said.append(peer.read())
    ws = opened(serve(talk))
    assert ws.receive(5) == "the last word"
    with pytest.raises(SocketError, match="going away") as exc:
        ws.receive(5)
    assert exc.value.code == 1001 and not ws.open
    for late in (lambda: ws.send("more"), lambda: ws.receive(1), ws.ping):
        with pytest.raises(SocketError, match="is closed"):
            late()
    ws.close()  # once more does nothing
    while not said:
        time.sleep(0.01)
    assert said == [(CLOSE, (1001).to_bytes(2, "big"))]


def test_a_connection_that_breaks_is_said(serve) -> None:
    ws = opened(serve(lambda peer: None))
    with pytest.raises(SocketError, match="lost") as exc:
        ws.receive(5)
    assert exc.value.code == 0 and not ws.open


@pytest.mark.parametrize("sent, code", [
    (frame(TEXT, "hi", masked=True), 1002),
    (frame(TEXT, "hi", bits=0x40), 1002),  # compressed, which nobody agreed on
    (frame(3, "hi"), 1002), (frame(11, "hi"), 1002),  # kinds there are not
    (frame(PING, "hi", last=False), 1002), (frame(PING, "x" * 126), 1002),
    (frame(0, "hi"), 1002),  # the rest of nothing
    (frame(TEXT, "a", last=False) + frame(TEXT, "b"), 1002),  # another before the first is whole
    (frame(TEXT, b"\xff\xfe"), 1007),
    (frame(TEXT, "x" * 1001), 1009), (frame(TEXT, "x" * 600, last=False) + frame(0, "x" * 600), 1009),
    (b"\x81\x7f" + (1 << 62).to_bytes(8, "big"), 1009),  # said to be four million terabytes
    (frame(CLOSE, b"\x03"), 1002), (frame(CLOSE, (1005).to_bytes(2, "big")), 1002),
    (frame(CLOSE, (999).to_bytes(2, "big")), 1002)])
def test_a_server_that_breaks_the_protocol_is_told_and_left(serve, sent: bytes, code: int) -> None:
    told: list[tuple[int, bytes]] = []

    def talk(peer: Peer) -> None:
        peer.sock.sendall(sent)
        told.append(peer.read())
    ws = opened(serve(talk), limit=1000)
    with pytest.raises(SocketError) as exc:
        ws.receive(5)
    assert exc.value.code == code and not ws.open
    while not told:
        time.sleep(0.01)
    assert told == [(CLOSE, code.to_bytes(2, "big"))]


# -- through a proxy ----------------------------------------------------------------------------------------------------------
def proxy(asked: list[Peer], status: str = "200 Connection established") -> Callable[[socket.socket], None]:
    """An HTTP proxy that knows CONNECT."""
    def talk(sock: socket.socket) -> None:
        peer = Peer(sock)
        asked.append(peer)
        peer.answer(status)
        if not status.startswith("200"):
            return
        host, port = peer.request.split()[1].rsplit(":", 1)
        with socket.create_connection((host, int(port)), 5) as there:
            back = threading.Thread(target=pump, args=(there, sock), daemon=True)
            back.start()
            pump(sock, there)
            back.join(5)
    return talk


def pump(a: socket.socket, b: socket.socket) -> None:
    try:
        while data := a.recv(65536):
            b.sendall(data)
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def port_of(url: str) -> int:
    return int(re.search(r":(\d+)/", url)[1])  # type: ignore[index]


def test_a_proxy_is_asked_for_the_way_with_its_password(serve) -> None:
    asked: list[Peer] = []

    def talk(peer: Peer) -> None:
        peer.send(TEXT, "through")
        peer.read()
    url, way = serve(talk), serve(raw=proxy(asked))
    ws = connect(url, timeout=5, proxy=f"http://ann:p%40ss@127.0.0.1:{port_of(way)}")
    assert ws.receive(5) == "through"
    ws.close()
    assert asked[0].request == f"CONNECT 127.0.0.1:{port_of(url)} HTTP/1.1"
    assert base64.b64decode(asked[0].headers["proxy-authorization"].removeprefix("Basic ")) == b"ann:p@ss"


def test_a_proxy_that_says_no_is_named_without_its_password(serve) -> None:
    asked: list[Peer] = []
    way = serve(raw=proxy(asked, "407 Proxy Authentication Required"))
    with pytest.raises(SocketError, match="did not open the way to 127.0.0.1 .HTTP 407.") as exc:
        connect("ws://127.0.0.1:9/", timeout=5, proxy=f"http://ann:pass-word@127.0.0.1:{port_of(way)}")
    assert "pass-word" not in str(exc.value)
    for other in ("https://ann:pass-word@127.0.0.1:1", "socks5://ann:pass-word@127.0.0.1:1", "http://ann:pass-word@h:x"):
        with pytest.raises(SocketError, match="has to be http") as exc:
            connect("ws://127.0.0.1:9/", timeout=5, proxy=other)
        assert "pass-word" not in str(exc.value)


def test_the_environment_names_the_proxy_and_what_goes_around_it(monkeypatch) -> None:
    for name in ("http_proxy", "https_proxy", "no_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    assert proxy_for("wss://wss-primary.slack.com/link") == ""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    assert proxy_for("wss://wss-primary.slack.com/link") == "http://proxy.example:3128"
    assert proxy_for("wss://127.0.0.1:4443/link") == "" and proxy_for("ws://example.com/") == ""


# -- TLS ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def certificate(tmp_path_factory) -> Path:
    if shutil.which("openssl") is None:
        pytest.skip("no openssl to make a certificate with")
    at = tmp_path_factory.mktemp("tls") / "both.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost", "-keyout", str(at), "-out", f"{at}.crt"],
                   check=True, capture_output=True)
    at.write_text(at.read_text() + Path(f"{at}.crt").read_text())
    return at


def test_tls_is_checked_and_works_through_a_proxy_too(serve, certificate: Path) -> None:
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certificate)

    def talk(peer: Peer) -> None:
        peer.send(TEXT, "sealed")
        peer.read()
    url = serve(talk, wrap=lambda sock: server.wrap_socket(sock, server_side=True)).replace(
        "ws://127.0.0.1", "wss://localhost")
    with pytest.raises(SocketError, match="certificate"):
        opened(url)  # nobody known vouches for it
    known, asked = ssl.create_default_context(cafile=str(certificate)), []  # type: ignore[var-annotated]
    for way in ("", f"http://127.0.0.1:{port_of(serve(raw=proxy(asked)))}"):
        ws = connect(url, timeout=5, context=known, proxy=way)
        assert ws.receive(5) == "sealed" and ws.receive(0.05) is None
        ws.close()
    assert len(asked) == 1
    with pytest.raises(SocketError, match="certificate"):  # vouched for, but as another's
        connect(url.replace("localhost", "127.0.0.1"), timeout=5, context=known, proxy="")
