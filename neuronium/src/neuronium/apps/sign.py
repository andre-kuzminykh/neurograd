"""Signing in where a key is not enough: through a browser (OAuth 2), or by the account of a service.

A sign-in through a browser is made once (``neuronium connect``): its owner allows it, and what comes back is a right to ask
for a pass whenever one is needed (``refresh``), which is kept with the other secrets of the workspace. A pass lasts an hour or
so and is kept in memory alone. Some services change that right each time it is used: then the new one is kept in its place.
An account of a service has a key of its own instead: a file that Google gives, with which it signs what it asks for.
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..connections import Connections, host_of, variable
from ..tools.base import ToolCtx, ToolError
from ..tools.http import Request, _once, words_of
from ..util import as_text, clip

if TYPE_CHECKING:  # pragma: no cover
    from . import App, Way

EARLY = 90.0  # seconds before its end a pass is no longer used
_LOCK = threading.RLock()


def access(connections: Connections, name: str, made: Mapping[str, Any], app: "App", way: "Way", values: Mapping[str, str]) -> str:
    """The pass that goes with a request."""
    said = way.oauth2 or {}
    grant = str(said.get("grant") or "refresh")
    scopes = [str(s) for s in made.get("scopes") or app.scopes]
    right = values.get("refresh") or values.get("key") or values.get("client_secret") or ""
    mark = hashlib.sha256("\n".join([name, right, *(scopes if grant != "refresh" else ())]).encode()).hexdigest()
    with _LOCK:
        had = connections.passes.get(mark)
        if had and had[1] - EARLY > time.time():
            return had[0]
        where = _address(made, said, values)
        if grant == "service":
            asked = {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                     "assertion": letter(values.get("key", ""), scopes, where, values.get("as", ""), connections.workspace.project_root)}
        elif grant == "client_credentials":
            asked = {"grant_type": grant, "scope": " ".join(scopes) or None, **_filled(said.get("more_token"), values)}
        else:
            asked = {"grant_type": "refresh_token", "refresh_token": values.get("refresh", "")}
        got = ask(connections, where, asked, said, values, name)
        token = str(got.get("access_token") or "")
        if not token:
            raise ToolError(f"{app.title[0]} gave the connection {name!r} no pass: neuronium connect {name}")
        if got.get("refresh_token") and grant == "refresh" and got["refresh_token"] != values.get("refresh"):
            connections.workspace.save_secret(variable(name, "refresh"), str(got["refresh_token"]))
        try:
            lasts = float(got.get("expires_in") or 3600)
        except (TypeError, ValueError):
            lasts = 3600.0
        connections.passes[mark] = (token, time.time() + lasts)
        return token


def _address(made: Mapping[str, Any], said: Mapping[str, Any], values: Mapping[str, str]) -> str:
    where = str(made.get("token") or said.get("token") or "")
    for k, v in values.items():
        where = where.replace("{" + k + "}", v)
    return where


def _filled(said: Any, values: Mapping[str, str]) -> dict[str, str]:
    out = {}
    for k, v in (said or {}).items():
        for name, value in values.items():
            v = str(v).replace("{" + name + "}", value)
        out[str(k)] = str(v)
    return out


def ask(connections: Connections, where: str, form: Mapping[str, Any], said: Mapping[str, Any], values: Mapping[str, str], name: str) -> dict[str, Any]:
    """One request to where passes are given out."""
    form = {k: v for k, v in form.items() if v}
    headers = {"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"}
    own = (values.get("client_id", ""), values.get("client_secret", ""))
    if said.get("grant") != "service":
        if said.get("auth") == "basic":
            headers["Authorization"] = "Basic " + base64.b64encode(":".join(urllib.parse.quote(v, safe="") for v in own).encode()).decode()
            form.setdefault("client_id", own[0])
        else:
            form.update({k: v for k, v in zip(("client_id", "client_secret"), own) if v})
    got = _once(Request("POST", where, headers, urllib.parse.urlencode(form).encode(), 60, False, True),
                ToolCtx(connections.workspace.project_root), known=True)
    data = got.data()
    if got.status >= 300 or not isinstance(data, dict):
        why = clip(words_of(data) if not isinstance(data, dict) else as_text(data.get("error_description") or data.get("error") or data), 300)
        over = isinstance(data, dict) and str(data.get("error")) in ("invalid_grant", "invalid_client", "unauthorized_client")
        raise ToolError(f"{host_of(where)} gives the connection {name!r} no pass: {why}" + (f" (sign in again: neuronium connect {name})" if over else ""))
    return data


# -- through a browser --------------------------------------------------------------------------------------------------------------
def begin(said: Mapping[str, Any], values: Mapping[str, str], scopes: list[str], back: str) -> tuple[str, str, str]:
    """The address where the owner allows it, a mark that is to come back with the answer, and what the pass is asked with."""
    state, proof = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
    query = {"response_type": "code", "client_id": values.get("client_id", ""), "redirect_uri": back,
             "scope": str(said.get("between") or " ").join([*scopes, *(said.get("scopes") or ())]), "state": state, **(said.get("more") or {})}
    if said.get("proof", True):
        query.update({"code_challenge": _text(hashlib.sha256(proof.encode()).digest()), "code_challenge_method": "S256"})
    where = _address({"token": said["authorize"]}, said, values)
    return where + ("&" if "?" in where else "?") + urllib.parse.urlencode({k: v for k, v in query.items() if v}), state, proof


def finish(connections: Connections, name: str, made: Mapping[str, Any], said: Mapping[str, Any], values: Mapping[str, str], came: str,
           state: str, proof: str, back: str) -> str:
    """The right to ask for passes, from the address that the browser came back to."""
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(came).query if "?" in came else came))
    if query.get("error"):
        raise ToolError(f"it was not allowed: {query.get('error_description') or query['error']}")
    if query.get("state", state) != state:
        raise ToolError("the answer belongs to another sign-in: begin anew")
    if not (code := query.get("code") or (came.strip() if "=" not in came else "")):
        raise ToolError("the address has no code in it: copy it whole, as it stands when the page has loaded")
    got = ask(connections, _address(made, said, values), {"grant_type": "authorization_code", "code": code, "redirect_uri": back,
                                                          **({"code_verifier": proof} if said.get("proof", True) else {})}, said, values, name)
    if not got.get("refresh_token"):
        raise ToolError("the service gave a pass and no right to ask for another: allow access that goes on when nobody is there "
                        "(offline access), or take the older allowance back and begin anew")
    return str(got["refresh_token"])


# -- an account of a service ------------------------------------------------------------------------------------------------------------
def letter(key: str, scopes: list[str], where: str, on_behalf: str = "", root: Path | None = None) -> str:
    """What an account of Google signs to get a pass (a JWT, RS256). ``key``: the file that Google gave, or what is in it."""
    try:
        text = key if key.lstrip()[:1] == "{" else (Path(root or ".") / Path(key).expanduser()).read_text(encoding="utf-8")
        account = json.loads(text)
        n, d = private_key(str(account["private_key"]))
        who = str(account["client_email"])
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ToolError(f"the key of the account cannot be read ({type(exc).__name__}): it is the JSON file that Google gives for a service "
                        "account") from None
    now = int(time.time())
    said = {"iss": who, "scope": " ".join(scopes), "aud": where, "iat": now, "exp": now + 3600, **({"sub": on_behalf} if on_behalf else {})}
    body = ".".join(_text(json.dumps(part).encode()) for part in ({"alg": "RS256", "typ": "JWT"}, said))
    return f"{body}.{_text(signed(body.encode(), n, d))}"


def _text(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def private_key(pem: str) -> tuple[int, int]:
    """The two numbers of an RSA key that signing takes, out of its PEM (PKCS#8 or PKCS#1)."""
    lines = [line.strip() for line in pem.replace("\\n", "\n").strip().splitlines() if line.strip() and "-----" not in line]
    raw = base64.b64decode("".join(lines))
    parts = _der(_der(raw)[0][1])
    if parts[1][0] == 0x30:  # the key stands in a wrapping that says what kind it is
        parts = _der(_der(parts[2][1])[0][1])
    return int.from_bytes(parts[1][1], "big"), int.from_bytes(parts[3][1], "big")


def _der(raw: bytes) -> list[tuple[int, bytes]]:
    """What stands side by side in a piece of DER: the kind of each, and its bytes."""
    out, at = [], 0
    while at < len(raw):
        kind, size, at = raw[at], raw[at + 1], at + 2
        if size & 0x80:
            many = size & 0x7F
            size, at = int.from_bytes(raw[at:at + many], "big"), at + many
        out.append((kind, raw[at:at + size]))
        at += size
    return out


_SHA256 = bytes.fromhex("3031300d060960864801650304020105000420")  # what says that a hash is SHA-256


def signed(body: bytes, n: int, d: int) -> bytes:
    """An RSA signature (PKCS#1 v1.5, SHA-256)."""
    size = (n.bit_length() + 7) // 8
    said = _SHA256 + hashlib.sha256(body).digest()
    whole = b"\x00\x01" + b"\xff" * (size - len(said) - 3) + b"\x00" + said
    return pow(int.from_bytes(whole, "big"), d, n).to_bytes(size, "big")
