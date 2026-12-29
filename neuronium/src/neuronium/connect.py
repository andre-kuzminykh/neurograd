"""``neuronium connect``: a connection to a service, made by questions in the terminal (NG-1608).

What is asked is what the description of the app says (``apps``): a token, a name and a password, or a sign-in through a
browser. Secrets are typed without being shown and go into the workspace's ``secrets.env``, everything else into
``connections`` of the settings; nothing of it passes through a chat or a page. At the end the service is asked whether it
takes what it was given. A server that runs beside it sees the new connection at its next call.
"""
from __future__ import annotations

import getpass
import json
import os
import re
import sys
import threading
import urllib.parse
import webbrowser
from difflib import get_close_matches
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Mapping

from .apps import App, Field, Way, tried
from .apps.sign import begin, finish
from .connections import Connections, host_of, variable
from .tools.base import ToolCtx, ToolError
from .workspace import Workspace

PORT = 8719  # where a browser brings the answer of a service back to: some want this address said beforehand
NAME = re.compile(r"[\w-]{1,60}")
T: dict[str, dict[str, str]] = {
    "en": {
        "none": "Nothing is connected yet. To connect a service: neuronium connect NAME, for example: neuronium connect telegram",
        "ready": "ready", "lacks": "to finish: {what} is not set. Go on: neuronium connect {name}", "more": "Services there are descriptions of: {apps}",
        "other": "Any other service is connected by its address: neuronium connect a-name-of-yours",
        "how": "How to sign in to {app}?", "which": "What is it for? Several numbers with commas; Enter: all of them",
        "kept": " (Enter keeps the one there is)", "saved": "Saved: the connection {name!r}. Secrets are in {file}, which is never to be shared.",
        "open": "Open this address in a browser and allow it:", "opened": "The browser is opening this address; allow it there:",
        "paste": "When the page says it is done, press Enter here. If the browser is on another computer, the page will not load: copy its address "
                 "from the browser and paste it here",
        "done": "Done. Go back to the terminal and press Enter.", "checking": "Asking {app}…", "works": "It works{who}.", "taken": "The key was taken.",
        "not_checked": "There is nothing to check it with: it will be seen at the first request.", "fails": "{app} does not take it: {why}",
        "again": "What was typed is kept. To change it: neuronium connect {name}", "gone": "The connection {name!r} is removed, and its secrets with it.",
        "url": "Address of the service (https://api.shop.example)", "sign": "How does it know who asks?",
        "signs": "a key in the header Authorization: Bearer|a key in another header|a name and a password|a key in the address|it does not ask",
        "header": "Name of the header", "param": "Name in the address", "user": "Name", "password": "Password", "key": "Key", "needed": "This one is needed.",
        "bad_name": "a connection is called by letters, digits, - and _", "no_app": "there is no app {name!r}{near}"},
    "ru": {
        "none": "Пока ничего не подключено. Подключить сервис: neuronium connect ИМЯ, например: neuronium connect telegram",
        "ready": "готово", "lacks": "не хватает: {what}. Продолжить: neuronium connect {name}", "more": "Сервисы, для которых есть описания: {apps}",
        "other": "Любой другой сервис подключается по адресу: neuronium connect ваше-название",
        "how": "Как входить в {app}?", "which": "Для чего? Несколько номеров через запятую; Enter: для всего",
        "kept": " (Enter: оставить прежнее)", "saved": "Сохранено: подключение {name!r}. Секреты лежат в {file}, этот файл никому не передавайте.",
        "open": "Откройте этот адрес в браузере и разрешите доступ:", "opened": "В браузере открывается этот адрес; разрешите доступ:",
        "paste": "Когда страница скажет «Готово», нажмите здесь Enter. Если браузер на другом компьютере, страница не откроется: скопируйте её адрес "
                 "из браузера и вставьте сюда",
        "done": "Готово. Вернитесь в терминал и нажмите Enter.", "checking": "Спрашиваю {app}…", "works": "Работает{who}.", "taken": "Ключ принят.",
        "not_checked": "Проверить нечем: это покажет первый запрос.", "fails": "{app} не принимает: {why}",
        "again": "Введённое сохранено. Изменить: neuronium connect {name}", "gone": "Подключение {name!r} удалено вместе с его секретами.",
        "url": "Адрес сервиса (https://api.shop.example)", "sign": "Как сервис узнаёт, кто обращается?",
        "signs": "ключ в заголовке Authorization: Bearer|ключ в другом заголовке|имя и пароль|ключ в адресе|никак",
        "header": "Название заголовка", "param": "Название в адресе", "user": "Имя", "password": "Пароль", "key": "Ключ", "needed": "Это нужно указать.",
        "bad_name": "подключение называют буквами, цифрами, - и _", "no_app": "нет приложения {name!r}{near}"},
}


def language(env: Mapping[str, str]) -> str:
    """The language a terminal is set to, of the two there are."""
    said = env.get("LC_ALL") or env.get("LC_MESSAGES") or env.get("LANG") or ""
    return "ru" if said.lower().startswith("ru") else "en"


class _Back:
    """Where the browser brings the answer of a service: a page on this computer alone."""

    def __init__(self, words: str, port: int) -> None:
        self.came = ""
        back = self

        class Page(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
                if "code=" in self.path or "error=" in self.path:
                    back.came = self.path
                body = f"<!doctype html><meta charset=utf-8><title>Neuronium</title><p style='font:18px system-ui;margin:3em'>{words}".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_: Any) -> None:
                pass
        try:
            self.server: HTTPServer | None = HTTPServer(("127.0.0.1", port), Page)
        except OSError:  # somebody has the port: the address can still be pasted
            self.server = None
        else:
            threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class Connect:
    def __init__(self, workspace: Workspace, *, ask: Callable[[str], str] = input, ask_secret: Callable[[str], str] = getpass.getpass,
                 say: Callable[[str], Any] = print, lang: str = "", browser: Callable[[str], Any] | None = None, port: int = PORT) -> None:
        self.ws, self.all = workspace, Connections(workspace)
        self._ask, self._secret, self.say, self.port = ask, ask_secret, say, port
        self.lang = lang or language(workspace.env)
        shown = sys.platform in ("darwin", "win32") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        self.browser = browser or (webbrowser.open if shown else None)

    def t(self, key: str, **kw: Any) -> str:
        return T[self.lang][key].format(**kw)

    def two(self, words: tuple[str, str]) -> str:
        return words[self.lang == "ru"]

    # -- asking ----------------------------------------------------------------------------------------------------------------
    def ask(self, question: str, default: str = "", *, needed: bool = False) -> str:
        for _ in range(3):
            try:
                said = self._ask(f"{question}{f' [{default}]' if default else ''}: ").strip() or default
            except EOFError:
                said = default
            if said or not needed:
                return self._whole(said)
            self.say(self.t("needed"))
        raise ToolError(f"{question}: {self.t('needed')}")

    def _whole(self, said: str) -> str:
        """A record that was pasted goes on over many lines: they are read until it closes."""
        if said[:1] != "{":
            return said
        for _ in range(200):
            try:
                return json.dumps(json.loads(said))
            except ValueError:
                try:
                    said += "\n" + self._ask("")
                except EOFError:
                    break
        return said

    def choose(self, question: str, options: list[str]) -> int:
        self.say(question)
        for n, option in enumerate(options, 1):
            self.say(f"  {n}. {option}")
        for _ in range(5):
            said = self.ask(">", "1")
            if said.isdigit() and 1 <= int(said) <= len(options):
                return int(said) - 1
        return 0

    def secret(self, name: str, value: str, question: str, needed: bool = True) -> None:
        """A secret, typed unseen, into ``secrets.env``; Enter keeps the one there is."""
        var = variable(name, value)
        had = self.ws.secret(var)
        for _ in range(3):
            try:
                said = self._secret(f"{question}{self.t('kept') if had else ''}: ").strip()
            except EOFError:
                said = ""
            if said:
                self.ws.save_secret(var, said)
            if said or had or not needed:
                return
            self.say(self.t("needed"))
        raise ToolError(f"{question}: {self.t('needed')}")

    # -- what there is ------------------------------------------------------------------------------------------------------------
    def show(self) -> int:
        there = self.all.all()
        for name, made in sorted(there.items()):
            self.say(f"  {name:20} {str(made.get('app') or ', '.join(map(str, made.get('hosts') or ()))):28} {self.state(name)}")
        if not there:
            self.say(self.t("none"))
        names = sorted({a.family or a.name for a in self.all.apps.values() if a.ways} | {a.name for a in self.all.apps.values() if a.ways})
        self.say("\n" + self.t("more", apps=", ".join(names)))
        self.say(self.t("other"))
        return 0

    def state(self, name: str) -> str:
        try:
            lacks = self.all.missing(name)
        except ToolError as exc:
            return str(exc)
        return self.t("lacks", what=", ".join(lacks), name=name) if lacks else self.t("ready")

    # -- making one ----------------------------------------------------------------------------------------------------------------
    def make(self, name: str, *, app: str = "", how: str = "") -> int:
        """Asks what the app needs and keeps it; 0 when the service takes it."""
        if not NAME.fullmatch(name):
            raise ToolError(f"{name!r}: {self.t('bad_name')}")
        made = self.all.all().get(name, {})
        said = app or str(made.get("app") or "") or name
        house = [a for a in self.all.apps.house(said) if a.ways]
        if not house and app:
            near = get_close_matches(app, [a.name for a in self.all.apps.values()], 1)
            raise ToolError(self.t("no_app", name=app, near=f": {near[0]}?" if near else ""))
        if not house:
            return self.plain(name, made)
        chosen = self._for_what(house) if len(house) > 1 else house
        one = chosen[0]
        way = self._way(one, how or str(made.get("how") or ""), asked=bool(how))
        title = said.capitalize() if len(house) > 1 else self.two(one.title)
        self.say(f"\n{title}. {self.two(way.title)}.\n{self.two(way.help)}\n" if any(way.help) else f"\n{title}. {self.two(way.title)}.\n")
        kept: dict[str, Any] = {"app": said, **{k: made[k] for k in ("base", "token", "scopes") if k in made}}
        if way.name != next(iter(one.ways)):
            kept["how"] = way.name
        if len(house) > 1 and len(chosen) < len(house) or "scopes" in kept and len(house) > 1:
            kept["scopes"] = list(dict.fromkeys(s for a in chosen for s in a.scopes))
        values = self._values(name, way, made)
        self.ws.set(f"connections.{name}", {**kept, **({"values": values} if values else {})})
        if way.oauth2 and not way.oauth2.get("grant"):
            self._through_browser(name, one, way, kept.get("scopes") or list(dict.fromkeys(s for a in chosen for s in a.scopes)))
        self.say(self.t("saved", name=name, file=self.ws.home / "secrets.env"))
        return self.check(name, title)

    def _for_what(self, house: list[App]) -> list[App]:
        self.say(self.t("which"))
        for n, a in enumerate(house, 1):
            self.say(f"  {n}. {self.two(a.title)}: {self.two(a.about).lower()}")
        picked = {int(n) for n in re.findall(r"\d+", self.ask(">")) if 1 <= int(n) <= len(house)}
        return [a for n, a in enumerate(house, 1) if n in picked] or house

    def _way(self, app: App, how: str, asked: bool) -> Way:
        ways = list(app.ways.values())
        if how and (asked or len(ways) == 1):
            found = app.way({"how": how})
            assert found is not None
            return found
        return ways[0] if len(ways) == 1 else ways[self.choose(self.t("how", app=self.two(app.title)), [self.two(w.title) for w in ways])]

    def _values(self, name: str, way: Way, made: Mapping[str, Any]) -> dict[str, Any]:
        """The values that a way to sign in asks for: secrets are put away, the rest is given back."""
        had, kept = dict(made.get("values") or {}), {}
        for f in way.ask.values():
            question = self.two(f.title) + (f" ({self.two(f.help)})" if any(f.help) else "")
            if f.name in way.secret:
                self.secret(name, f.name, question, f.need)
                continue
            said = self._value(f, question, str(had.get(f.name) or "" if f.name in had else f.usual or ""))
            if said[:1] == "{":  # a key file that was pasted, not its path
                self.ws.save_secret(variable(name, f.name), said)
            elif said and said != str(f.usual or ""):
                kept[f.name] = said
        return kept

    def _value(self, f: Field, question: str, default: str) -> str:
        said = self.ask(question, default, needed=f.need)
        if said and f.name == "key" and said[:1] != "{" and not (self.ws.project_root / os.path.expanduser(said)).is_file():
            raise ToolError(f"{said}: there is no such file")
        return said

    def _through_browser(self, name: str, app: App, way: Way, scopes: list[str]) -> None:
        """A person allows it on a page of the service, and what comes back is kept."""
        said, values = way.oauth2 or {}, self.all.values(name, app)
        for f in way.ask.values():
            values[f.name] = values.get(f.name) or str(f.usual or "")
        back = str(said.get("back") or f"http://127.0.0.1:{self.port}/")
        url, state, proof = begin(said, values, scopes, back)
        page = _Back(self.t("done"), self.port)
        try:
            opened = False
            if self.browser is not None:
                try:
                    opened = bool(self.browser(url))
                except Exception:  # there is none after all
                    opened = False
            self.say(f"{self.t('opened' if opened else 'open')}\n\n{url}\n")
            came = self.ask(self.t("paste")) or page.came
        finally:
            page.close()
        if not came:
            raise ToolError("the browser has not brought an answer: begin anew" if self.lang == "en" else "браузер не принёс ответа: начните заново")
        right = finish(self.all, name, self.all.get(name), said, values, came, state, proof, back)
        self.ws.save_secret(variable(name, "refresh"), right)

    def plain(self, name: str, made: Mapping[str, Any]) -> int:
        """A service with no description: its address, and how it knows who asks."""
        url = self.ask(self.t("url"), next((h if "://" in h else f"https://{h}" for h in map(str, made.get("hosts") or ())), ""), needed=True)
        url = url if "://" in url else f"https://{url}"
        if not host_of(url):
            raise ToolError(f"{url!r} is no address")
        parts = urllib.parse.urlsplit(url)
        whole = f"{parts.scheme}://{host_of(url)}" + (f":{parts.port}" if parts.port else "")
        kept: dict[str, Any] = {"hosts": [host_of(url) if parts.scheme == "https" and not parts.port else whole]}
        how = self.choose(self.t("sign"), self.t("signs").split("|"))
        if how in (0, 1, 3):
            word = "Authorization" if how == 0 else self.ask(self.t("header" if how == 1 else "param"), "X-Api-Key" if how == 1 else "key", needed=True)
            self.secret(name, "key", self.t("key"))
            mark = "${" + variable(name, "key") + "}"
            kept["query" if how == 3 else "headers"] = {word: f"Bearer {mark}" if how == 0 else mark}
        elif how == 2:
            kept["basic"] = [self.ask(self.t("user"), needed=True), "${" + variable(name, "password") + "}"]
            self.secret(name, "password", self.t("password"))
        self.ws.set(f"connections.{name}", kept)
        self.say(self.t("saved", name=name, file=self.ws.home / "secrets.env"))
        self.say(self.t("not_checked"))
        return 0

    # -- whether it works, and the end of it ------------------------------------------------------------------------------------------
    def check(self, name: str, title: str = "") -> int:
        app = self.all.app_of(name)
        if app is None:
            self.all.sign(name)
            self.say(self.t("not_checked"))
            return 0
        title = title or self.two(app.title)
        self.say(self.t("checking", app=title))
        self.all.passes.clear()
        try:
            who = tried(app, self.all, name, ToolCtx(self.ws.project_root))
        except ToolError as exc:
            self.say(self.t("fails", app=title, why=exc))
            self.say(self.t("again", name=name))
            return 1
        way = app.way(self.all.get(name))
        self.say(self.t("taken") if way is not None and way.oauth2 and way.oauth2.get("grant") else
                 self.t("works", who=f": {who}" if who else "") if app.check else self.t("not_checked"))
        return 0

    def remove(self, name: str) -> int:
        app = self.all.app_of(name)
        names = {v for w in (app.ways.values() if app is not None else ()) for v in w.ask} | {"key", "password", "refresh"}
        for value in names:
            self.ws.forget_secret(variable(name, value))
        self.ws.set("connections", {k: v for k, v in self.all.all().items() if k != name})
        self.say(self.t("gone", name=name))
        return 0
