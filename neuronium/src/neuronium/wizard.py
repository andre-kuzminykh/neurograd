"""``neuronium setup``: the agent set up by questions, one at a time, in English or Russian: a model (a service by
its key, or one on this computer), web search, voice messages and a Telegram bot, each checked by one real call as
it is chosen; ``neuronium setup slack``: a Slack app in the same way. Keys are asked without echo and go to the
workspace's ``secrets.env`` (its owner alone may read it; kept out of git), never to ``config.json``. On Linux it can
start the bot as a user service. Standard library only; every outside call goes through an injected function, so the
tests drive it with no network.
"""
from __future__ import annotations

import getpass
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .workspace import SECRETS_FILE, Workspace, read_env_file

Http = Callable[[str, "dict[str, str]"], "tuple[int, bytes]"]


@dataclass
class Preset:
    id: str
    label: dict[str, str]
    model: dict[str, Any]
    key: str = ""  # the variable its key goes in; none: no key
    where: str = ""  # where a person gets a key, or the program
    note: dict[str, str] = field(default_factory=dict)


PRESETS = [
    Preset("openai", {"en": "OpenAI", "ru": "OpenAI"}, {"provider": "openai", "api_key_env": "OPENAI_API_KEY"},
           "OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    Preset("anthropic", {"en": "Anthropic (Claude)", "ru": "Anthropic (Claude)"},
           {"provider": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"}, "ANTHROPIC_API_KEY",
           "https://console.anthropic.com/settings/keys"),
    Preset("openrouter", {"en": "OpenRouter: hundreds of models with one key",
                          "ru": "OpenRouter: сотни моделей по одному ключу"},
           {"provider": "openai-compatible", "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY"}, "OPENROUTER_API_KEY", "https://openrouter.ai/keys"),
    Preset("deepseek", {"en": "DeepSeek", "ru": "DeepSeek"},
           {"provider": "openai-compatible", "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY"},
           "DEEPSEEK_API_KEY", "https://platform.deepseek.com/api_keys"),
    Preset("gemini", {"en": "Google Gemini", "ru": "Google Gemini"},
           {"provider": "openai-compatible", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_key_env": "GEMINI_API_KEY"}, "GEMINI_API_KEY", "https://aistudio.google.com/apikey"),
    Preset("ollama", {"en": "Ollama: a model on this computer, free, no key",
                      "ru": "Ollama: модель на этом компьютере, бесплатно, без ключа"},
           {"provider": "ollama"}, "", "https://ollama.com/download",
           {"en": "Install Ollama and pull a model first (for example `ollama pull <model>`).",
            "ru": "Сначала поставьте Ollama и скачайте модель (например, `ollama pull <модель>`)."}),
    Preset("lmstudio", {"en": "LM Studio: a model on this computer", "ru": "LM Studio: модель на этом компьютере"},
           {"provider": "lmstudio"}, "", "https://lmstudio.ai",
           {"en": "Start LM Studio's local server with a model loaded.",
            "ru": "Запустите локальный сервер LM Studio с загруженной моделью."}),
    Preset("other", {"en": "Your own model server (vLLM, SGLang, llama.cpp, TGI…) or another OpenAI-compatible "
                           "service",
                     "ru": "Свой сервер с моделью (vLLM, SGLang, llama.cpp, TGI…) или другой сервис, совместимый с "
                           "OpenAI"},
           {"provider": "openai-compatible"}, "", ""),
]

T = {
    "en": {
        "hello": "Setting up the agent in {folder}.\nKeys are asked without showing them and kept in {secrets} "
                 "(only you can read it), never in the config.",
        "provider": "Which model should the agent use?", "get_key": "Get a key at {where}",
        "key": "Paste the key for {var} (Enter keeps the one saved)", "no_key": "No key: skipping this step.",
        "base_url": "The service's address (for example https://example.com/v1)",
        "key_var": "The name of the variable for its key", "listing": "Asking the service for its models…",
        "no_list": "Could not list the models ({why}). Type the model's name as the service names it.",
        "filter": "{n} models. Type part of a name to narrow the list (Enter: the first ones)",
        "pick": "Pick a number, or type a model's name", "name": "The model's name",
        "checking": "Checking the model with one small request…", "model_ok": "The model answers: {name}.",
        "model_bad": "The model did not answer: {why}", "retry": "Try again with another choice?",
        "search": "Web search, for research tasks:", "search_skip": "Skip for now",
        "searxng": "Your SearXNG server's address (its JSON format on)", "search_ok": "Web search works.",
        "search_bad": "The search did not work: {why}",
        "allow_web": "Let the agent search and read web pages without asking each time?",
        "agents_found": "Coding agents on this computer: {names}. The agent can hand them programming tasks; they "
                        "work with your own login to them (log in to each once).",
        "agent_use": "Hand code tasks to {name}?",
        "agents_time": "A task may now run up to an hour (harness.max_seconds), as a coding agent takes a while.",
        "voice": "Voice messages to text:", "voice_same": "Use the same OpenAI key",
        "voice_openai": "An OpenAI key", "voice_groq": "A Groq key (has a free plan)",
        "telegram": "Connect a Telegram bot?",
        "botfather": "In Telegram, write to @BotFather, send /newbot, pick a name, and copy the token it gives.",
        "token": "Paste the bot's token", "bot_ok": "The bot is @{name}.", "bot_bad": "Telegram refused it: {why}",
        "service": "Start the bot now and every time this computer starts?",
        "service_ok": "The bot runs as a service (logs: journalctl --user -u neuronium-{channel} -f).",
        "service_bad": "Could not start the service ({why}): run `neuronium {channel} run` yourself.",
        "pair_now": "Open @{name} in Telegram and send:  /start {code}   (within 10 minutes)",
        "pair_run": "Start the bot (`neuronium telegram run` here, or `docker compose up -d` for the container), "
                    "then send @{name}:  /start {code}   (within 10 minutes)",
        "slack_later": "Slack is set up on its own: `neuronium setup slack`.",
        "slack_app": "1. Open https://api.slack.com/apps, press «Create New App», «From a manifest», choose your workspace, "
                     "and put this in place of what is under «JSON»:",
        "slack_bot": "2. Press «Install App» (or «Install to Workspace») and copy the «Bot User OAuth Token», xoxb-…",
        "slack_own": "3. In «Basic Information», under «App-Level Tokens», make a token with the scope connections:write "
                     "and copy it, xapp-…",
        "slack_bad": "Slack did not take it: {why}", "slack_ok": "The bot is @{name} in the workspace {team}.",
        "slack_now": "Write this to @{name} in Slack, in a direct message:  {code}   (within a day)",
        "slack_run": "Start the bot (`neuronium slack run`), then write this to @{name} in Slack, in a direct message:  "
                     "{code}   (within a day)",
        "done": "Done. Settings: {config}. Change any later with `neuronium setup` again or `neuronium config set`.",
        "yes": "Y/n", "no": "y/N",
    },
    "ru": {
        "hello": "Настраиваю агента в папке {folder}.\nКлючи вводятся скрыто и хранятся в {secrets} (читать его "
                 "можете только вы), а не в настройках.",
        "provider": "Какую модель будет использовать агент?", "get_key": "Ключ можно получить здесь: {where}",
        "key": "Вставьте ключ для {var} (Enter оставит сохранённый)", "no_key": "Ключа нет: пропускаю этот шаг.",
        "base_url": "Адрес сервиса (например, https://example.com/v1)",
        "key_var": "Имя переменной для его ключа", "listing": "Спрашиваю у сервиса список моделей…",
        "no_list": "Список моделей получить не удалось ({why}). Введите имя модели, как его пишет сервис.",
        "filter": "Моделей: {n}. Введите часть имени, чтобы сузить список (Enter — первые)",
        "pick": "Выберите номер или введите имя модели", "name": "Имя модели",
        "checking": "Проверяю модель одним маленьким запросом…", "model_ok": "Модель отвечает: {name}.",
        "model_bad": "Модель не ответила: {why}", "retry": "Попробовать ещё раз с другим выбором?",
        "search": "Поиск в интернете, для исследовательских задач:", "search_skip": "Пока пропустить",
        "searxng": "Адрес вашего сервера SearXNG (с включённым форматом JSON)", "search_ok": "Поиск работает.",
        "search_bad": "Поиск не сработал: {why}",
        "allow_web": "Разрешить агенту искать и читать страницы в интернете, не спрашивая каждый раз?",
        "agents_found": "Агенты для кода на этом компьютере: {names}. Агент может отдавать им задачи по коду; они "
                        "работают под вашим входом (войдите в каждый один раз).",
        "agent_use": "Отдавать задачи по коду в {name}?",
        "agents_time": "Задача теперь может идти до часа (harness.max_seconds): агенту для кода нужно время.",
        "voice": "Голосовые сообщения в текст:", "voice_same": "Тот же ключ OpenAI",
        "voice_openai": "Ключ OpenAI", "voice_groq": "Ключ Groq (есть бесплатный тариф)",
        "telegram": "Подключить бота в Telegram?",
        "botfather": "Напишите в Telegram @BotFather, отправьте /newbot, придумайте имя и скопируйте токен.",
        "token": "Вставьте токен бота", "bot_ok": "Бот: @{name}.", "bot_bad": "Telegram не принял токен: {why}",
        "service": "Запустить бота сейчас и при каждом включении компьютера?",
        "service_ok": "Бот работает как служба (журнал: journalctl --user -u neuronium-{channel} -f).",
        "service_bad": "Не удалось запустить службу ({why}): запустите `neuronium {channel} run` сами.",
        "pair_now": "Откройте @{name} в Telegram и отправьте:  /start {code}   (в течение 10 минут)",
        "pair_run": "Запустите бота (`neuronium telegram run` здесь или `docker compose up -d` для контейнера) и "
                    "отправьте @{name}:  /start {code}   (в течение 10 минут)",
        "slack_later": "Slack настраивается отдельно: `neuronium setup slack`.",
        "slack_app": "1. Откройте https://api.slack.com/apps, нажмите «Create New App», «From a manifest», выберите своё "
                     "рабочее пространство и вставьте это вместо того, что написано под «JSON»:",
        "slack_bot": "2. Нажмите «Install App» (или «Install to Workspace») и скопируйте «Bot User OAuth Token», xoxb-…",
        "slack_own": "3. В «Basic Information», раздел «App-Level Tokens», создайте токен с правом connections:write и "
                     "скопируйте его, xapp-…",
        "slack_bad": "Slack не принял токен: {why}", "slack_ok": "Бот: @{name} в рабочем пространстве {team}.",
        "slack_now": "Напишите это @{name} в Slack, в личном сообщении:  {code}   (в течение дня)",
        "slack_run": "Запустите бота (`neuronium slack run`) и напишите это @{name} в Slack, в личном сообщении:  {code}   "
                     "(в течение дня)",
        "done": "Готово. Настройки: {config}. Изменить их можно, снова запустив `neuronium setup`, или командой "
                "`neuronium config set`.",
        "yes": "Д/н", "no": "д/Н",
    },
}


def urllib_get(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310 - the chosen service's address
            return resp.status, resp.read(5_000_000)
    except urllib.error.HTTPError as exc:
        return exc.code, b""


def base_url(model: dict[str, Any]) -> str:
    from .models.openai_compat import DEFAULT_BASE_URLS

    if model.get("provider") == "anthropic":
        return str(model.get("base_url") or "https://api.anthropic.com/v1")
    return str(model.get("base_url") or DEFAULT_BASE_URLS.get(str(model.get("provider"))) or
               DEFAULT_BASE_URLS["openai"]).rstrip("/")


def list_models(model: dict[str, Any], key: str, http: Http) -> list[str]:
    """The model names the service lists (``GET /models``), sorted; raises with a short reason."""
    headers = {"Accept": "application/json"}
    if model.get("provider") == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    status, raw = http(f"{base_url(model)}/models?limit=1000", headers)
    if status != 200:
        raise RuntimeError({401: "the key was refused", 403: "the key was refused"}.get(status, f"HTTP {status}"))
    data = json.loads(raw or b"{}")
    items = data.get("data") if isinstance(data, dict) else data
    names = sorted({str(m.get("id") or m.get("name")) for m in items or [] if isinstance(m, dict)} - {"None"})
    if not names:
        raise RuntimeError("no models listed")
    return names


def engine_check(workspace: Workspace) -> tuple[bool, str]:
    """One tiny request to the configured model (``neuronium doctor``'s call)."""
    from .engine import Engine

    e = Engine(workspace=Workspace(workspace.home, workspace.project_root))
    try:
        rows = [r for r in e.doctor(call=True) if r[0].startswith("call") or r[0] == "model"]
    finally:
        e.close()
    bad = [r for r in rows if not r[1]]
    return (not bad, (bad or rows or [("", True, "")])[0][2])


class Wizard:
    def __init__(self, workspace: Workspace, *, ask: Callable[[str], str] = input,
                 ask_secret: Callable[[str], str] = getpass.getpass, say: Callable[[str], Any] = print,
                 http: Http = urllib_get, check_model: Callable[[Workspace], tuple[bool, str]] = engine_check,
                 telegram_transport: Any = None, slack_transport: Any = None, search_transport: Any = None,
                 run: Callable[..., Any] = subprocess.run, platform: str = sys.platform,
                 executable: str = sys.executable, unit_dir: Path | None = None,
                 systemd: bool | None = None, which: Callable[[str], str | None] = shutil.which) -> None:
        self.ws = workspace
        self._ask, self._secret, self.say = ask, ask_secret, say
        self.http, self.check_model = http, check_model
        self.telegram_transport, self.slack_transport = telegram_transport, slack_transport
        self.search_transport = search_transport
        self.run_cmd, self.platform, self.executable = run, platform, executable
        self.unit_dir = unit_dir or Path.home() / ".config" / "systemd" / "user"
        self.systemd = (platform.startswith("linux") and bool(shutil.which("systemctl"))) if systemd is None \
            else systemd
        self.which = which
        self.lang = "en"

    # -- asking ---------------------------------------------------------------------------------------------------
    def t(self, key: str, **kw: Any) -> str:
        return T[self.lang][key].format(**kw)

    def ask(self, question: str, default: str = "") -> str:
        try:
            answer = self._ask(f"{question}{f' [{default}]' if default else ''}: ").strip()
        except EOFError:
            answer = ""
        return answer or default

    def choose(self, question: str, options: list[str], default: int = 1) -> int:
        """The index (from 0) of the option picked by its number."""
        self.say(question)
        for n, option in enumerate(options, 1):
            self.say(f"  {n}. {option}")
        for _ in range(5):
            answer = self.ask(">", str(default))
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return int(answer) - 1
        return default - 1

    def yes(self, question: str, default: bool = True) -> bool:
        answer = self.ask(f"{question} ({self.t('yes' if default else 'no')})").lower()
        return default if not answer else answer[0] in "yд"

    def secret(self, var: str, where: str = "") -> str:
        """A key for ``var``: asked without echo and saved; Enter keeps the one already set (and saves one set
        in the shell alone)."""
        if where:
            self.say(self.t("get_key", where=where))
        try:
            value = self._secret(f"{self.t('key', var=var)}: ").strip()
        except EOFError:
            value = ""
        kept = self.ws.secret(var)
        if value or (kept and var not in read_env_file(self.ws.home / SECRETS_FILE)):
            # one kept from the shell goes to the file too: the bot's service never sees the shell's variables
            self.ws.save_secret(var, value or kept)
        return value or kept

    # -- the steps ------------------------------------------------------------------------------------------------
    def run(self, part: str = "") -> int:
        """Everything, or one messenger (``part``: ``slack``, ``telegram``) alone."""
        self.lang = "ru" if self.choose("Language / Язык", ["English", "Русский"]) == 1 else "en"
        self.say(self.t("hello", folder=self.ws.project_root, secrets=self.ws.home / "secrets.env"))
        if not part:
            self.model_step()
            self.search_step()
            self.agents_step()
            self.voice_step()
        if part != "slack":
            self.telegram_step()
        else:
            self.slack_step()
        if not part:
            self.say(self.t("slack_later"))
        self.say(self.t("done", config=self.ws.home / "config.json"))
        return 0

    def model_step(self) -> None:
        for _ in range(3):
            preset = PRESETS[self.choose(self.t("provider"), [p.label[self.lang] for p in PRESETS])]
            model = dict(preset.model)
            if preset.note:
                self.say(preset.note[self.lang])
            key_var = preset.key
            if preset.id == "other":
                model["base_url"] = self.ask(self.t("base_url"))
                key_var = self.ask(self.t("key_var"), "OPENAI_COMPATIBLE_API_KEY")
                model["api_key_env"] = key_var
            key = self.secret(key_var, preset.where) if key_var else ""
            if key_var and not key:
                self.say(self.t("no_key"))
                continue
            model["name"] = self.pick_model(model, key)
            if not model["name"]:
                continue
            self.ws.set("model", model)
            self.say(self.t("checking"))
            ok, why = self.check_model(self.ws)
            if ok:
                self.say(self.t("model_ok", name=model["name"]))
                return
            self.say(self.t("model_bad", why=why))
            if not self.yes(self.t("retry")):
                return

    def pick_model(self, model: dict[str, Any], key: str) -> str:
        self.say(self.t("listing"))
        try:
            names = list_models(model, key, self.http)
        except Exception as exc:  # noqa: BLE001 - said in a sentence; the person types a name instead
            self.say(self.t("no_list", why=str(exc)[:200]))
            return self.ask(self.t("name"))
        shown = names
        if len(names) > 25:
            narrow = self.ask(self.t("filter", n=len(names))).lower()
            shown = [n for n in names if narrow in n.lower()] or names
        shown = shown[:25]
        for n, name in enumerate(shown, 1):
            self.say(f"  {n}. {name}")
        answer = self.ask(self.t("pick"), "1")
        return shown[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= len(shown) else answer

    def search_step(self) -> None:
        from .tools.base import ToolCtx
        from .tools.search import search_tools

        options = ["Tavily", "Brave Search", "SearXNG", self.t("search_skip")]
        picked = self.choose(self.t("search"), options, default=1)
        if picked == 3:
            return
        provider = ["tavily", "brave", "searxng"][picked]
        cfg: dict[str, Any] = {"provider": provider}
        if provider == "searxng":
            cfg["base_url"] = self.ask(self.t("searxng"), "http://localhost:8888")
        else:
            var = {"tavily": "TAVILY_API_KEY", "brave": "BRAVE_API_KEY"}[provider]
            where = {"tavily": "https://app.tavily.com", "brave": "https://api-dashboard.search.brave.com"}[provider]
            if not self.secret(var, where):
                self.say(self.t("no_key"))
                return
        try:
            [tool] = search_tools(cfg, self.ws.secret, transport=self.search_transport)
            tool.fn({"query": "weather today", "k": 1}, ToolCtx(self.ws.project_root))
        except Exception as exc:  # noqa: BLE001
            self.say(self.t("search_bad", why=str(exc)[:200]))
            return
        self.ws.set("search", {**(self.ws.config.get("search") or {}), **cfg})
        self.say(self.t("search_ok"))
        if self.yes(self.t("allow_web")):
            allow = [str(x) for x in self.ws.config["permissions"].get("allow") or []]
            self.ws.set("permissions.allow", allow + [t for t in ("web_search", "http_get") if t not in allow])

    def agents_step(self) -> None:
        """Claude Code and Codex, when installed here, as tools for code tasks (``tools/agents.py``)."""
        from .tools.agents import AGENTS

        found = {key: title for key, (_, title, program) in AGENTS.items() if self.which(program)}
        if not found:
            return
        self.say(self.t("agents_found", names=", ".join(found.values())))
        agents = dict(self.ws.config.get("agents") or {})
        for key, title in found.items():
            if self.yes(self.t("agent_use", name=title)):
                agents[key] = {**(agents.get(key) if isinstance(agents.get(key), dict) else {}),
                               "command": AGENTS[key][2]}
            else:
                agents.pop(key, None)
        self.ws.set("agents", agents)
        if agents and float(self.ws.config["harness"].get("max_seconds") or 0) < 3600:
            self.ws.set("harness.max_seconds", 3600)
            self.say(self.t("agents_time"))

    def voice_step(self) -> None:
        openai = self.ws.config["model"].get("provider") == "openai" and bool(self.ws.secret("OPENAI_API_KEY"))
        options = ([self.t("voice_same")] if openai else []) + [self.t("voice_openai"), self.t("voice_groq"),
                                                                 self.t("search_skip")]
        picked = options[self.choose(self.t("voice"), options)]
        if picked == self.t("search_skip"):
            return
        if picked == self.t("voice_groq"):
            if not self.secret("GROQ_API_KEY", "https://console.groq.com/keys"):
                return self.say(self.t("no_key"))
            self.ws.set("speech", {"provider": "groq"})
            return
        if picked == self.t("voice_openai") and not self.secret("OPENAI_API_KEY", "https://platform.openai.com/api-keys"):
            return self.say(self.t("no_key"))
        self.ws.set("speech", {"provider": "openai"})

    def telegram_step(self) -> None:
        from .channels.telegram import API, Store, TelegramApi, TelegramError, new_pairing_code

        if not self.yes(self.t("telegram")):
            return
        self.say(self.t("botfather"))
        cfg = (self.ws.config.get("channels") or {}).get("telegram") or {}
        var = str(cfg.get("token_env") or "TELEGRAM_BOT_TOKEN")
        me: dict[str, Any] = {}
        for _ in range(3):
            token = self.secret(var)
            if not token:
                return self.say(self.t("no_key"))
            try:
                me = TelegramApi(token, self.telegram_transport, base=str(cfg.get("api_url") or API)).get_me()
                break
            except TelegramError as exc:
                self.say(self.t("bot_bad", why=str(exc)[:200]))
        if not me:
            return
        name = str(me.get("username") or "")
        self.say(self.t("bot_ok", name=name))
        self.ws.set("channels.telegram.language", self.lang)
        store = Store(self.ws.home / "telegram.db")
        code = new_pairing_code(store) if not cfg.get("allow_users") else ""
        store.close()
        started = False
        if self.systemd and self.yes(self.t("service")):
            started = self.start_service("telegram")
        if code:
            self.say(self.t("pair_now" if started else "pair_run", name=name, code=code))

    def slack_step(self) -> None:
        """A Slack app from the manifest, its two tokens (each checked by one call), and a code for the first owner."""
        from .channels.slack import SlackApi, SlackError, manifest

        cfg = (self.ws.config.get("channels") or {}).get("slack") or {}
        self.say(self.t("slack_app"))
        self.say(json.dumps(manifest(), ensure_ascii=False, indent=2))
        me: dict[str, Any] = {}
        for app in (False, True):
            var = (cfg.get("app_token_env") or "SLACK_APP_TOKEN") if app else (cfg.get("token_env") or "SLACK_BOT_TOKEN")
            self.say(self.t("slack_own" if app else "slack_bot"))
            for _ in range(3):
                token = self.secret(str(var))
                if not token:
                    return self.say(self.t("no_key"))
                try:
                    api = SlackApi(token, app=app, base=str(cfg.get("api_url") or ""), transport=self.slack_transport)
                    if app:
                        api.socket()
                    else:
                        me = api.me()
                    break
                except SlackError as exc:
                    self.say(self.t("slack_bad", why=str(exc)[:300]))
            else:
                return None
        self.say(self.t("slack_ok", name=me.get("user"), team=me.get("team")))
        code = self.owner_code("slack")
        started = self.systemd and self.yes(self.t("service")) and self.start_service("slack")
        if code:
            self.say(self.t("slack_now" if started else "slack_run", name=me.get("user"), code=code))
        return None

    def owner_code(self, channel: str) -> str:
        """An invitation for the owner in a messenger where nobody is known yet ("" when somebody is)."""
        from .cli_company import first_code
        from .company import Company
        from .engine import Engine

        engine = Engine(workspace=Workspace(self.ws.home, self.ws.project_root))
        company = Company(engine)
        try:
            known = any(company.handle(p.id, channel) for p in company.everyone())
            return "" if known else first_code(company, fresh=True)
        finally:
            company.close()
            engine.close()

    def start_service(self, channel: str) -> bool:
        """The bot as a systemd user service: started now, again after a failure and at every boot."""
        unit = self.unit_dir / f"neuronium-{channel}.service"
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(
            f"[Unit]\nDescription=Neuronium in {channel.title()}\nAfter=network-online.target\nWants=network-online.target\n\n"
            f"[Service]\nWorkingDirectory={self.ws.project_root}\n"
            f"ExecStart={self.executable} -m neuronium {channel} run\nRestart=on-failure\nRestartSec=10\n"
            "Environment=PYTHONUNBUFFERED=1\n\n[Install]\nWantedBy=default.target\n", encoding="utf-8")
        try:
            for cmd in (["systemctl", "--user", "daemon-reload"],
                        ["systemctl", "--user", "enable", "--now", unit.name]):
                done = self.run_cmd(cmd, capture_output=True, text=True, timeout=60)
                if getattr(done, "returncode", 0) != 0:
                    raise RuntimeError((getattr(done, "stderr", "") or "").strip()[:200] or "failed")
        except Exception as exc:  # noqa: BLE001
            self.say(self.t("service_bad", why=str(exc), channel=channel))
            return False
        try:  # so it runs while nobody is logged in; may need rights the person lacks, and the bot runs anyway
            self.run_cmd(["loginctl", "enable-linger", os.environ.get("USER", "")], capture_output=True, text=True,
                         timeout=30)
        except Exception:  # noqa: BLE001
            pass
        self.say(self.t("service_ok", channel=channel))
        return True
