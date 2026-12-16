"""A chat with an assistant that remembers: Pygmalion's memory around a model on any OpenAI-compatible server.

Each message is answered from the assistant's context as of that moment (``Store.context``: what the assistant
knows of itself, of this user, and of the two of them), then remembered: the same model writes the exchange down as
two records in the third person, one on each side, with what the user said of themselves (``facts``) and what they
like (``preferences``); the user's own words are kept as the record's quote. A record the model writes in the first
person, or anything it writes that is not the JSON asked for, is not kept as written: the exchange is recorded
plainly instead. ``/sleep`` writes the summaries of the periods that have closed (the model writes them; a summary
it gets wrong is written by Pygmalion's extractive summarizer instead).

The memory is one SQLite file (``--db``); nothing leaves the machine but the calls to the server named by
``--base-url``. A key, when the server asks for one, is read from the environment variable named by ``--key-env``.
The user is a real person, so their persona is kept with their consent (``synthetic: false``); ``/forget`` removes
them and everything that names them.

    python examples/chat.py --base-url http://127.0.0.1:8000/v1 --model <served model> --user me --born 1990 --lang ru

Commands: ``/context`` shows what the assistant was given last, ``/facts`` what it holds true of the user now,
``/sleep`` consolidates, ``/forget`` forgets the user, ``/quit`` (or end of input) consolidates and leaves.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Callable

from pygmalion import Extractive, ModelSummarizer, Persona, Store

Messages = list[dict[str, str]]
Post = Callable[[str, dict[str, str], bytes], dict[str, Any]]
_THINK = re.compile(r"<think>.*?</think>", re.S)

SYSTEM = {
    "en": "You are {assistant}, an assistant with a long memory of {user}. Below is what you remember as of now: "
          "yourself, {user}, and the two of you. Use it where it bears on the message, without reciting it. Never "
          "claim to remember what is not in it. Answer in the language the user writes in.",
    "ru": "Вы — {assistant}, ассистент с долгой памятью о собеседнике ({user}). Ниже то, что вы помните на этот "
          "момент: о себе, о собеседнике и о вас двоих. Пользуйтесь этим, когда это относится к сообщению, но не "
          "пересказывайте. Не утверждайте, что помните то, чего здесь нет. Отвечайте на языке собеседника.",
}
INTAKE = (
    "You keep the memory of an assistant. Write down the exchange below as two short records in the third person, "
    "never with I, me, my, we, our (я, мне, мой, мы, наш), in {language}. The user is {user}; the assistant is "
    "{assistant}.\n"
    "Reply with JSON only: {{\"user\": \"what {user} said or asked, one sentence\", \"assistant\": \"what "
    "{assistant} answered or did, one sentence\", \"facts\": [{{\"topic\": \"...\", \"value\": \"...\"}}], "
    "\"preferences\": [{{\"topic\": \"...\", \"value\": \"...\"}}], \"salience\": 0.5}}\n"
    "facts: lasting things {user} said about themselves now (where they live, their work, their family, a pet), "
    "each a short topic and its current value; null as the value when they say it no longer holds. preferences: "
    "what they said they like or dislike. Empty lists when there is nothing. salience: 0.2 small talk, 0.5 an "
    "ordinary exchange, 0.8 or more a turning point in their life.\n\n"
    "{user}: {words}\n{assistant}: {reply}"
)
LANGUAGES = {"en": "English", "ru": "Russian"}


def chat_client(base_url: str, model: str, key: str = "", *, max_tokens: int = 800, timeout: float = 300.0,
                post: Post | None = None) -> Callable[[Messages], str]:
    """``messages -> text`` over an OpenAI-compatible ``/chat/completions``, at temperature 0, with the
    ``<think>`` blocks of local reasoning models dropped."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    send = post or _post(timeout)

    def complete(messages: Messages) -> str:
        body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens})
        data = send(url, headers, body.encode("utf-8"))
        return _THINK.sub("", str(data["choices"][0]["message"].get("content") or "")).strip()
    return complete


def _post(timeout: float) -> Post:
    def post(url: str, headers: dict[str, str], body: bytes) -> dict[str, Any]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    return post


class Chat:
    """One user's chat with the assistant, remembered in ``store``."""

    def __init__(self, store: Store, complete: Callable[[Messages], str], *, user: str, name: str = "",
                 born: str | None = None, assistant: str = "asst", assistant_name: str = "Assistant",
                 lang: str = "en", budget: int = 6000, history: int = 6,
                 clock: Callable[[], datetime] = datetime.now) -> None:
        self.store, self.complete, self.user, self.assistant = store, complete, user, assistant
        self.lang, self.budget, self.history, self.clock = lang, budget, history, clock
        self.turns: Messages = []  # this session's exchange: the short-term memory beside the long-term one
        self.last_context = ""
        self._last: datetime | None = None
        now = clock()
        if assistant not in store:
            store.add(Persona(id=assistant, name=assistant_name, born=now.date().isoformat(), kind="assistant"))
        if user not in store:
            if not born:
                raise ValueError(f"{user!r} is new here: give the year (or date) they were born, --born")
            store.add(Persona(id=user, name=name or user, born=born if "-" in born else f"{born}-01-01",
                              synthetic=False, consent={"by": user, "at": now.date().isoformat(),
                                                        "scope": "assistant memory"}))
        if user not in store.persona(assistant).linked().values():
            store.meet(assistant, user, at=self._now(), role_a="user", role_b="assistant")
        self.names = {assistant: store.persona(assistant).name or assistant, user: store.persona(user).name or user}

    def _now(self) -> str:
        """Now, to the second, and always after the last moment used: a record is known only after it began, so
        the next message (two in one second, say) must come later to see this one."""
        moment = self.clock().replace(microsecond=0)
        if self._last is not None and moment <= self._last:
            moment = self._last + timedelta(seconds=1)
        self._last = moment
        return moment.isoformat()

    def reply(self, words: str) -> str:
        """The assistant's answer to ``words``, from its memory as of now; the exchange is then remembered."""
        now = self._now()
        ctx = self.store.context(self.assistant, self.user, now, query=words, max_chars=self.budget, lang=self.lang)
        self.last_context = ctx["text"]
        system = SYSTEM["ru" if self.lang == "ru" else "en"].format(assistant=self.names[self.assistant],
                                                                     user=self.names[self.user])
        answer = self.complete([{"role": "system", "content": system + "\n\n" + ctx["text"]},
                                *self.turns[-2 * self.history:], {"role": "user", "content": words}])
        self.turns += [{"role": "user", "content": words}, {"role": "assistant", "content": answer}]
        self.remember(words, answer, now)
        return answer

    def remember(self, words: str, answer: str, at: str) -> dict[str, Any]:
        """The exchange as records on both sides: as the model wrote it down, or plainly if that cannot be kept."""
        you, me = self.names[self.user], self.names[self.assistant]
        asked = INTAKE.format(language=LANGUAGES.get(self.lang, "English"), user=you, assistant=me, words=words,
                              reply=answer)
        plain = {"user": f"{you} wrote to {me}", "assistant": f"{me} answered {you}", "facts": [],
                 "preferences": [], "salience": 0.5}
        try:
            written = _intake(self.complete([{"role": "user", "content": asked}]))
        except (ValueError, KeyError, IndexError, TypeError):
            written = None
        for note in ([written] if written else []) + [plain]:
            try:
                self.store.interact(self.assistant, self.user, at=at, kind="chat", text_a=note["assistant"],
                                    text_b=note["user"], quote_b=words, salience=note["salience"],
                                    facts_b=note["facts"], preferences_b=note["preferences"])
                return {**note, "kept": note is not plain}
            except ValueError:  # in the first person, or a fact that is not a topic and a value: not kept as written
                continue
        raise AssertionError("a plain record is always kept")

    def facts(self) -> dict[str, Any]:
        """What the assistant holds true of the user now."""
        return self.store.persona(self.user).facts(self._now())

    def sleep(self) -> int:
        """Write the summaries of the periods that have closed: the model's, or the extractive one's where the
        model's cannot be kept."""
        until = self._now()
        ask = ModelSummarizer(lambda p: self.complete([{"role": "user", "content": p}]))
        try:
            return len(self.store.consolidate(until, summarizer=ask, lang=self.lang))
        except ValueError:
            return len(self.store.consolidate(until, summarizer=Extractive(), lang=self.lang))


def _intake(text: str) -> dict[str, Any]:
    """The model's notes, checked for shape: two texts, facts and preferences as topic and value, a salience."""
    found = re.search(r"\{.*\}", text, re.S)
    data = json.loads(found.group(0) if found else text)
    note = {"user": " ".join(str(data["user"]).split()), "assistant": " ".join(str(data["assistant"]).split())}
    if not note["user"] or not note["assistant"]:
        raise ValueError("an empty record")
    facts: dict[str, dict[str, Any]] = {}
    for f in data.get("facts") or []:
        topic = " ".join(str(f["topic"]).split())
        if topic:
            value = None if f.get("value") is None else " ".join(str(f["value"]).split()) or None
            facts[topic.lower()] = {"topic": topic, "value": value}  # a topic said twice: the last
    prefs = [{"topic": str(p["topic"]).strip(), "value": p["value"]} for p in data.get("preferences") or []
             if str(p.get("topic") or "").strip() and "value" in p]
    salience = min(1.0, max(0.0, float(data.get("salience", 0.5))))
    return {**note, "facts": list(facts.values()), "preferences": prefs, "salience": salience}


def _lines() -> Any:
    if not sys.stdin.isatty():
        yield from sys.stdin
        return
    while True:
        try:
            yield input("> ")
        except EOFError:
            return


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True, help="the OpenAI-compatible server, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="the model's name as the server serves it")
    ap.add_argument("--key-env", default="", help="the environment variable holding the server's key, if any")
    ap.add_argument("--db", default="pygmalion-chat.db", help="the memory's file")
    ap.add_argument("--user", default="me", help="the user's id in the memory")
    ap.add_argument("--name", default="", help="the user's name as the assistant calls them")
    ap.add_argument("--born", default=None, help="the user's year (or date) of birth, the first time")
    ap.add_argument("--assistant-name", default="Assistant")
    ap.add_argument("--lang", default="en", choices=sorted(LANGUAGES))
    ap.add_argument("--budget", type=int, default=6000, help="characters of the assistant's context")
    args = ap.parse_args(argv)
    complete = chat_client(args.base_url, args.model, os.environ.get(args.key_env, "") if args.key_env else "")
    with Store(args.db) as store:
        chat = Chat(store, complete, user=args.user, name=args.name, born=args.born,
                    assistant_name=args.assistant_name, lang=args.lang, budget=args.budget)
        print("Commands: /context /facts /sleep /forget /quit", file=sys.stderr)
        for line in _lines():
            words = line.strip()
            if words in ("/quit", "/exit"):
                break
            if words == "/context":
                print(chat.last_context or "(nothing asked yet)")
            elif words == "/facts":
                print(json.dumps(chat.facts(), ensure_ascii=False, indent=1))
            elif words == "/sleep":
                print(f"{chat.sleep()} summaries written", file=sys.stderr)
            elif words == "/forget":
                print(store.forget(args.user), file=sys.stderr)
                return 0
            elif words:
                print(chat.reply(words), flush=True)
        print(f"{chat.sleep()} summaries written", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
