"""What the messenger channels (Telegram, Slack) share: how an answer is cut into messages, how a table is told where none
can be shown, what a running task says of itself, which turns of a conversation go along. Nothing here knows a
messenger's own markup, buttons or limits.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..tools.base import Tool
from ..tools.builtin import HIDDEN  # noqa: F401 - the channels read it here
from ..opgraph import OpGraph
from ..transcript import pid_alive
from ..util import clip, human  # noqa: F401 - ``human`` is used by every channel
from ..web import Words, named

PART = 3500  # an answer is cut into parts of at most this, before markup
MAX_PARTS = 3  # a longer answer is sent as a file
MAX_INPUT = 256 * 1024  # the longest message taken as a task

STATUS: dict[str, dict[str, str]] = {  # what a task is doing, by the keys of ``phrase``
    "en": {
        "st_added": "Taking into account: {what}", "st_thinking": "Thinking", "st_planning": "Planning the steps",
        "st_checking": "Checking the result", "st_rules": "Checking the rules",
        "st_search": "Searching the web: {what}", "st_open": "Opening {what}", "st_read": "Reading {what}",
        "st_write": "Writing {what}", "st_files": "Looking through the files", "st_shell": "Running a command: {what}",
        "st_code": "Running code", "st_memory": "Searching memory", "st_calc": "Calculating",
        "st_send": "Sending a file", "st_agent": "{what} is working on the code", "st_tool": "Using {what}",
        "st_skill": "Using the skill «{what}»",
        "st_wait": "Waiting for your answer below", "st_plan": "Plan", "st_steps": "Step {n} of {of}",
        "st_more": "… and {n} more",
        "st_compact": "Compressing the conversation",
        "st_company": "Looking in the company's documents: {what}",
    },
    "ru": {
        "st_added": "Учитываю: {what}", "st_thinking": "Думаю", "st_planning": "Планирую шаги",
        "st_checking": "Проверяю результат", "st_rules": "Сверяюсь с правилами",
        "st_search": "Ищу в интернете: {what}", "st_open": "Открываю {what}", "st_read": "Читаю {what}",
        "st_write": "Пишу {what}", "st_files": "Просматриваю файлы", "st_shell": "Выполняю команду: {what}",
        "st_code": "Запускаю код", "st_memory": "Ищу в памяти", "st_calc": "Считаю",
        "st_send": "Отправляю файл", "st_agent": "{what} работает над кодом", "st_tool": "Использую {what}",
        "st_skill": "Применяю навык «{what}»",
        "st_wait": "Жду вашего ответа ниже", "st_plan": "План", "st_steps": "Шаг {n} из {of}",
        "st_more": "… и ещё {n}",
        "st_compact": "Сжимаю разговор",
        "st_company": "Ищу в документах компании: {what}",
    },
}


# == an answer as messages ========================================================================================

_NAMED = re.compile(r"^(?:[\w.-]{1,40}: )?(?:ModelError|Declined|ContextOverflow|CallCut|ValueError): ")


def plain_error(error: Any) -> str:
    """What a failed run ended with, as a person reads it: without the step's number and the name of an error that says
    itself in words. One that nobody foresaw keeps its name: that is what a developer looks for."""
    return clip(_NAMED.sub("", f"{type(error).__name__}: {error}" if isinstance(error, Exception) else str(error or "")), 300)


def split(text: str, size: int = PART) -> list[str]:
    """``text`` in parts of at most ``size`` characters, cut between paragraphs where it can (never inside a code
    block unless one block is longer than a part), else between lines, else anywhere."""
    blocks: list[str] = []
    for i, part in enumerate(re.split(r"(```.*?```)", text, flags=re.S)):
        if i % 2:
            blocks.append(part)
        else:
            blocks.extend(b for b in re.split(r"\n{2,}", part) if b.strip())
    parts: list[str] = []
    current = ""
    for block in blocks:
        pieces = [block] if len(block) <= size else _hard(block, size)
        for piece in pieces:
            if current and len(current) + 2 + len(piece) > size:
                parts.append(current)
                current = ""
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        parts.append(current)
    return parts or [""]


def _hard(block: str, size: int) -> list[str]:
    lines, out, cur = block.split("\n"), [], ""
    for line in lines:
        while len(line) > size:
            out.append(line[:size])
            line = line[size:]
        if cur and len(cur) + 1 + len(line) > size:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


_ROW = re.compile(r"^[ \t]*\|(.*)\|[ \t]*$")
_RULE_ROW = re.compile(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$")


def _cells(line: str) -> list[str] | None:
    row = _ROW.match(line)
    return [c.strip() for c in row.group(1).split("|")] if row else None


def tables(text: str, bold: Callable[[str], str]) -> str:
    """Markdown tables as lines, for a messenger that shows none. A table of two columns: a line a row, its cells joined by " · ",
    the header bold. A wider one (a comparison): a card a row, its first cell bold and each other cell on a line
    of its own after its column's name."""
    lines = text.split("\n")
    out: list[str] = []
    n = 0
    while n < len(lines):
        head = _cells(lines[n])
        if head is None or n + 1 >= len(lines) or not _RULE_ROW.match(lines[n + 1]):
            cells = _cells(lines[n])
            out.append(" · ".join(c for c in cells if c) if cells is not None else lines[n])
            n += 1
            continue
        rows, n = [], n + 2
        while n < len(lines) and _cells(lines[n]) is not None:
            rows.append(_cells(lines[n]) or [])
            n += 1
        if len(head) <= 2:
            out.append(bold(" · ".join(c for c in head if c)))
            out += [" · ".join(c for c in row if c) for row in rows]
            continue
        for k, row in enumerate(rows):
            if k:
                out.append("")
            out.append(bold(row[0] if row else ""))
            out += [f"• {name}: {cell}" if name else f"• {cell}"
                    for name, cell in zip(head[1:], row[1:]) if cell]
    return "\n".join(out)


def safe_name(name: str) -> str:
    base = re.sub(r"[^\w.\- ]+", "_", Path(str(name)).name).strip(" .") or "file"
    return base[-120:]


# == tools, by the switch a person sees ==============================================================================

def tool_group(tool: Tool) -> str:
    """The switch a tool is under in a chat's /tools: the tools that go together are one switch (the web's, the
    files', an MCP server's), any other tool is a switch of its own (``tool:<name>``)."""
    name, source = tool.name, str(tool.source or "")
    if source.startswith("mcp:"):
        return source
    if source in ("desktop", "agent"):
        return "agents" if source == "agent" else "desktop"
    if name in ("web_search", "http_get") or name.startswith("web_"):
        return "web"
    for prefix, group in (("fs_", "files"), ("memory_", "memory"), ("records_", "records"), ("skill_", "skills")):
        if name.startswith(prefix):
            return group
    return {"shell": "exec", "python": "exec", "remember": "memory", "send_file": "send",
            "calc": "calc"}.get(name, f"tool:{name}")


# == what a task is doing, while it runs ============================================================================

FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
QUIET = ("st_thinking", "st_planning", "st_checking", "st_rules")  # what goes without saying while a step works
# the mark before each kind of activity in the status
ICONS = {"st_search": "🔎", "st_open": "🌐", "st_read": "📄", "st_write": "✍️", "st_files": "📁", "st_shell": "💻",
         "st_code": "🐍", "st_memory": "🧠", "st_calc": "🧮", "st_send": "📎", "st_agent": "🤖", "st_tool": "🔧",
         "st_thinking": "💭", "st_planning": "🗺", "st_checking": "🔍", "st_rules": "📋", "st_wait": "⏳",
         "st_compact": "🗜", "st_company": "📚", "st_skill": "🧩", "st_added": "➕"}
# a step's mark by its state; one not started yet is "▫️"
STEP_MARKS = {"done": "✅", "running": "▶️", "asking": "▶️", "failed": "⚠️", "skipped": "➖"}
INSIDE = "   ↳ "  # before what a step that works is at, and before each sub-agent in it
MAX_STEPS = 12  # plan steps the status lists; the rest are counted
MAX_DONE = 6  # past actions it lists, the latest
MAX_INSIDE = 4  # sub-agents of one step it names; of more, those at work, and how many are done
MAX_SUMMARY = 20  # lines of what a stopped task did, in its answer


def phrase(event: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """What an event says the task is doing, as a text key and its values; None for an event a person need not
    see."""
    kind, data = event.get("type"), event.get("data") or {}
    if kind == "tool.call":
        tool, args = str(data.get("tool") or ""), data.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        def arg(*names: str) -> str:
            for n in names:
                if args.get(n):
                    return clip(" ".join(str(args[n]).split()), 70)
            return ""
        if tool == "web_search":
            return "st_search", {"what": arg("query", "q")}
        if tool == "http_get":
            url = arg("url")
            return "st_open", {"what": re.sub(r"^https?://(www\.)?", "", url).split("/")[0] or url}
        if tool == "fs_read":
            return "st_read", {"what": arg("path")}
        if tool in ("fs_write", "fs_edit"):
            return "st_write", {"what": arg("path")}
        if tool in ("fs_list", "fs_grep"):
            return "st_files", {}
        if tool == "shell":
            return "st_shell", {"what": arg("command", "cmd")}
        if tool == "python":
            return "st_code", {}
        if tool.startswith(("memory_", "records_")):
            return "st_memory", {}
        if tool == "company_search":
            return "st_company", {"what": arg("query")}
        if tool == "calc":
            return "st_calc", {}
        if tool == "send_file":
            return "st_send", {}
        if tool in ("claude_code", "codex"):
            return "st_agent", {"what": "Claude Code" if tool == "claude_code" else "Codex"}
        return "st_tool", {"what": tool}
    if kind == "llm.call":
        purpose = str(data.get("purpose") or "")
        if purpose.startswith("plan"):
            return "st_planning", {}
        if purpose.startswith(("verify", "check", "critic", "ways.compose", "ways.choose")):
            return "st_checking", {}
        if purpose.startswith("guard"):
            return "st_rules", {}
        return "st_thinking", {}
    if kind == "person.heard" and data.get("text"):  # what the person added while it ran (Engine.steer)
        return "st_added", {"what": clip(str(data["text"]), 70)}
    if kind == "skill.selected" and data.get("skill"):
        return "st_skill", {"what": clip(str(data["skill"]), 70)}
    return None


def apart(texts: list[str]) -> list[str]:
    """Texts by what tells them from each other: "Find the price of apples", "… of pears" → "apples", "pears"."""
    words = [t.split() for t in texts]
    if len(set(texts)) < 2:
        return texts
    least, start, end = min(map(len, words)), 0, 0
    while start < least and len({w[start] for w in words}) == 1:
        start += 1
    while end < least - start and len({w[-1 - end] for w in words}) == 1:
        end += 1
    cut = [" ".join(w[start:len(w) - end]) for w in words]
    return cut if all(cut) else texts


class Progress:
    """What a task is doing now and what it did, in a few lines: its graph of operations (``opgraph``), the one the page
    draws. A plan's steps are listed by number, each marked done, running or to come; without a plan, those of
    the list the tool loop keeps, or, when it keeps none, the calls it makes. Under a step that works stands what it is at, or what each sub-agent in it is at, and below them why the graph
    was last rebuilt.

    ``say``: a text of a key; ``hide``: what a person must not read, taken out; ``whys``: whether a rebuild's reason is
    said (it may quote what a tool returned)."""

    def __init__(self, say: Callable[[str, dict[str, Any]], str], hide: Callable[[str], str] = str, *,
                 lang: str = "en", whys: bool = True) -> None:
        self.say, self.hide, self.words, self.whys = say, hide, Words(lang), whys
        self.lock = threading.Lock()
        self.graph = OpGraph()
        self.before: list[str] = []  # said above the rest: what was made out of a voice message
        self.now: tuple[str, dict[str, Any]] = ("st_thinking", {})  # what the task is at between its steps
        self.at: dict[str, tuple[str, dict[str, Any]]] = {}  # what a step, or a sub-agent in one, is at
        self.frame = 0
        self.started = time.monotonic()

    # -- hearing ---------------------------------------------------------------------------------------------------
    def take(self, event: dict[str, Any]) -> None:
        """The next event of the task: of its own run, or of one under it."""
        with self.lock:
            self.graph.take(event)
            said = phrase(event)
            if said is None:
                return
            run = self.graph.runs.get(self.graph.key(event.get("run_id")))
            if run is None:
                self.now = said
                return
            main, step = self._main(), self.graph.step(event.get("run_id"), event.get("node"))
            while run["id"] != main and run.get("up") and run["up"] != main:  # a sub-agent's own: said where that is
                run, step = self.graph.runs[run["up"]], None
            if run["id"] != main and run.get("up"):
                self.at[run["id"]] = said
            elif step is not None and said[0] != "st_added":
                if said[0] not in QUIET or self.at.get(step["id"], ("st_thinking",))[0] in QUIET:
                    self.at[step["id"]] = said  # (what a tool does says more than that a model works in it)
            else:
                self.now = said

    def past(self, events: Iterable[dict[str, Any]]) -> None:
        """What a run did before it was stopped, once it goes on from there."""
        for event in events:
            self.take(event)
        with self.lock:
            self.now, self.at = ("st_thinking", {}), {}

    def note(self, key: str, values: dict[str, Any]) -> None:
        """What the task is at that no event of a run says."""
        with self.lock:
            self.now = (key, values)

    # -- reading the graph -------------------------------------------------------------------------------------------
    def _main(self) -> str:
        """The run whose steps are listed: the task's own, or the one inside the only step of a skill learned from the
        tool loop ("procedure"), which works as that loop did."""
        steps = self.graph.steps("r1")
        if len(steps) == 1 and steps[0].get("name") == "procedure":
            return next((str(r["id"]) for r in self.graph.inside(steps[0]["id"])), "r1")
        return "r1"

    def _steps(self) -> tuple[str, list[dict[str, Any]]]:
        """What is listed, and over what name: the plan's steps, the ways tried, or, under no name, the calls made."""
        main = self._main()
        steps, listed = self.graph.steps(main), self.graph.listed(main)
        if listed:  # the tool loop's own list: which step it is at, or, between two, how many are done
            at = next((n["num"] for n in listed if n["status"] in ("running", "asking")),
                      sum(n["status"] == "done" for n in listed))
            return self.say("st_steps", {"n": at, "of": len(listed)}), listed
        if any("turn" in n for n in steps):  # the tool loop: its calls, and not what a person added between them
            return "", [n for n in steps if "turn" in n]
        if steps:
            return self.say("st_plan", {}), steps
        own = (n for n in self.graph.nodes.values() if n["run"] == main)
        return self.words("c_ways"), [n for n in own if n["kind"] == "way" and n.get("code") != "before"]

    def _title(self, step: dict[str, Any]) -> tuple[str, str]:
        """The mark and the words of a step: a plan's by its name, a call by what it does."""
        said = self.at.get(step["id"])
        if "turn" in step and said is not None and said[0] not in QUIET:
            return ICONS.get(said[0], "🔧"), self.line(*said)
        name = str(step.get("name") or step.get("op") or "") if "turn" not in step else named(step, self.words)[0]
        return "🤖" if step["kind"] == "agent" else "🔧", self.hide(clip(" ".join(name.split()), 80))

    def _inside(self, step: dict[str, Any], italic: Callable[[str], str], escape: Callable[[str], str]) -> list[str]:
        """What a step that works is at: each sub-agent in it, else the tool it uses."""
        lines, runs = [], self.graph.inside(step["id"])
        working = [r for r in runs if r["status"] == "running"]
        names = dict(zip((r["id"] for r in runs), apart([" ".join(str(r.get("task") or "").split()) for r in runs])))
        if len(runs) > MAX_INSIDE:
            of = max(len(runs), len(step.get("items") or []))
            lines.append(f"{INSIDE}✅ {len(runs) - len(working)}/{of}")
            runs = working[:MAX_INSIDE]
        for run in runs:
            name = self.hide(clip(names[run["id"]], 40)) if len(names) > 1 else ""
            if run["status"] == "running":
                key, values = self.at.get(run["id"], ("st_thinking", {}))
                line = self.line(key, values)
                lines.append(f"{INSIDE}{ICONS.get(key, '🔧')} {italic(escape(f'{name}: {line}' if name else line))}")
            elif name:
                lines.append(f"{INSIDE}{'✅' if run['status'] == 'ok' else '⚠️'} {escape(name)}")
        if step["kind"] == "step":  # a step of the loop's list: the calls it makes now
            for call in self._calls(step["id"]):
                icon, title = self._title(call)
                lines += [f"{INSIDE}{icon} {italic(escape(title))}", *self._inside(call, italic, escape)]
        said = self.at.get(step["id"])
        if not lines and "turn" not in step and said is not None and said[0] not in QUIET:
            lines.append(f"{INSIDE}{ICONS.get(said[0], '🔧')} {italic(escape(self.line(*said)))}")
        return lines

    def _calls(self, step: str | None) -> list[dict[str, Any]]:
        """The calls of the tool loop that go on now, of one step of its list (None: of none)."""
        return [n for n in self.graph.steps(self._main()) if n.get("step") == step and "turn" in n
                and n["status"] in ("running", "asking")]

    def line(self, key: str, values: dict[str, Any]) -> str:
        return self.hide(self.say(key, values)).strip().rstrip(":")

    def _rebuilt(self) -> str:
        """The last time the graph was rebuilt, and why."""
        main = self._main()
        last = next((c for c in reversed(self.graph.changes) if c["run"] == main and c["kind"] != "together"), None)
        if last is None:
            return ""
        why = self.hide(clip(self.words(last["why"]), 140)) if self.whys else ""
        counted = " ".join(f"{sign}{len(last[k])}" for k, sign in (("add", "+"), ("drop", "−")) if last[k])
        return f"{self.words('x_' + last['kind'])}{f': {why}' if why else ''}{f' ({counted})' if counted else ''}"

    # -- telling -----------------------------------------------------------------------------------------------------
    def summary(self) -> list[str]:
        """What the task did, for the answer when it is stopped: the steps done, by their numbers in the list."""
        with self.lock:
            return [f"✅ {n}. {self._title(step)[1]}" for n, step in enumerate(self._steps()[1], 1)
                    if step["status"] == "done"]

    def render(self, bold: Callable[[str], str], italic: Callable[[str], str], escape: Callable[[str], str]) -> str:
        """The status in a messenger's own markup."""
        with self.lock:
            seconds = int(time.monotonic() - self.started)
            # the time it has been at the task, and nothing more: the lines below say what it is doing
            lines = [f"{FRAMES[self.frame % len(FRAMES)]} {bold(f'{seconds // 60}:{seconds % 60:02d}')}", "",
                     *(escape(line) for line in self.before)]
            head, steps = self._steps()
            working = [n for n in steps if n["status"] in ("running", "asking")]
            if head and steps:
                lines += [bold(escape(head)), *self._list(steps, italic, escape), ""]
                for call in self._calls(None) if steps[0]["kind"] == "step" else []:  # after a check sent the work back
                    working.append(call)
                    icon, title = self._title(call)
                    lines += [f"{icon} {italic(escape(title))}", *self._inside(call, italic, escape)]
            else:  # the calls made: the last ones done, then those that go on
                over = [(n, step) for n, step in enumerate(steps, 1) if step["status"] in ("done", "failed")]
                for n, step in over[-MAX_DONE:]:
                    lines.append(f"{STEP_MARKS[step['status']]} {n}. {escape(self._title(step)[1])}")
                for step in working:
                    icon, title = self._title(step)
                    lines += [f"{icon} {italic(escape(title))}", *self._inside(step, italic, escape)]
            rebuilt = self._rebuilt()
            if rebuilt:
                lines += [f"🔁 {escape(rebuilt)}", *([""] if head else [])]
            waits = any(n["status"] == "asking" for n in self.graph.nodes.values())
            key, values = ("st_wait", {}) if waits else self.now
            if not working or key not in QUIET:
                lines.append(f"{ICONS.get(key, '▶️')} {italic(escape(self.line(key, values)))}")
        return "\n".join(lines).rstrip()

    def _list(self, steps: list[dict[str, Any]], italic: Callable[[str], str], escape: Callable[[str], str]) -> list[str]:
        """A plan's steps by number. Of a long one (one made in parts grows) those from the first not yet done: the
        earlier ones are one line, the later ones counted."""
        first, total, lines = 0, len(steps), []
        if total > MAX_STEPS:
            open_ = [i for i, n in enumerate(steps) if n["status"] not in ("done", "failed", "skipped")]
            first = max(0, min(open_[0] if open_ else total, total - MAX_STEPS))
        if first:
            lines.append(f"✅ 1–{first}")
        for i, step in enumerate(steps[first:first + MAX_STEPS], first + 1):
            ticks = step.get("ticks") or []
            count = f" · {sum(map(bool, ticks))}/{len(ticks)}" if ticks and step["status"] == "running" else ""
            lines.append(f"{STEP_MARKS.get(step['status'], '▫️')} {i}. {escape(self._title(step)[1])}{count}")
            if step["status"] in ("running", "asking"):
                lines += self._inside(step, italic, escape)
        if total > first + MAX_STEPS:
            lines.append(escape(self.say("st_more", {"n": total - first - MAX_STEPS})))
        return lines


# == a conversation ===================================================================================================

def window(rows: Sequence[Any], size: Callable[[Any], int], cap: int, tokens: int) -> tuple[list[Any], list[Any]]:
    """Which turns of a conversation go along, from all of them, newest first: (the latest, word for word, oldest first,
    within ``cap`` turns and about six tenths of ``tokens``; the older ones, oldest first, which go into the summary:
    only once there are four of them or a quarter of that room, so that a long conversation is not summarized again at
    every message)."""
    room = tokens * 4 * 6 // 10  # characters, at about 4 a token
    past: list[Any] = []
    used = 0
    for row in rows:
        length = size(row)
        if len(past) >= cap or (past and used + length > room):
            break
        past.append(row)
        used += length
    older = list(rows[len(past):])
    if len(older) < 4 and sum(size(r) for r in older) < room // 4:
        return list(rows[::-1]), []  # a little over the window: summarized later, with the turns after it, in one call
    return past[::-1], older[::-1]


def alive(pid: Any) -> bool:
    """Whether a process of this computer is there (where that cannot be asked, True: the lease's time decides)."""
    try:
        return pid_alive(int(pid))
    except (TypeError, ValueError, OverflowError):
        return False
