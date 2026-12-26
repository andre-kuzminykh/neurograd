"""What the messenger channels (Telegram, Slack) share: how an answer is cut into messages, how a table is told where none
can be shown, what a running task says of itself, which turns of a conversation go along. Nothing here knows a
messenger's own markup, buttons or limits.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from ..tools.base import Tool
from ..transcript import pid_alive
from ..util import clip, human  # noqa: F401 - ``human`` is used by every channel

PART = 3500  # an answer is cut into parts of at most this, before markup
MAX_PARTS = 3  # a longer answer is sent as a file
MAX_INPUT = 256 * 1024  # the longest message taken as a task
HIDDEN = "[hidden]"  # a secret's value in what a bot sends

STATUS: dict[str, dict[str, str]] = {  # what a task is doing, by the keys of ``phrase``
    "en": {
        "st_added": "Taking into account: {what}", "st_way": "Another way: {what}", "st_back": "Doing more: {what}",
        "st_thinking": "Thinking", "st_planning": "Planning the steps",
        "st_planned": "Planned {n} steps", "st_checking": "Checking the result", "st_rules": "Checking the rules",
        "st_search": "Searching the web: {what}", "st_open": "Opening {what}", "st_read": "Reading {what}",
        "st_write": "Writing {what}", "st_files": "Looking through the files", "st_shell": "Running a command: {what}",
        "st_code": "Running code", "st_memory": "Searching memory", "st_calc": "Calculating",
        "st_send": "Sending a file", "st_agent": "{what} is working on the code", "st_tool": "Using {what}",
        "st_step": "Step: {what}", "st_skill": "Using the skill «{what}»",
        "st_wait": "Waiting for your answer below", "st_plan": "Plan",
        "st_more": "… and {n} more",
        "st_compact": "Compressing the conversation",
        "st_company": "Looking in the company's documents: {what}",
    },
    "ru": {
        "st_added": "Учитываю: {what}", "st_way": "Другой способ: {what}", "st_back": "Доделываю: {what}",
        "st_thinking": "Думаю", "st_planning": "Планирую шаги",
        "st_planned": "Спланировал шагов: {n}", "st_checking": "Проверяю результат", "st_rules": "Сверяюсь с правилами",
        "st_search": "Ищу в интернете: {what}", "st_open": "Открываю {what}", "st_read": "Читаю {what}",
        "st_write": "Пишу {what}", "st_files": "Просматриваю файлы", "st_shell": "Выполняю команду: {what}",
        "st_code": "Запускаю код", "st_memory": "Ищу в памяти", "st_calc": "Считаю",
        "st_send": "Отправляю файл", "st_agent": "{what} работает над кодом", "st_tool": "Использую {what}",
        "st_step": "Шаг: {what}", "st_skill": "Применяю навык «{what}»",
        "st_wait": "Жду вашего ответа ниже", "st_plan": "План",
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
GENERIC = ("st_thinking", "st_planning", "st_checking", "st_rules", "st_wait", "st_compact")  # never listed as done
# the mark before each kind of activity in the status
ICONS = {"st_search": "🔎", "st_open": "🌐", "st_read": "📄", "st_write": "✍️", "st_files": "📁", "st_shell": "💻",
         "st_code": "🐍", "st_memory": "🧠", "st_calc": "🧮", "st_send": "📎", "st_agent": "🤖", "st_tool": "🔧",
         "st_thinking": "💭", "st_planning": "🗺", "st_checking": "🔍", "st_rules": "📋", "st_wait": "⏳",
         "st_step": "▶️", "st_compact": "🗜", "st_company": "📚", "st_skill": "🧩", "st_added": "➕",
         "st_way": "🔀", "st_back": "↩️"}
# a plan step's mark by its state: done, running, failed; one not started yet is "▫️"
STEP_MARKS = {"done": "✅", "now": "▶️", "failed": "⚠️"}
MAX_STEPS = 12  # plan steps the status lists; the rest are counted
MAX_DONE = 6  # past actions it lists, the latest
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
    if kind == "plan":
        return "st_planned", {"n": data.get("ops") or 0}
    if kind == "person.heard" and data.get("text"):  # what the person added while it ran (Engine.steer)
        return "st_added", {"what": clip(str(data["text"]), 70)}
    if kind in ("plan.sent_back", "loop.sent_back") and data.get("issues"):  # the check found the work wanting
        return "st_back", {"what": clip(str(data["issues"][0]), 100)}
    if kind == "ways.try" and data.get("change"):
        return "st_way", {"what": clip(str(data["change"]), 100)}
    if kind == "skill.selected" and data.get("skill"):
        return "st_skill", {"what": clip(str(data["skill"]), 70)}
    # a skill learned from the tool loop is one step, "procedure", that runs the loop again: its actions say more
    if kind == "op.start" and data.get("kind") not in ("code",) and not (data.get("kind") == "agent"
                                                                        and data.get("name") == "procedure"):
        return "st_step", {"what": clip(str(data.get("name") or ""), 70)}
    return None


MOVES = ("op.start", "op.end", "plan.extended", "solve.mode", "plan.revised")


def moves(event: dict[str, Any]) -> bool:
    """Whether an event moves a status on."""
    return event.get("type") in MOVES or phrase(event) is not None


class Progress:
    """What a task is doing now and what it did, by its events. A plan's steps are listed by number, each marked done,
    running or to come; without a plan, the actions taken are numbered. ``say``: a text of a key; ``hide``: what a
    person must not read, taken out."""

    def __init__(self, say: Callable[[str, dict[str, Any]], str], hide: Callable[[str], str] = str) -> None:
        self.say, self.hide = say, hide
        self.lock = threading.Lock()
        self.done: list[tuple[str, str]] = []  # (key, line) of each action taken, oldest first
        self.now: tuple[str, dict[str, Any]] = ("st_thinking", {})
        self.frame = 0
        self.started = time.monotonic()
        self.steps: list[str] = []  # the plan's steps, by their place
        self.places: dict[str, int] = {}  # a step's id → its place
        self.state: dict[int, str] = {}  # a place → "now", "done" or "failed"

    def take(self, event: dict[str, Any], top: bool) -> None:
        """An event of the task's own run (``top``), or of one under it."""
        kind, data = event.get("type"), event.get("data") or {}
        if kind == "plan" and top:  # the root's plan; a sub-agent's own plan is one of its steps
            self.plan(data.get("graph") or {})
        elif kind == "solve.mode" and top and data.get("mode") == "loop":
            self.plan({})  # a plan that found nothing goes on in the tool loop: its actions are listed now
        elif kind == "plan.extended" and top:  # the next part of a plan made in parts: research
            self.extend(data.get("steps") or [])
        elif kind == "plan.revised" and top:  # repaired after what the person added
            self.revise(data.get("dropped") or [], data.get("steps") or [])
        elif kind == "op.start" and top:
            self.step(event.get("node"), "now")
        elif kind == "op.end" and top:
            self.step(event.get("node"), "failed" if data.get("status") == "failed" else "done")
        said = phrase(event)
        if said is not None:
            self.note(*said)

    def line(self, key: str, values: dict[str, Any]) -> str:
        return self.hide(self.say(key, values)).strip().rstrip(":")

    def note(self, key: str, values: dict[str, Any]) -> None:
        with self.lock:
            if (key, values) == self.now:
                return
            if key == "st_step" and self.steps:  # the list marks the step running
                return
            if self.now[0] not in GENERIC:
                self.done.append((self.now[0], self.line(*self.now)))
            if key == "st_planned":  # a fact, not an activity; the list shows the steps themselves
                if not self.steps:
                    self.done.append((key, self.line(key, values)))
                key, values = "st_thinking", {}
            self.now = (key, values)

    def plan(self, graph: dict[str, Any]) -> None:
        """The run's plan (a ``plan`` event's graph): its steps are listed from now on; a new plan replaces it."""
        ops = [o for o in (graph or {}).get("ops") or [] if isinstance(o, dict)]
        with self.lock:
            self.steps = [self.hide(clip(" ".join(str(o.get("name") or o.get("id") or "").split()), 80))
                          for o in ops]
            self.places = {str(o.get("id")): i for i, o in enumerate(ops)}
            self.state = {}

    def extend(self, steps: list[Any]) -> None:
        """The next part of a plan made in parts (a ``plan.extended`` event's steps): listed after the earlier
        ones, numbered on from them."""
        with self.lock:
            for o in steps:
                if isinstance(o, dict) and str(o.get("id")) not in self.places:
                    self.places[str(o.get("id"))] = len(self.steps)
                    self.steps.append(self.hide(clip(" ".join(str(o.get("name") or o.get("id") or "").split()), 80)))

    def revise(self, dropped: list[Any], steps: list[Any]) -> None:
        """A plan repaired after what the person added (a ``plan.revised`` event): the steps dropped leave the
        list, the new ones follow the steps kept."""
        gone = {str(d.get("id") if isinstance(d, dict) else d) for d in dropped or []}
        with self.lock:
            kept = [(i, p) for i, p in sorted(self.places.items(), key=lambda x: x[1]) if i not in gone]
            self.steps = [self.steps[p] for _, p in kept]
            self.state = {n: self.state[p] for n, (_, p) in enumerate(kept) if p in self.state}
            self.places = {i: n for n, (i, _) in enumerate(kept)}
        self.extend(steps)

    def summary(self) -> list[str]:
        """What the task did, for the answer when it is stopped: the plan's steps done, else the actions taken."""
        with self.lock:
            if self.steps:
                return [f"✅ {p + 1}. {self.steps[p]}" for p in range(len(self.steps)) if self.state.get(p) == "done"]
            done = list(self.done)
            if self.now[0] not in GENERIC:
                done.append((self.now[0], self.line(*self.now)))
        return [f"✅ {n}. {line}" for n, (_k, line) in enumerate(done, 1)]

    def step(self, node: Any, state: str) -> None:
        """A step of the plan started (``now``) or ended (``done``, ``failed``)."""
        with self.lock:
            place = self.places.get(str(node))
            if place is not None:
                self.state[place] = state

    def render(self, bold: Callable[[str], str], italic: Callable[[str], str], escape: Callable[[str], str]) -> str:
        """The status in a messenger's own markup."""
        with self.lock:
            seconds = int(time.monotonic() - self.started)
            # the time it has been at the task, and nothing more: the lines below say what it is doing
            lines = [f"{FRAMES[self.frame % len(FRAMES)]} {bold(f'{seconds // 60}:{seconds % 60:02d}')}", ""]
            if self.steps:
                lines.append(bold(escape(self.say("st_plan", {}))))
                # a long plan (one made in parts grows) shows the steps from the first not yet done: the earlier
                # ones are one line, the later ones counted
                first, total = 0, len(self.steps)
                if total > MAX_STEPS:
                    open_ = [i for i in range(total) if self.state.get(i) not in ("done", "failed")]
                    first = max(0, min(open_[0] if open_ else total, total - MAX_STEPS))
                if first:
                    lines.append(f"✅ 1–{first}")
                for i in range(first, min(total, first + MAX_STEPS)):
                    lines.append(f"{STEP_MARKS.get(self.state.get(i, ''), '▫️')} {i + 1}. {escape(self.steps[i])}")
                if total > first + MAX_STEPS:
                    lines.append(escape(self.say("st_more", {"n": total - first - MAX_STEPS})))
                lines.append("")
            else:
                first = max(0, len(self.done) - MAX_DONE)
                for n, (_key, said) in enumerate(self.done[first:], first + 1):
                    lines.append(f"✅ {n}. {escape(said)}")
            key = self.now[0]
            lines.append(f"{ICONS.get(key, '▶️')} {italic(escape(self.line(*self.now)))}")
        return "\n".join(lines)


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
