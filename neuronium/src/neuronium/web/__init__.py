"""A run as a graph of operations, to look at (NG-1403).

``page`` is the page that draws it: ``graph.html`` with its ``graph.css``, ``graph.js`` (the operations, the time line, the
server) and ``files.js`` (the map of files, the tree, a file as a paper) put inside, so that it is one file and asks nothing of any other host. The server gives it without data (``GET /watch``): it then reads runs over the
API and shows them as they work. ``recording`` puts a run into it: a file that plays the run again anywhere, with no
server. ``outline`` says the same graph in lines of text: in a terminal, and where a file is shown but no script runs.

The words for what an operation is and how it goes are in ``words.json``, in English and in Russian, for all three.
"""
from __future__ import annotations

import html
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from ..opgraph import OpGraph, Reader
from ..util import clip

HERE = Path(__file__).parent
EMPTY = '<script type="application/json" id="record">null</script>'
TITLE = "<title>Graph of operations</title>"
MARKS = {"done": "✓", "failed": "✗", "running": "…", "asking": "?", "skipped": "–", "waiting": "·"}


@lru_cache(maxsize=1)
def words() -> dict[str, Any]:
    return json.loads((HERE / "words.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def page() -> str:
    """The page as a server gives it: no run in it."""
    text = (HERE / "graph.html").read_text(encoding="utf-8")
    script = (HERE / "graph.js").read_text(encoding="utf-8").strip()
    script = script.replace("/*files*/", (HERE / "files.js").read_text(encoding="utf-8").strip(), 1)
    script = script.replace("/*words*/null", json.dumps(words(), ensure_ascii=False, separators=(",", ":")), 1)
    for mark, part in (("/*style*/", (HERE / "graph.css").read_text(encoding="utf-8").strip()), ("/*script*/", script)):
        text = text.replace(mark, part, 1)
    return text


def recording(patches: list[dict[str, Any]], *, title: str = "", lang: str = "", plain: str = "",
              play: bool = True) -> str:
    """The page with a run inside (its patches: ``opgraph.Reader``). ``plain``: what it says where no script runs (a
    phone's preview of a file); ``play``: it plays the run once it is open."""
    record = json.dumps({"patches": patches, "lang": lang, "play": play}, ensure_ascii=False, separators=(",", ":"))
    # nothing of a run can close the block it is in, whatever a page of the web said to it
    text = page().replace(EMPTY, EMPTY.replace("null", record.replace("<", "\\u003c")), 1)
    if title:
        text = text.replace(TITLE, f"<title>{html.escape(title)}</title>", 1)
    return text.replace("<!--plain-->", f"<pre>{html.escape(plain)}</pre>" if plain else "", 1)


def recorded(engine: Any, run: dict[str, Any], lang: str = "", *, play: bool = True,
             hide: Callable[[str], str] | None = None) -> tuple[str, OpGraph]:
    """A run in one page that plays it again, with its outline as the text of it; and the graph itself. ``hide`` takes
    out of every text what whoever is given the page must not read."""
    def seen(value: Any) -> Any:
        if isinstance(value, str):
            return hide(value) if hide else value
        if isinstance(value, dict):
            return {k: seen(v) for k, v in value.items()}
        return [seen(v) for v in value] if isinstance(value, list) else value

    reader = Reader(engine, run.get("root_id") or run["id"])
    patches = reader.news()
    page = recording(seen(patches) if hide else patches, title=seen(clip(" ".join(str(run.get("task") or "").split()), 80)),
                     lang=lang, play=play, plain=seen("\n".join(outline(reader.graph, lang, width=160))))
    return page, reader.graph


# == the same graph in lines of text ============================================================================
class Words:
    """What a code says in a person's language ("ru", else English)."""

    def __init__(self, lang: str = "") -> None:
        self.ru = str(lang).lower().startswith("ru")

    def __call__(self, code: Any) -> str:
        pair = words()["words"].get(str(code or ""))
        return pair[1 if self.ru else 0] if pair else str(code or "")

    def many(self, n: int, what: str) -> str:
        """A number with its noun: "2 lessons"."""
        en, ru = words()["counts"][what]
        form = en[0 if n == 1 else 1]
        if self.ru:
            form = ru[0 if n % 10 == 1 and n % 100 != 11 else 1 if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else 2]
        return f"{n} {form}"

    def number(self, x: Any) -> str:
        text = f"{float(x):g}"
        return text.replace(".", ",") if self.ru else text

    def took(self, ms: float) -> str:
        seconds = ms / 1000
        if seconds >= 3600:
            return f"{int(seconds // 3600)}:{int(seconds // 60) % 60:02d}:{int(seconds % 60):02d}"
        if seconds >= 100:
            return f"{int(seconds // 60)}:{int(seconds % 60):02d}"
        text = f"{seconds:.1f}" if seconds < 10 else f"{seconds:.0f}"
        return f"{text.replace('.', ',')} с" if self.ru else f"{text} s"


def facts(graph: OpGraph, lang: str = "") -> str:
    """The graph in numbers: "7 steps · 3 sub-agents · 21 model calls · 2 rebuilds · 1:12"; where the work went by a list
    of steps, those are the steps, and what was done in them the actions."""
    say, nodes, root = Words(lang), graph.nodes.values(), graph.runs.get("r1") or {}
    listed = sum(1 for n in nodes if n.get("code") == "step" and not n.get("gone") and n.get("why") != "later")
    counted = ((listed, "step"), (sum(1 for n in nodes if n.get("op") and not n.get("gone")), "action" if listed else "step"),
               (len(graph.runs) - 1, "agent"),
               (sum(int(n.get("calls") or 0) for n in nodes), "call"),
               (sum(1 for c in graph.changes if c["kind"] != "resumed"), "rebuild"))
    took = [say.took(root["t1"] - root["t0"])] if root.get("t1") is not None else []
    return " · ".join([say.many(n, what) for n, what in counted if n > 0] + took)


def named(node: dict[str, Any], say: Words) -> tuple[str, str]:
    """What an operation is called, and the one more thing worth saying of it."""
    known = words()["words"]
    kind, code, name = str(node.get("kind") or ""), str(node.get("code") or ""), str(node.get("name") or "")
    if kind == "task":
        return say("task"), name
    if kind == "answer":
        return say("answer"), str(node.get("out") or node.get("error") or "")
    if code == "words":
        return say("c_words"), name
    if code == "step":
        why = say(node["why"]) if node.get("why") and node.get("status") == "skipped" else ""
        place = "" if node.get("gone") else f" {node.get('no')} {say('of')} {node.get('of')}"
        return say("c_step") + place, f"{name} ({why})" if why else name
    if code:
        title = say("c_method_way" if kind == "way" and code == "method" else "c_" + code)
        if code == "turn":
            return title, str(node.get("out") or "")
        if code == "recall":
            found = (node.get("lessons"), "lesson"), (node.get("cases"), "case"), (len(node.get("skills") or []), "skill")
            return title, ", ".join(say.many(int(n), what) for n, what in found if n)
        if kind == "plan" and node.get("steps"):
            return title, say.many(int(node["steps"]), "step")
        if code in ("compare", "choose"):
            return title, say(f"d_{node['decision']}") if node.get("decision") else str(node.get("why") or "")
        if kind == "way" and code != "before":
            return title, " — ".join(x for x in (name, str(node.get("why") or "")) if x)
        if kind == "check":
            return title, "; ".join(node.get("issues") or [])
        if kind == "way":
            return title, str(node.get("why") or node.get("out") or "")
        return title, say(node["why"]) if node.get("why") else name
    tool = str(node.get("does") or (name if kind == "tool" else ""))
    title, what = say("t_" + tool) if "t_" + tool in known else tool or say(kind), str(node.get("what") or "")
    if name and name != tool:
        title = f"{name} ({title})" if tool else name
    elif what:
        title = f"{title} {clip(' '.join(what.split()), 60)}"
    return title, str(node.get("out") or "")


def outline(graph: OpGraph, lang: str = "", *, width: int = 100, limit: int = 0,
            paint: Callable[[str, str], str] = lambda text, how: text) -> list[str]:
    """The graph (``opgraph.OpGraph``) in lines: each run's operations in the order they started, a sub-agent's inside
    its step, what was done for a step of the loop's list under that step, and between them each time the graph was
    rebuilt. ``limit``: at most so many lines, the first and the last of them; ``paint`` colours a line by how it goes."""
    say, known, lines = Words(lang), words()["words"], []
    inside: dict[str, list[dict[str, Any]]] = {}
    for run in graph.runs.values():
        inside.setdefault(str(run.get("in") or ""), []).append(run)

    def add(level: int, mark: str, text: str, more: str = "", tail: str = "", how: str = "") -> None:
        room = max(24, width - 2 * level - len(tail) - 3)
        text = " ".join(text.split())
        more = " ".join(more.split())
        line = clip(f"{text}: {more}" if more else text, room)
        lines.append(paint(f"{'  ' * level}{mark} {line}{'  ' + tail if tail else ''}", how))

    def tell(run: dict[str, Any], level: int) -> None:
        nodes = [n for n in graph.nodes.values() if n["run"] == run["id"]]
        last = max((n["t0"] for n in nodes if n.get("t0") is not None), default=0)
        # the steps of a list that were never begun come after the one it was at, before the check and the answer
        at = max((n["t0"] for n in nodes if (n.get("step") or n.get("code") == "step") and n.get("t0") is not None), default=0)
        items: list[tuple[float, int, Any, bool]] = [
            (n["t0"] if n.get("t0") is not None else at if n.get("code") == "step" else last + 1,
             i + len(nodes) * (n.get("t0") is None), n, True) for i, n in enumerate(nodes, 1)
            if not (n.get("gone") and n.get("t0") is None)]
        items += [(c["t"], 0, c, False) for c in graph.changes if c["run"] == run["id"]]  # before what it brought
        for _, _, item, node in sorted(items, key=lambda x: x[:2]):
            if not node:
                counted = " ".join(f"{sign}{len(item[k])}" for k, sign in (("add", "+"), ("drop", "−")) if item[k])
                why = say(item["why"]) if item["why"] in known else item["why"]
                if (item.get("stood") or 0) >= 1000:
                    why = f"{say('stood')} {say.took(item['stood'])}"
                add(level, "⟳", say("x_" + item["kind"]), why, counted, "change")
                continue
            title, more = named(item, say)
            status, deep = str(item.get("status") or "waiting"), level + bool(item.get("step"))
            if status == "failed" and item.get("error"):
                more = f"{more} ({say(item['error'])})" if item.get("code") == "step" else str(item["error"])
            elif item.get("note"):  # what went wrong in it is worth more than what it was to do
                title, more = clip(title, 40), f"{item['note']}; {more}" if more else str(item["note"])
            facts = [say(f"v_{item['verdict']}")] if item.get("verdict") else []
            facts += [say.number(item["score"])] if item.get("score") is not None else []
            took = (item["t1"] - item["t0"]) if item.get("t1") is not None and item.get("t0") is not None else 0
            facts += [say.took(took)] if took >= 50 else []
            facts += [say("gone")] if item.get("gone") else [say(status)] if status in ("asking", "running") else []
            add(deep, MARKS.get(status, "·"), title, more, " · ".join(facts), "gone" if item.get("gone") else status)
            for child in inside.get(item["id"], []):
                if item.get("items") or len(inside[item["id"]]) > 1:
                    add(deep + 1, "┄", str(child.get("task") or ""), how="run")
                tell(child, deep + 2 if item.get("items") else deep + 1)

    for run in inside.get("", [])[:1]:
        tell(run, 0)
    if limit and len(lines) > limit:
        half = limit // 2
        lines[half:len(lines) - (limit - half - 1)] = [f"… {say.many(len(lines) - limit + 1, 'step')}"]
    return lines
