"""Texts with marks: a page taken apart by selectors, HTML as Markdown and back, XML as data and back.

What a step of a process needs to work on a page, a letter or a feed with no model and nothing but the standard library.
A page is read as browsers do: tags that were not closed, or closed in another order, do no harm.
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Any, Callable, Iterable, Iterator
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
RAW = frozenset(("script", "style", "template", "noscript"))
BLOCK = frozenset("address article aside blockquote body dd details div dl dt fieldset figcaption figure footer form h1 h2 "
                  "h3 h4 h5 h6 header hr html li main nav ol p pre section table tbody td tfoot th thead tr ul".split())
PARTS = frozenset("p h1 h2 h3 h4 h5 h6 blockquote pre table ul ol dl section article".split())  # an empty line around them
# a tag that ends the open one of these before it: <li>a<li>b
_ENDS = {"li": {"li"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"}, "tr": {"tr", "td", "th"}, "td": {"td", "th"}, "th": {"td", "th"},
         "option": {"option"}, "tbody": {"thead", "tbody", "tr", "td", "th"}, "tfoot": {"tbody", "thead", "tr", "td", "th"}}
_WALLS = {"li": {"ul", "ol"}, "tr": {"table"}, "td": {"table", "tr"}, "th": {"table", "tr"}, "dt": {"dl"}, "dd": {"dl"},
          "option": {"select"}, "tbody": {"table"}, "tfoot": {"table"}}
DEEP = 400  # tags inside tags


class Node:
    """A tag of a page, or the page (``tag`` ""), with what is in it: nodes and texts."""

    __slots__ = ("tag", "attrs", "inside", "parent")

    def __init__(self, tag: str = "", attrs: dict[str, str] | None = None, parent: "Node | None" = None) -> None:
        self.tag, self.attrs, self.parent = tag, attrs or {}, parent
        self.inside: list[Node | str] = []

    def nodes(self) -> list["Node"]:
        return [n for n in self.inside if isinstance(n, Node)]

    def walk(self) -> Iterator["Node"]:
        """Every tag inside, in the order of the page."""
        stack = self.nodes()[::-1]
        while stack:
            node = stack.pop()
            yield node
            stack += node.nodes()[::-1]

    def raw(self) -> str:
        """All the text inside, as it stands."""
        return "".join(n if isinstance(n, str) else "" if n.tag in RAW else n.raw() for n in self.inside)

    def text(self, skip: Iterable["Node"] = ()) -> str:
        """The text as it is seen: blocks on lines of their own (a paragraph apart from the next), spaces in one."""
        out: list[str | int] = []  # texts, and between them how many lines end there at the least
        left_out = set(map(id, skip))

        def told(node: Node, as_is: bool) -> None:
            for n in node.inside:
                if isinstance(n, str):
                    out.append(n if as_is else re.sub(r"\s+", " ", n))
                elif n.tag == "br":
                    out.append("\n")
                elif n.tag not in RAW and id(n) not in left_out:
                    ends = 0 if n.tag not in BLOCK or n.tag in ("td", "th") else 2 if n.tag in PARTS else 1
                    out.append(" " if n.tag in ("td", "th") else ends)
                    told(n, as_is or n.tag == "pre")
                    out.append(ends)
        told(self, self.tag == "pre")
        made, ends = [], 0
        for t in out:
            if isinstance(t, int):
                ends = max(ends, t)
            elif t.strip(" ") or not ends:
                made.append("\n" * ends + t)
                ends = 0
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in "".join(made).split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    def html(self, outer: bool = False) -> str:
        """The marks inside, written out."""
        made = "".join(html.escape(n, quote=False) if isinstance(n, str) and self.tag not in RAW else n
                       if isinstance(n, str) else n.html(True) for n in self.inside)
        if not outer:
            return made
        attrs = "".join(f' {k}="{html.escape(v)}"' for k, v in self.attrs.items())
        return f"<{self.tag}{attrs}>" + ("" if self.tag in VOID else f"{made}</{self.tag}>")

    def select(self, selector: str) -> list["Node"]:
        """The tags inside that a selector names (``div.card > a[href]``), in the order of the page."""
        chains = _selector(selector)
        return [n for n in self.walk() if any(_fits(n, chain, self) for chain in chains)] if len(chains) != 1 or not any(
            p[0] in _PLACES for p in chains[0][-1][1]) else _placed(self, chains[0])


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = self.at = Node()
        self.depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ends, walls = _ENDS.get(tag, ()), _WALLS.get(tag, ())
        node: Node | None = self.at
        while ends and node is not None and node.tag not in walls:
            if node.tag in ends and node.parent is not None:
                self._to(node.parent)
            node = node.parent
        if tag in BLOCK and self.at.tag == "p" and tag != "p" or tag == "p" and self.at.tag == "p":
            self._to(self.at.parent or self.root)
        made = Node(tag, {k: v or "" for k, v in attrs}, self.at)
        self.at.inside.append(made)
        if tag not in VOID and self.depth < DEEP:
            self.at, self.depth = made, self.depth + 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID and self.at.tag == tag and tag in ("path", "circle", "rect", "line", "use", "polygon", "g"):
            self._to(self.at.parent or self.root)  # (elsewhere "<div/>" opens a div, as in browsers)

    def handle_endtag(self, tag: str) -> None:
        node: Node | None = self.at
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self._to(node.parent)

    def _to(self, node: Node) -> None:
        while self.at is not node and self.at.parent is not None:
            self.at, self.depth = self.at.parent, self.depth - 1

    def handle_data(self, data: str) -> None:
        self.at.inside.append(data)


def page(text: str) -> Node:
    """A page, or a piece of one, taken apart."""
    reader = _Reader()
    reader.feed(text)
    reader.close()
    return reader.root


# -- selectors ---------------------------------------------------------------------------------------------------------
_PIECE = re.compile(r"""\s*(?P<comb>[>+~])\s*|(?P<space>\s+)|(?P<tag>\*|[A-Za-z][\w-]*)|\#(?P<id>[^\s.\#\[\]:>+~,()]+)|\.(?P<cls>[^\s.\#\[\]:>+~,()]+)
    |\[\s*(?P<attr>[\w:-]+)\s*(?:(?P<op>[~|^$*!]?=)\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\]\s]+))\s*(?P<case>[iI])?\s*)?\]
    |:{1,2}(?P<pseudo>[\w-]+)""", re.X)
_PLACES = ("eq", "first", "last", "lt", "gt")  # of all that were found, the one that stands there
Test = tuple[str, Any]
Chain = list[tuple[str, list[Test]]]  # (how it stands to the one before, what the tag is to be)


class SelectorError(ValueError):
    """The selector cannot be read."""


def _selector(text: str) -> list[Chain]:
    chains = []
    for one in _apart(text):
        chain: Chain = [("", [])]
        pos, one = 0, one.strip()
        while pos < len(one):
            m = _PIECE.match(one, pos)
            if m is None:
                raise SelectorError(f"the selector {text!r} cannot be read at {one[pos:pos + 12]!r}")
            pos, kind = m.end(), m.lastgroup
            if kind in ("comb", "space"):
                chain.append((m.group("comb") or " ", []))
            elif kind == "pseudo":
                name, given = m.group("pseudo").lower(), None
                if one[pos:pos + 1] == "(":
                    given, pos = _in_brackets(one, pos)
                chain[-1][1].append(_pseudo(name, given, text))
            elif m.group("attr"):
                value = next((v for v in (m.group("dq"), m.group("sq"), m.group("bare")) if v is not None), None)
                chain[-1][1].append(("attr", (m.group("attr").lower(), m.group("op"), value, bool(m.group("case")))))
            else:
                chain[-1][1].append((str(kind), m.group(str(kind))))
        if not all(tests for _, tests in chain):
            raise SelectorError(f"the selector {text!r} is not finished")
        chains.append(chain)
    return chains


def _apart(text: str) -> list[str]:
    """The selectors of a list with commas."""
    out, deep, quote, start = [], 0, "", 0
    for i, c in enumerate(text):
        if quote:
            quote = "" if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c in "([":
            deep += 1
        elif c in ")]":
            deep -= 1
        elif c == "," and not deep:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    if not all(p.strip() for p in out):
        raise SelectorError("a selector is empty" if not text.strip() else f"the selector {text!r} is not finished")
    return out


def _in_brackets(text: str, at: int) -> tuple[str, int]:
    deep, quote = 0, ""
    for i in range(at, len(text)):
        c = text[i]
        if quote:
            quote = "" if c == quote else quote
        elif c in "\"'":
            quote = c
        elif c == "(":
            deep += 1
        elif c == ")":
            deep -= 1
            if not deep:
                return text[at + 1:i], i + 1
    raise SelectorError(f"a bracket of the selector {text!r} is not closed")


def _pseudo(name: str, given: str | None, text: str) -> Test:
    if name in ("not", "is", "where", "has"):
        return name, _selector(given or "")
    if name == "contains":
        return name, (given or "").strip().strip("\"'")
    if name in ("nth-child", "nth-last-child", "nth-of-type", "nth-last-of-type"):
        return name, _nth(given or "", text)
    if name in ("eq", "lt", "gt"):
        return name, int(given or 0)
    if name in ("first-child", "last-child", "only-child", "first-of-type", "last-of-type", "empty", "root", "first", "last",
                "checked", "even", "odd"):
        return ("nth-child", (2, 1)) if name == "even" else ("nth-child", (2, 0)) if name == "odd" else (name, None)
    if name in ("text", "attr"):  # what other tools write to take a text or an attribute: the step says that itself
        return "any", None
    raise SelectorError(f"the selector {text!r} has :{name}, which is not known")


def _nth(given: str, text: str) -> tuple[int, int]:
    given = given.replace(" ", "").lower()
    if given in ("odd", "even"):
        return 2, int(given == "odd")
    m = re.fullmatch(r"([+-]?\d*)n([+-]\d+)?|([+-]?\d+)", given)
    if m is None:
        raise SelectorError(f"the selector {text!r} counts by {given!r}, which cannot be read")
    if m.group(3):
        return 0, int(m.group(3))
    step = m.group(1)
    return int(step + "1" if step in ("", "+", "-") else step), int(m.group(2) or 0)


def _fits(node: Node, chain: Chain, top: Node) -> bool:
    how, tests = chain[-1]
    if node.parent is None or not all(_is(node, t) for t in tests):
        return False
    if len(chain) == 1:
        return True
    rest = chain[:-1]
    if how == ">":
        return node.parent is not top and _fits(node.parent, rest, top)
    if how in ("+", "~"):
        before = _before(node)
        return any(_fits(n, rest, top) for n in (before[-1:] if how == "+" else before))
    up = node.parent
    while up is not None and up is not top:
        if _fits(up, rest, top):
            return True
        up = up.parent
    return False


def _before(node: Node) -> list[Node]:
    found = []
    for n in node.parent.nodes() if node.parent else ():
        if n is node:
            break
        found.append(n)
    return found


def _is(node: Node, test: Test) -> bool:
    kind, want = test
    if kind == "tag":
        return want == "*" or node.tag == want.lower()
    if kind == "id":
        return node.attrs.get("id") == want
    if kind == "cls":
        return want in node.attrs.get("class", "").split()
    if kind == "attr":
        return _attr(node, *want)
    if kind in ("not", "is", "where"):
        return any(_fits(node, c, _top(node)) for c in want) != (kind == "not")
    if kind == "has":
        return any(_fits(n, c, node) for n in node.walk() for c in want)
    if kind == "contains":
        return want in node.raw()
    if kind == "empty":
        return not node.nodes() and not node.raw()
    if kind == "root":
        return node.tag == "html"
    if kind == "checked":
        return "checked" in node.attrs or "selected" in node.attrs
    if kind in ("any", *_PLACES):
        return True
    line = [n for n in (node.parent.nodes() if node.parent else [node]) if "type" not in kind or n.tag == node.tag]
    at = next(i for i, n in enumerate(line) if n is node)
    if kind.startswith("only"):
        return len(line) == 1
    if kind.startswith("first"):
        return at == 0
    if kind.startswith("last"):
        return at == len(line) - 1
    step, begin = want
    place = len(line) - at if "last" in kind else at + 1
    return place == begin if step == 0 else (place - begin) % step == 0 and (place - begin) // step >= 0


def _attr(node: Node, name: str, op: str | None, want: str | None, either_case: bool) -> bool:
    have = node.attrs.get(name)
    if op == "!=":
        return have != want
    if have is None:
        return False
    if op is None:
        return True
    have, want = (have.lower(), str(want).lower()) if either_case else (have, str(want))
    return {"=": have == want, "~=": want in have.split(), "|=": have == want or have.startswith(want + "-"),
            "^=": bool(want) and have.startswith(want), "$=": bool(want) and have.endswith(want),
            "*=": bool(want) and want in have}[op]


def _top(node: Node) -> Node:
    while node.parent is not None:
        node = node.parent
    return node


def _placed(top: Node, chain: Chain) -> list[Node]:
    found = [n for n in top.walk() if _fits(n, chain, top)]
    for name, want in chain[-1][1]:
        if name in _PLACES:
            found = {"first": found[:1], "last": found[-1:], "eq": found[want:want + 1 or None] if want is not None else found,
                     "lt": found[:want], "gt": found[(want or 0) + 1:]}[name]
    return found


# -- HTML as Markdown --------------------------------------------------------------------------------------------------
def to_markdown(text: str, without: Iterable[str] = ()) -> str:
    """A page as Markdown, for a model or a person to read; ``without``: tags that are left out with what is in them."""
    top, skip = page(text), {t.strip().lower() for t in without}
    body = next((n for n in top.walk() if n.tag == "body"), top)
    made = "".join(_marked(n, skip, 0) if isinstance(n, Node) else re.sub(r"\s+", " ", n) for n in body.inside)
    lines = [line.rstrip() if not line.endswith("  ") else line for line in made.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _marked(node: Node, skip: set[str], deep: int) -> str:
    tag = node.tag
    if tag in RAW or tag in skip or tag in ("head", "svg", "iframe") or deep > DEEP:
        return ""
    if tag == "pre":
        lang = next((m.group(1) for n in [node, *node.walk()] if (m := re.search(r"lang(?:uage)?-([\w+-]+)",
                                                                              n.attrs.get("class", "")))), "")
        return f"\n\n```{lang}\n{node.raw().strip(chr(10))}\n```\n\n"
    if tag in ("ul", "ol"):
        return _list(node, skip, deep)
    if tag == "table":
        return _table(node, skip, deep)
    inner = "".join(_marked(n, skip, deep + 1) if isinstance(n, Node) else re.sub(r"\s+", " ", n) for n in node.inside)
    if re.fullmatch(r"h[1-6]", tag):
        said = re.sub(r"\s+", " ", inner).strip()
        return f"\n\n{'#' * int(tag[1])} {said}\n\n" if said else ""
    if tag in ("strong", "b", "em", "i", "del", "s", "strike", "code"):
        mark = {"strong": "**", "b": "**", "em": "_", "i": "_", "code": "`"}.get(tag, "~~")
        said = inner.strip()
        around = inner[:len(inner) - len(inner.lstrip())], inner[len(inner.rstrip()):]
        return f"{around[0]}{mark}{said}{mark}{around[1]}" if said and "\n\n" not in said else inner
    if tag == "a":
        said, to = re.sub(r"\s+", " ", inner).strip(), node.attrs.get("href", "").strip()
        return f"[{said}]({to})" if said and to and not to.lower().startswith("javascript:") else inner
    if tag == "img":
        return f"![{node.attrs.get('alt', '')}]({node.attrs['src']})" if node.attrs.get("src") else ""
    if tag == "br":
        return "  \n"
    if tag == "hr":
        return "\n\n---\n\n"
    if tag == "blockquote":
        return "\n\n" + "\n".join(f"> {line}".rstrip() for line in re.sub(r"\n{3,}", "\n\n", inner).strip().split("\n")) + "\n\n"
    return f"\n\n{inner.strip()}\n\n" if tag in BLOCK else inner


def _list(node: Node, skip: set[str], deep: int) -> str:
    out, number = [], int(node.attrs.get("start") or 1) if (node.attrs.get("start") or "1").isdigit() else 1
    for li in node.nodes():
        if li.tag != "li":
            continue
        mark = f"{number}. " if node.tag == "ol" else "- "
        number += 1
        said = re.sub(r"\n{2,}", "\n", "".join(_marked(n, skip, deep + 1) if isinstance(n, Node) else re.sub(r"\s+", " ", n)
                                                for n in li.inside).strip())
        out.append(mark + said.replace("\n", "\n" + " " * len(mark)))
    return "\n\n" + "\n".join(out) + "\n\n" if out else ""


def _table(node: Node, skip: set[str], deep: int) -> str:
    rows = [[re.sub(r"\s+", " ", "".join(_marked(n, skip, deep + 1) if isinstance(n, Node) else n for n in cell.inside)).strip()
             .replace("|", "\\|") for cell in tr.nodes() if cell.tag in ("td", "th")] for tr in node.walk() if tr.tag == "tr"]
    rows = [r for r in rows if r]
    if not rows:
        return ""
    wide = max(map(len, rows))
    lines = ["| " + " | ".join(r + [""] * (wide - len(r))) + " |" for r in rows]
    return "\n\n" + "\n".join([lines[0], "|" + " --- |" * wide, *lines[1:]]) + "\n\n"


# -- Markdown as HTML --------------------------------------------------------------------------------------------------
_ITEM = re.compile(r"(\s*)([-*+]|\d{1,9}[.)])\s+(.*)")
_RULE = re.compile(r"\s{0,3}([-*_])(?:\s*\1){2,}\s*")
_CELLS = re.compile(r"(?<!\\)\|")


_RUNS = re.compile(r"<(?=/?(?:script|iframe|noembed|noframes|plaintext|xmp|textarea|title|object|embed)\b)", re.I)


def to_html(text: str) -> str:
    """Markdown as HTML: headings, lists, tables, quotes, code, links, pictures and marks inside a line. The tags in it stand
    as they are, but those that run something or hide what follows (``script``, ``iframe``): they become text."""
    return _RUNS.sub("&lt;", "\n".join(_blocks(text.replace("\r\n", "\n").expandtabs(4).split("\n"))))


def _blocks(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif m := re.match(r"\s{0,3}(```+|~~~+)\s*([\w+-]*)", line):
            end = next((k for k in range(i + 1, len(lines)) if lines[k].strip().startswith(m.group(1))), len(lines))
            lang = f' class="language-{m.group(2)}"' if m.group(2) else ""
            out.append(f"<pre><code{lang}>{html.escape(chr(10).join(lines[i + 1:end]), quote=False)}\n</code></pre>")
            i = end + 1
        elif m := re.match(r"\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$", line):
            out.append(f"<h{len(m.group(1))}>{_inline(m.group(2))}</h{len(m.group(1))}>")
            i += 1
        elif _RULE.fullmatch(line):
            out.append("<hr>")
            i += 1
        elif line.lstrip().startswith(">"):
            end = next((k for k in range(i, len(lines)) if not lines[k].strip()), len(lines))
            out.append("<blockquote>\n" + "\n".join(_blocks([re.sub(r"^\s*>\s?", "", x) for x in lines[i:end]])) + "\n</blockquote>")
            i = end
        elif "|" in line and i + 1 < len(lines) and re.fullmatch(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*", lines[i + 1]) \
                and "-" in lines[i + 1]:
            end = next((k for k in range(i + 2, len(lines)) if "|" not in lines[k]), len(lines))
            out.append(_html_table([lines[i], *lines[i + 2:end]], lines[i + 1]))
            i = end
        elif _ITEM.match(line):
            end = _list_end(lines, i)
            out.append(_html_list(lines[i:end]))
            i = end
        elif re.match(r"\s{0,3}</?[a-zA-Z][^>]*>", line):  # HTML in Markdown stands as it is
            end = next((k for k in range(i, len(lines)) if not lines[k].strip()), len(lines))
            out.append("\n".join(lines[i:end]))
            i = end
        else:
            end = next((k for k in range(i + 1, len(lines)) if not lines[k].strip() or re.match(
                r"\s{0,3}(#{1,6}\s|```|~~~|>)", lines[k]) or _RULE.fullmatch(lines[k]) or _ITEM.match(lines[k])), len(lines))
            out.append("<p>" + "\n".join(_inline(x.strip()) + ("<br>" if x.endswith("  ") else "") for x in lines[i:end]) + "</p>")
            i = end
    return out


def _list_end(lines: list[str], i: int) -> int:
    end = i + 1
    while end < len(lines):
        line = lines[end]
        if not line.strip():
            if end + 1 >= len(lines):
                break
            after = _ITEM.match(lines[end + 1])
            other = after is not None and not after.group(1) and after.group(2)[0].isdigit() != lines[i].lstrip()[0].isdigit()
            if other or after is None and not lines[end + 1].startswith("  "):  # a list of another kind, or none
                break
        elif not _ITEM.match(line) and not line.startswith("  ") and not lines[end - 1].strip():
            break
        end += 1
    return end


def _html_list(lines: list[str]) -> str:
    first = _ITEM.match(lines[0])
    assert first is not None
    margin, ordered = len(first.group(1)), first.group(2)[0].isdigit()
    items: list[list[str]] = []
    for line in lines:
        m = _ITEM.match(line)
        if m is not None and len(m.group(1)) <= margin + 1:
            items.append([m.group(3)])
        elif items:
            items[-1].append(re.sub(rf"^\s{{0,{margin + 4}}}", "", line) if m is None else line[margin + 2:])
    tag, start = ("ol", f' start="{first.group(2)[:-1]}"' if first.group(2)[:-1] != "1" else "") if ordered else ("ul", "")
    made = []
    for item in items:
        inner = _blocks(item)
        if inner and inner[0].startswith("<p>"):  # one line needs no paragraph of its own
            inner[0] = inner[0][3:-4]
        made.append("<li>" + "\n".join(inner) + "</li>")
    return f"<{tag}{start}>\n" + "\n".join(made) + f"\n</{tag}>"


def _html_table(rows: list[str], rule: str) -> str:
    def cells(line: str) -> list[str]:
        return [c.strip().replace("\\|", "|") for c in _CELLS.split(re.sub(r"^\s*\||(?<!\\)\|\s*$", "", line))]
    sides = ["center" if c.startswith(":") and c.endswith(":") else "right" if c.endswith(":") else "" for c in cells(rule)]

    def row(line: str, tag: str) -> str:
        got = cells(line)
        side = [f' style="text-align:{s}"' if s else "" for s in sides]
        return "<tr>" + "".join(f"<{tag}{side[i]}>{_inline(got[i]) if i < len(got) else ''}</{tag}>" for i in range(len(sides))) + "</tr>"
    body = "\n".join(row(r, "td") for r in rows[1:])
    return f"<table>\n<thead>\n{row(rows[0], 'th')}\n</thead>" + (f"\n<tbody>\n{body}\n</tbody>" if body else "") + "\n</table>"


def _link(to: str) -> str:
    """An address as it stands in an attribute; one that runs something instead of leading somewhere is none."""
    to = html.unescape(to)
    return "#" if re.match(r"\s*(?:javascript|vbscript|data(?!:image/))\s*:", to, re.I) else html.escape(to)


def _inline(text: str) -> str:
    kept: list[str] = []

    def aside(made: str) -> str:
        kept.append(made)
        return f"\x00{len(kept) - 1}\x00"
    text = text.replace("\x00", "")
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>~])", lambda m: aside(html.escape(m.group(1))), text)
    text = re.sub(r"(`+)(.+?)\1", lambda m: aside(f"<code>{html.escape(m.group(2).strip(), quote=False)}</code>"), text)
    text = re.sub(r"</?[a-zA-Z][^<>]*>", lambda m: aside(m.group(0)), text)
    text = html.escape(text, quote=False)
    text = re.sub(r"!\[([^\]]*)\]\(\s*(\S+?)(?:\s+\"[^\"]*\")?\s*\)",
                  lambda m: aside(f'<img src="{_link(m.group(2))}" alt="{html.escape(html.unescape(m.group(1)))}">'), text)
    text = re.sub(r"\[([^\]]+)\]\(\s*(\S+?)(?:\s+\"[^\"]*\")?\s*\)",
                  lambda m: aside(f'<a href="{_link(m.group(2))}">') + m.group(1) + aside("</a>"), text)
    text = re.sub(r"(?<![\w\"'=/>])(https?://[^\s<>\"']+[^\s<>\"'.,;:!?)])", lambda m: aside(
        f'<a href="{html.escape(html.unescape(m.group(1)))}">{m.group(1)}</a>'), text)
    for mark, tag in ((r"\*\*", "strong"), (r"__", "strong"), (r"~~", "del")):
        text = re.sub(rf"{mark}(?=\S)(.+?)(?<=\S){mark}", rf"<{tag}>\1</{tag}>", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_(?=\S)(.+?)(?<=\S)_(?!\w)", r"<em>\1</em>", text)
    while "\x00" in text:
        text = re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], text)
    return text


# -- XML as data -------------------------------------------------------------------------------------------------------
def from_xml(text: str | bytes, *, attributes: str = "$", words: str = "_", lists: bool = False) -> dict[str, Any]:
    """XML as records: a tag is a field, a tag that repeats a list, the attributes stand together in the field
    ``attributes`` ("": beside the others), the text of a tag that has them too in the field ``words``. ``lists``: every tag
    is a list."""
    if re.search(r"<!ENTITY", text if isinstance(text, str) else text.decode("latin-1"), re.I):
        raise ValueError("it declares entities of its own, which are not read")  # (a few lines can unfold to gigabytes)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"it is not XML: {exc}") from None

    def name(tag: Any) -> str:
        return re.sub(r"^\{[^}]*\}", "", str(tag))

    def told(node: ET.Element) -> Any:
        out: dict[str, Any] = {}
        attrs = {name(k): v for k, v in node.attrib.items()}
        if attrs:
            out.update({attributes: attrs} if attributes else attrs)
        for child in node:
            key, value = name(child.tag), told(child)
            if key in out and key not in attrs:
                out[key] = [*out[key], value] if isinstance(out[key], list) else [out[key], value]
            else:
                out[key] = [value] if lists else value
        said = (node.text or "") + "".join(c.tail or "" for c in node)
        said = said.strip()
        return said if not out else {**out, words: said} if said else out
    return {name(root.tag): told(root)}


def to_xml(value: Any, *, root: str = "root", attributes: str = "$", words: str = "_", head: bool = True) -> str:
    """Records as XML: the reverse of ``from_xml``."""
    def tag(name: str) -> str:
        made = re.sub(r"[^\w.\-]", "_", str(name))
        return made if re.match(r"[^\W\d]", made) else f"_{made}"

    def told(name: str, v: Any) -> str:
        if isinstance(v, list):
            return "".join(told(name, x) for x in v)
        if isinstance(v, dict):
            attrs = "".join(f" {tag(k)}={_quoted(a)}" for k, a in (v.get(attributes) or {}).items()) \
                if isinstance(v.get(attributes), dict) else ""
            inner = xml_escape(_plain(v.get(words))) + "".join(told(k, x) for k, x in v.items() if k not in (attributes, words))
            return f"<{tag(name)}{attrs}>{inner}</{tag(name)}>"
        return f"<{tag(name)}>{xml_escape(_plain(v))}</{tag(name)}>"

    def _quoted(v: Any) -> str:
        return '"' + xml_escape(_plain(v), {'"': "&quot;"}) + '"'
    one = isinstance(value, dict) and len(value) == 1 and not isinstance(next(iter(value.values())), list)
    made = told(*next(iter(value.items()))) if one else told(root, value if isinstance(value, dict) else {"item": value})
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' if head else "") + made


def _plain(v: Any) -> str:
    return "" if v is None else "true" if v is True else "false" if v is False else str(v)


def table_html(rows: list[dict[str, Any]], columns: list[str] | None = None, cell: Callable[[Any], str] = _plain) -> str:
    """Rows as an HTML table."""
    names = columns or list(dict.fromkeys(k for r in rows for k in r))
    head = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    body = "\n".join("<tr>" + "".join(f"<td>{html.escape(cell(r.get(n)))}</td>" for n in names) + "</tr>" for r in rows)
    return f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody>\n</table>"
