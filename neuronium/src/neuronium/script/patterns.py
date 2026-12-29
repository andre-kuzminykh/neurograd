"""Patterns (``/…/g``): read in JavaScript's writing, matched by Python's ``re``."""
from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from typing import Any

from .values import Callable_, Limit, Listing, Thing, error, takes, to_str, undefined

DIGIT, WORD, SPACE = "0-9", "A-Za-z0-9_", r"\s\ufeff"
LINE = r"\n\r\u2028\u2029"
# Nothing can stop a search that Python has begun. How long a text a pattern is tried on here: one that repeats without
# end, and one that repeats what can match in several ways, where every character may double the time. A longer text is
# for a process of its own (``apart``), which can be stopped and has no such limits.
MOST = {0: 1e12, 1: 50_000, 2: 16}


class Risky(Limit):
    """This may take for ever where it runs."""


class Pattern(Thing):
    kind = "RegExp"

    def __init__(self, source: str, flags: str) -> None:
        self.source, self.flags, self.last = source, flags, 0
        self.re, self.risk = pattern(source, flags)

    def string(self) -> str:
        return f"/{self.source}/{self.flags}"

    def put(self, key: str, value: Any) -> None:
        if key == "lastIndex":
            self.last = int(value)
        else:
            super().put(key, value)

    def _fits(self, text: str) -> str:
        if len(text) > MOST[self.risk]:
            raise Risky(f"the pattern {self.string()[:80]} may take for ever on a text of {len(text)} characters")
        return text

    def all(self, text: str) -> list[re.Match[str]]:
        return list(self.re.finditer(self._fits(text)))

    def found(self, m: re.Match[str], text: str) -> "Found":
        return Found([undefined if g is None else g for g in (m.group(0), *m.groups())], m, text)

    def exec(self, text: str) -> "Found | None":
        """The next match; one with ``g`` or ``y`` goes on from where it stopped."""
        moves = "g" in self.flags or "y" in self.flags
        if moves and self.last > len(text):
            self.last = 0
            return None
        self._fits(text)
        at = self.last if moves else 0
        m = self.re.match(text, at) if "y" in self.flags else self.re.search(text, at)
        if moves:
            self.last = m.end() if m else 0
        return self.found(m, text) if m else None

    def split(self, text: str) -> list[Any]:
        if not text:
            return [] if self.re.match(text) else [text]
        out: list[Any] = []
        at = 0
        for m in self.re.finditer(self._fits(text)):
            if m.end() == m.start() and (m.start() == 0 or m.start() >= len(text) or m.start() == at):
                continue
            out.append(text[at:m.start()])
            out.extend(undefined if g is None else g for g in m.groups())
            at = m.end()
        return out + [text[at:]]

    def replace(self, run: Any, text: str, by: Any) -> str:
        def one(m: re.Match[str]) -> str:
            if isinstance(by, Callable_):
                args = [undefined if g is None else g for g in (m.group(0), *m.groups())] + [m.start(), text]
                made = to_str(run.call(by, undefined, args + ([_named(m)] if self.re.groupindex else [])))
            else:
                made = _filled(to_str(by), m, text)
            run.step()
            takes(len(made))
            return made
        return self.re.sub(one, self._fits(text), count=0 if "g" in self.flags else 1)


class Found(Listing):
    """What a match gives: the list of its parts, with where it was found."""

    def __init__(self, parts: list[Any], m: re.Match[str], text: str) -> None:
        super().__init__(parts, {"index": m.start(), "input": text,
                                 "groups": _named(m) if m.re.groupindex else undefined})


def _named(m: re.Match[str]) -> dict[str, Any]:
    return {k: undefined if v is None else v for k, v in m.groupdict().items()}


def _filled(by: str, m: re.Match[str], text: str) -> str:
    if "$" not in by:
        return by

    def one(f: re.Match[str]) -> str:
        what = f.group(1)
        if what == "$":
            return "$"
        if what == "&":
            return m.group(0)
        if what == "`":
            return text[: m.start()]
        if what == "'":
            return text[m.end():]
        if what[0] == "<":
            return (m.groupdict().get(what[1:-1]) or "") if m.re.groupindex else f.group(0)
        n = int(what)
        if n > m.re.groups and len(what) == 2 and 0 < int(what[0]) <= m.re.groups:
            return (m.group(int(what[0])) or "") + what[1]
        return (m.group(n) or "") if 0 < n <= m.re.groups else f.group(0)
    return re.sub(r"\$(\$|&|`|'|\d{1,2}|<\w+>)", one, by)


Pattern.GETTERS = {"source": lambda p: p.source, "flags": lambda p: p.flags, "global": lambda p: "g" in p.flags,
                   "ignoreCase": lambda p: "i" in p.flags, "multiline": lambda p: "m" in p.flags,
                   "lastIndex": lambda p: p.last}
Pattern.METHODS = {
    "test": lambda r, p, a: p.exec(to_str(a[0] if a else undefined)) is not None,
    "exec": lambda r, p, a: p.exec(to_str(a[0] if a else undefined)), "toString": lambda r, p, a: p.string(),
}


@lru_cache(maxsize=512)
def pattern(source: str, flags: str) -> tuple[re.Pattern[str], int]:
    """The pattern for ``re``, and its risk (``MOST``)."""
    if set(flags) - set("dgimsuvy"):
        raise error("SyntaxError", f"Invalid flags supplied to RegExp constructor '{flags}'")
    text, risk = _translated(source, "s" in flags, "m" in flags)
    how = (re.I if "i" in flags else 0) | (re.M if "m" in flags else 0)
    try:
        return re.compile(text, how), risk
    except (re.error, OverflowError, RecursionError) as exc:
        raise error("SyntaxError", f"Invalid regular expression: /{source[:200]}/: {exc}") from None


def _translated(source: str, dots: bool, lines: bool) -> tuple[str, int]:
    out: list[str] = []
    i, n = 0, len(source)
    outside: list[bool] = []  # of each open group: whether what stands before it, in the group around, has several ways
    several = closed = False  # what the group so far can match in several ways; the group that has just closed
    risk = 0
    while i < n:
        c = source[i]
        was, closed = closed, False
        if c == "\\":
            part, i = _escaped(source, i, False)
            out.append(part)
            continue
        if c == "[":
            part, i = _set(source, i)
            out.append(part)
            continue
        if c == "(":
            outside.append(several)
            several = False
            if source.startswith("(?<", i) and source[i + 3:i + 4] not in ("=", "!"):
                out.append("(?P<")
                i += 3
                continue
            out.append(c)
        elif c == ")":
            closed = several
            several = (outside.pop() if outside else False) or several
            out.append(c)
        elif c == ".":
            out.append(r"[\s\S]" if dots else f"[^{LINE}]")
        elif c == "$":
            out.append(f"(?=[{LINE}]|\\Z)" if lines else r"\Z")
        elif c == "^" and lines:
            out.append(f"(?:^|(?<=[{LINE}]))")
        elif c in "*+?|" and source[i - 1:i] != "(" or (times := re.match(r"\{(\d+)(,?)(\d*)\}", source[i:])):
            ends = c in "?|" or c == "{" and (times[3] or not times[2])
            if not ends or c == "{" and int(times[3] or times[1]) >= 10:
                risk = 2 if was else max(risk, 0 if ends else 1)
            several = several or c != "{" or bool(times[2])
            out.append(c)
        elif c == "{" and not re.match(r"\{\d*,?\d*\}", source[i:]) or c == "}" and not _counts(source, i):
            out.append("\\" + c)
        else:
            out.append(c)
        i += 1
    return "".join(out), risk


def _counts(source: str, i: int) -> bool:
    return re.search(r"\{\d+(?:,\d*)?$", source[:i]) is not None


def _escaped(source: str, i: int, inside: bool) -> tuple[str, int]:
    """What the escape at ``i`` is for ``re``; ``inside``: in a set of characters."""
    c = source[i + 1:i + 2]
    if not c:
        return "\\\\", i + 1
    if c in "dws":
        chars = {"d": DIGIT, "w": WORD, "s": SPACE}[c]
        return chars if inside else f"[{chars}]", i + 2
    if c in "DWS":
        if inside:
            return {"D": r"\D", "W": r"\W", "S": r"\S"}[c], i + 2
        return f"[^{ {'D': DIGIT, 'W': WORD, 'S': SPACE}[c]}]", i + 2
    if c in "bB":
        return ("\\x08" if inside else f"(?a:\\{c})"), i + 2
    if c in "pP" and (m := re.match(r"\{([\w=]+)\}", source[i + 2:])):
        chars = _property(m.group(1))
        end = i + 2 + m.end()
        if inside and c == "P":
            return _others(m.group(1)), end
        return chars if inside else f"[{'^' if c == 'P' else ''}{chars}]", end
    if c == "u" and (m := re.match(r"\{([0-9a-fA-F]+)\}|([0-9a-fA-F]{4})(?:\\u([dD][c-fC-F][0-9a-fA-F]{2}))?",
                                   source[i + 2:])):
        code = int(m.group(1) or m.group(2), 16)
        end = i + 2 + m.end()
        if m.group(3):
            low = int(m.group(3), 16)
            if 0xD800 <= code < 0xDC00:
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
            else:
                end -= 6
        return re.escape(chr(code)), end
    if c == "x" and re.match(r"[0-9a-fA-F]{2}", source[i + 2:]):
        return f"\\x{source[i + 2:i + 4]}", i + 4
    if c == "k" and (m := re.match(r"<(\w+)>", source[i + 2:])):
        return f"(?P={m.group(1)})", i + 2 + m.end()
    if c == "c" and source[i + 2:i + 3].isalpha():
        return f"\\x{ord(source[i + 2].upper()) - 64:02x}", i + 3
    if c == "0" and not source[i + 2:i + 3].isdigit():
        return "\\x00", i + 2
    if c in "nrtvf" or c.isdigit() and not inside:
        return "\\" + c, i + 2
    return re.escape(c), i + 2


def _set(source: str, i: int) -> tuple[str, int]:
    start = i
    i += 1
    no = source[i:i + 1] == "^"
    i += no
    if source[i:i + 1] == "]":  # [] is nothing, [^] is anything
        return (r"[\s\S]" if no else "(?!)"), i + 1
    out = []
    while i < len(source):
        c = source[i]
        if c == "]":
            return f"[{'^' if no else ''}{''.join(out)}]", i + 1
        if c == "\\":
            part, i = _escaped(source, i, True)
            if out and out[-1] == "-" and len(out) > 1 and len(part) > 2 and not part.startswith("\\"):
                out[-1] = r"\-"
            out.append(part)
            continue
        if c == "-":  # a range only between two characters
            before, after = out[-1] if out else "", source[i + 1:i + 2]
            sets = (DIGIT, WORD, SPACE, r"\D", r"\W", r"\S")
            follows = source[i + 1:i + 3]
            out.append("-" if before and before not in sets and after not in ("]",
                                                                              "")
                                                                              and follows[1:] not in tuple("dwsDWSpP")
                       or before and before not in sets and after not in ("]", "") and follows[:1] != "\\" else r"\-")
        else:
            out.append("\\" + c if c in "[&|~^" else c)
        i += 1
    raise error("SyntaxError", f"Invalid regular expression: /{source[start:start + 80]}/: "
                               "Unterminated character class")


_KINDS = {"Letter": "L", "Uppercase_Letter": "Lu", "Lowercase_Letter": "Ll", "Number": "N", "Decimal_Number": "Nd",
          "Punctuation": "P", "Symbol": "S", "Mark": "M", "Separator": "Z", "Other": "C", "Alphabetic": "L",
          "Uppercase": "Lu", "Lowercase": "Ll", "Diacritic": "Mn", "Nonspacing_Mark": "Mn"}
_EMOJI = ("\u203c\u2049\u2122\u2139\u2194-\u2199\u21a9-\u21aa\u231a-\u231b\u2328\u23cf\u23e9-\u23f3\u23f8-\u23fa\u24c2"
          "\u25aa-\u25ab\u25b6\u25c0\u25fb-\u25fe\u2600-\u27bf\u2934-\u2935\u2b05-\u2b07\u2b1b-\u2b1c\u2b50\u2b55\u3030"
          "\u303d\u3297\u3299\U0001f000-\U0001faff\u00a9\u00ae")
_SCRIPTS = {"Latin": "LATIN", "Cyrillic": "CYRILLIC", "Greek": "GREEK", "Han": "CJK", "Arabic": "ARABIC",
            "Hebrew": "HEBREW",
            "Hiragana": "HIRAGANA", "Katakana": "KATAKANA", "Thai": "THAI", "Hangul": "HANGUL",
            "Devanagari": "DEVANAGARI"}


def _property(name: str) -> str:
    kind, _, value = name.rpartition("=")
    if value in ("Emoji", "Extended_Pictographic", "Emoji_Presentation", "Emoji_Modifier_Base"):
        return _EMOJI + ("0-9#*" if value == "Emoji" else "")
    if value in _SCRIPTS and kind in ("Script", "sc", "Script_Extensions", "scx"):
        return _ranges(_SCRIPTS[value], True)
    short = _KINDS.get(value, value)
    if short not in {"L", "Lu", "Ll", "Lt", "Lm", "Lo", "N", "Nd", "Nl", "No", "P", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf",
                     "Po", "S",
                     "Sm", "Sc", "Sk", "So", "M", "Mn", "Mc", "Me", "Z", "Zs", "Zl", "Zp", "C", "Cc", "Cf", "Co", "Cs",
                     "Cn"}:
        raise error("SyntaxError", f"Invalid property name in a pattern: {name}")
    return _ranges(short, False)


@lru_cache(maxsize=64)
def _ranges(short: str, script: bool, no: bool = False) -> str:
    """The characters of a kind (or of a script, by their names), as ranges for a set."""
    out: list[str] = []
    begin = last = -2
    for code in range(sys.maxunicode + 1 if not script else 0x30000):
        c = chr(code)
        fits = unicodedata.name(c, "").startswith(short) if script else unicodedata.category(c).startswith(short)
        if fits is no:
            continue
        if code != last + 1:
            if begin >= 0:
                out.append(_range(begin, last))
            begin = code
        last = code
    if begin >= 0:
        out.append(_range(begin, last))
    return "".join(out)


def _range(a: int, b: int) -> str:
    return f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}"


def _others(name: str) -> str:
    return _ranges(_KINDS.get(name, name), False, True)
