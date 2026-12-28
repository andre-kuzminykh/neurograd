"""What the formula language can do with texts, lists, objects and numbers, and the names it always knows.

The methods are JavaScript's own, and beside them the short ones people use in automations: ``list.first()``,
``text.toTitleCase()``, ``value.isEmpty()``. Dates are in ``dates``, patterns in ``patterns``.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import math
import random
import re
import unicodedata
import uuid
from decimal import ROUND_HALF_UP, Context, Decimal
from functools import cmp_to_key
from typing import Any, Callable
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlencode, urlsplit

from . import dates
from .countries import number_text
from .patterns import Pattern, pattern
from .values import (Callable_, ErrorThing, Iterator, Listing, Native, Promise, Thing, Thrown, awaited, error,
                     from_json, glued, grown, int32, iterate, joined, norm, nullish, num_str, own_keys, promised,
                     prop_name, same, takes, to_int, to_json, to_num, to_str, truthy, typeof, undefined)

__all__ = ["BOOL", "LIST", "NUMBER", "OBJECT", "Pattern", "SHORT", "TEXT", "WORLD", "char", "fields", "pattern", "size"]


def arg(args: list[Any], i: int, default: Any = undefined) -> Any:
    return args[i] if i < len(args) else default


def fields(value: Any) -> dict[str, Any]:
    """The own fields of a value, as ``{...value}`` and ``Object.keys`` see them."""
    if type(value) is dict:
        return value
    if type(value) is list or type(value) is str:
        return {str(i): x for i, x in enumerate(value)}
    if isinstance(value, Thing):
        return value.props or {}
    return {}


# -- texts: a character outside the basic plane counts as two, as in the browser ---------------------------------------
def _wide(text: str) -> bool:
    return not text.isascii() and any(c > "\uffff" for c in text)


def _halves(text: str) -> str:
    """The text with each wide character as its two halves."""
    return "".join(c if c <= "\uffff" else chr(0xD800 + (ord(c) - 0x10000 >> 10)) + chr(0xDC00 + (ord(c) & 0x3FF))
                   for c in text)


def _whole(text: str) -> str:
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def size(text: str) -> int:
    return len(text) if text.isascii() else len(text) + sum(c > "\uffff" for c in text)


def char(text: str, i: int) -> Any:
    if _wide(text):
        text = _halves(text)
    return text[i] if 0 <= i < len(text) else undefined


def _part(text: str, start: int, end: int) -> str:
    return _whole(_halves(text)[start:end]) if _wide(text) else text[start:end]


def _at(i: int, n: int) -> int:
    return max(0, n + i) if i < 0 else min(i, n)


def _slice(run: Any, text: str, args: list[Any]) -> str:
    n = size(text)
    return _part(text, _at(to_int(arg(args, 0)), n), _at(to_int(arg(args, 1), n), n))


def _substring(run: Any, text: str, args: list[Any]) -> str:
    n = size(text)
    a, b = min(max(0, to_int(arg(args, 0))), n), min(max(0, to_int(arg(args, 1), n)), n)
    return _part(text, min(a, b), max(a, b))


def _substr(run: Any, text: str, args: list[Any]) -> str:
    n = size(text)
    a = _at(to_int(arg(args, 0)), n)
    return _part(text, a, min(n, a + max(0, to_int(arg(args, 1), n))))


def _index_of(text: str, part: str, start: int = 0) -> int:
    if _wide(text):
        text, part = _halves(text), _halves(part)
    return text.find(part, max(0, start))


def _last_index(run: Any, text: str, args: list[Any]) -> int:
    part, at = to_str(arg(args, 0)), arg(args, 1)
    return text.rfind(part) if at is undefined else text.rfind(part, 0, max(0, to_int(at)) + len(part))


def _pad(run: Any, text: str, args: list[Any], *, before: bool) -> str:
    want, fill = to_int(arg(args, 0)), to_str(arg(args, 1, " "))
    lacks = want - size(text)
    if lacks <= 0 or not fill:
        return text
    grown(want)
    added = (fill * (lacks // len(fill) + 1))[:lacks]
    return added + text if before else text + added


def _repeat(run: Any, text: str, args: list[Any]) -> str:
    n = to_int(arg(args, 0))
    if n < 0:
        raise error("RangeError", f"Invalid count value: {n}")
    grown(n * len(text))
    return text * n


def _split(run: Any, text: str, args: list[Any]) -> list[Any]:
    sep, most = arg(args, 0), arg(args, 1)
    if sep is undefined:
        out: list[Any] = [text]
    elif isinstance(sep, Pattern):
        out = sep.split(text)
    else:
        mark = to_str(sep)
        out = text.split(mark) if mark else list(text) if not _wide(text) else list(_halves(text))
    return out if most is undefined else out[: to_int(most)]


def _replaced(run: Any, text: str, args: list[Any], *, all_: bool) -> str:
    what, by = arg(args, 0), arg(args, 1)
    if isinstance(what, Pattern):
        if all_ and "g" not in what.flags:
            raise error("TypeError", "replaceAll must be called with a global RegExp")
        return what.replace(run, text, by)
    mark = to_str(what)
    if mark and all_ and not isinstance(by, Callable_) and "$" not in to_str(by):
        by = to_str(by)
        takes(grown(len(text) + text.count(mark) * (len(by) - len(mark))))
        return text.replace(mark, by)
    out, at = [], 0
    while (i := text.find(mark, at)) >= 0:
        run.step()
        out.append(text[at:i])
        if isinstance(by, Callable_):
            out.append(to_str(run.call(by, undefined, [mark, i, text])))
        else:
            out.append(re.sub(r"\$([$&`'])", lambda m: {"$": "$", "&": mark, "`": text[:i],
                                                        "'": text[i + len(mark):]}[m.group(1)], to_str(by)))
        takes(len(out[-1]))
        at = i + len(mark)
        if not mark:
            out.append(text[at:at + 1])
            at += 1
            if at > len(text):
                break
        if not all_:
            break
    return glued("", [*out, text[at:]])


def _match(run: Any, text: str, args: list[Any]) -> Any:
    p = arg(args, 0)
    p = p if isinstance(p, Pattern) else Pattern("" if p is undefined else to_str(p), "")
    if "g" in p.flags:
        return [m.group(0) for m in p.all(text)] or None
    return p.exec(text)


def _match_all(run: Any, text: str, args: list[Any]) -> Iterator:
    p = arg(args, 0)
    p = p if isinstance(p, Pattern) else Pattern(to_str(p), "g")
    return Iterator([p.found(m, text) for m in p.all(text)])


def _search(run: Any, text: str, args: list[Any]) -> int:
    p = arg(args, 0)
    m = (p if isinstance(p, Pattern) else Pattern(to_str(p), "")).re.search(text)
    return m.start() if m else -1


def _sort_key(text: str) -> tuple[Any, ...]:
    """How a dictionary orders words: letters first, then accents, then small before capital."""
    flat = unicodedata.normalize("NFD", text)
    base = "".join(c for c in flat if not unicodedata.combining(c))
    return ([(unicodedata.category(c)[0] in "LN", unicodedata.category(c)[0] == "L", c) for c in base.lower()],
            flat.lower(), [c.isupper() for c in flat])


def _numbered(text: str) -> tuple[Any, ...]:
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in re.split(r"(\d+)", text) if p)


def _locale_compare(run: Any, text: str, args: list[Any]) -> int:
    other, how = to_str(arg(args, 0)), arg(args, 2)
    how = how if isinstance(how, dict) else {}
    if truthy(how.get("numeric")):
        a, b = _numbered(text), _numbered(other)
    elif how.get("sensitivity") == "base":
        a, b = _sort_key(text)[:1], _sort_key(other)[:1]
    else:
        a, b = _sort_key(text), _sort_key(other)
    return (a > b) - (a < b)


def _code_at(run: Any, text: str, args: list[Any]) -> Any:
    c = char(text, to_int(arg(args, 0)))
    return math.nan if c is undefined else ord(c)


def _point_at(run: Any, text: str, args: list[Any]) -> Any:
    i = to_int(arg(args, 0))
    c = _part(text, i, i + 2)[:1] if _wide(text) else text[i:i + 1]
    return ord(c) if c else undefined


_SMALL = frozenset((
    "a an and as at because but by en for if in neither nor of on only or over per so some than "
    "that the to up upon v versus via vs when with without yet").split())


def _cased(text: str, *, sentence: bool = False) -> str:
    """``toTitleCase()``: a capital for every word but the small ones between others; a word with capitals inside it
    (iPhone) stays as it is. ``toSentenceCase()``: only the first letter, and after a full stop."""
    if sentence:
        return re.sub(r"(^\s*|[.!?]\s+)(\w)", lambda m: m[1] + m[2].upper(), text.lower())
    words = re.split(r"(\s+)", text)
    said = [i for i, w in enumerate(words) if w.strip()]
    for i in said:
        w = words[i]
        if re.search(r"\w[A-ZА-ЯЁ]", w) or w in _SMALL and i not in (said[0], said[-1]):
            continue
        words[i] = re.sub(r"(^\W*|-)([^\W\d_])", lambda m: m[1] + m[2].upper(), w)
    return "".join(words)


def _snake(text: str) -> str:
    return re.sub(r"[^\w]", "", re.sub(r"[\s\-]", "_", text)).lower()


def _text_num(run: Any, text: str, args: list[Any]) -> Any:
    n = to_num(text)
    if n != n:
        raise error("TypeError", f"{text[:60]!r} is not a number", stops=True)
    return n


def _text_int(run: Any, text: str, args: list[Any]) -> Any:
    m = re.match(r"\s*[+-]?\d+", text)
    return norm(int(m[0])) if m else to_int(_text_num(run, text, args))


def _first_of(rx: str) -> Callable[..., Any]:
    found = re.compile(rx, re.I)

    def f(run: Any, text: str, args: list[Any]) -> Any:
        m = found.search(text)
        return m.group(0) if m else undefined
    return f


_EMAIL = r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"
_URL = r"(?:https?|ftp)://[^\s\"'<>]+"


def _domain(run: Any, text: str, args: list[Any]) -> Any:
    m = re.search(_EMAIL, text)
    if m and "://" not in text:
        return m.group(0).split("@")[1]
    m = re.search(r"(?:\w+://)?(?:www\.)?([\w\-]+(?:\.[\w\-]+)+)", text)
    return re.sub(r"^www\.", "", urlsplit(text if "://" in text else "//" + text).hostname or "") or (
        m.group(1) if m else undefined) if m else undefined


def _hash(run: Any, text: str, args: list[Any]) -> str:
    name = to_str(arg(args, 0, "md5")).lower().replace("-", "")
    if name == "base64":
        return base64.b64encode(text.encode()).decode()
    made = {"sha384": "sha384", "sha512": "sha512", "sha224": "sha224", "sha256": "sha256", "sha1": "sha1",
            "md5": "md5", "sha3": "sha3_512"}.get(name)
    if made is None:
        raise error("TypeError", f"unknown hash {name!r}")
    return hashlib.new(made, text.encode()).hexdigest()


def _no_markdown(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)", lambda m: m.group(1) or m.group(2) or "", text)
    text = re.sub(r"^\s{0,3}(?:#{1,6}|>)\s?|^\s{0,3}[-*+]\s+|^\s*```\w*\s*$", "", text, flags=re.M)
    return re.sub(r"(\*\*|__|\*|_|~~|`)(\S(?:.*?\S)?)\1", r"\2", text)


def _parsed(run: Any, text: str, args: list[Any]) -> Any:
    try:
        return from_json(text)
    except Exception as exc:
        raise error("SyntaxError", f"{text[:60]!r}: {exc}", stops=True) from None


def _in(rx: str) -> Callable[..., bool]:
    whole = re.compile(rx, re.I)
    return lambda run, text, args: whole.fullmatch(text.strip()) is not None


def _html_tags(run: Any, text: str, args: list[Any]) -> str:
    return re.sub(r"<[^>]*>", "", text)


Method = Callable[[Any, Any, list[Any]], Any]
TEXT: dict[str, Method] = {
    "at": lambda r, t, a: char(t, to_int(arg(a, 0)) + (size(t) if to_int(arg(a, 0)) < 0 else 0)),
    "charAt": lambda r, t, a: char(t, to_int(arg(a, 0))) or "",
    "charCodeAt": _code_at, "codePointAt": _point_at,
    "concat": lambda r, t, a: t + "".join(to_str(x) for x in a),
    "endsWith": lambda r, t, a: (t if arg(a, 1) is undefined else t[: to_int(a[1])]).endswith(to_str(arg(a, 0))),
    "includes": lambda r, t, a: _index_of(t, to_str(arg(a, 0)), to_int(arg(a, 1))) >= 0,
    "indexOf": lambda r, t, a: _index_of(t, to_str(arg(a, 0)), to_int(arg(a, 1))),
    "lastIndexOf": _last_index, "localeCompare": _locale_compare, "match": _match, "matchAll": _match_all,
    "normalize": lambda r, t, a: unicodedata.normalize(to_str(arg(a, 0, "NFC")), t),
    "padEnd": lambda r, t, a: _pad(r, t, a, before=False), "padStart": lambda r, t, a: _pad(r, t, a, before=True),
    "repeat": _repeat, "replace": lambda r, t, a: _replaced(r, t, a, all_=False),
    "replaceAll": lambda r, t, a: _replaced(r, t, a, all_=True), "search": _search, "slice": _slice, "split": _split,
    "startsWith": lambda r, t, a: t.startswith(to_str(arg(a, 0)), max(0, to_int(arg(a, 1)))),
    "substr": _substr, "substring": _substring,
    "toLocaleLowerCase": lambda r, t, a: t.lower(), "toLocaleUpperCase": lambda r, t, a: t.upper(),
    "toLowerCase": lambda r, t, a: t.lower(), "toUpperCase": lambda r, t, a: t.upper(),
    "toString": lambda r, t, a: t, "valueOf": lambda r, t, a: t,
    "trim": lambda r, t, a: t.strip(_BLANK), "trimEnd": lambda r, t, a: t.rstrip(_BLANK),
    "trimStart": lambda r, t, a: t.lstrip(_BLANK),
    # the short ones
    "base64Decode": lambda r, t, a: _from64(t).decode("utf-8", "replace"),
    "base64Encode": lambda r, t, a: base64.b64encode(t.encode()).decode(),
    "extractDomain": _domain, "extractEmail": _first_of(_EMAIL), "extractUrl": _first_of(_URL),
    "extractUrlPath": lambda r, t, a: urlsplit(t).path or undefined,
    "hash": _hash, "isDomain": _in(r"(?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.)+[a-z]{2,}"), "isEmail": _in(_EMAIL),
    "isEmpty": lambda r, t, a: t == "", "isNotEmpty": lambda r, t, a: t != "",
    "isNumeric": lambda r, t, a: bool(t.strip()) and to_num(t) == to_num(t), "isUrl": _in(_URL),
    "parseJson": _parsed, "quote": lambda r, t, a: _quoted(t, to_str(arg(a, 0, '"'))),
    "removeMarkdown": lambda r, t, a: _no_markdown(t), "removeTags": _html_tags,
    "replaceSpecialChars": lambda r, t, a: "".join(c for c in unicodedata.normalize("NFD", t)
                                                  if not unicodedata.combining(c)),
    "toBoolean": lambda r, t, a: t.strip().lower() not in ("", "false", "no", "0", "off", "f", "n", "none", "null"),
    "toDate": lambda r, t, a: dates.JSDate(dates.read_ms(t, r.zone)), "toDateTime": lambda r, t, a: _moment(r, t, a),
    "toFloat": _text_num, "toDecimalNumber": _text_num, "toNumber": _text_num,
    "toInt": _text_int, "toWholeNumber": _text_int,
    "toJsonString": lambda r, t, a: to_json(r, t), "toSentenceCase": lambda r, t, a: _cased(t, sentence=True),
    "toSnakeCase": lambda r, t, a: _snake(t), "toTitleCase": lambda r, t, a: _cased(t),
    "urlDecode": lambda r, t, a: unquote(t if truthy(arg(a, 0)) else t.replace("+", " ")),
    "urlEncode": lambda r, t, a: _encoded(t, _URI) if truthy(arg(a, 0)) else _encoded(t, _COMPONENT),
}
_BLANK = " \t\n\r\v\f\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f" \
         "\u205f\u3000\ufeff"
_COMPONENT, _URI = "!'()*-._~", "!'()*-._~#$&+,/:;=?@"


def _encoded(text: str, safe: str) -> str:
    return quote(text, safe=safe, errors="replace")


def _quoted(text: str, mark: str) -> str:
    return mark + text.replace("\\", "\\\\").replace(mark, "\\" + mark) + mark


def _from64(text: str) -> bytes:
    text = re.sub(r"[^A-Za-z0-9+/\-_]", "", text).replace("-", "+").replace("_", "/")
    return base64.b64decode(text[: len(text) - (len(text) % 4 == 1)] + "=" * (-len(text) % 4))


def _moment(run: Any, value: Any, args: list[Any]) -> Any:
    """``toDateTime()``: a text or a number of seconds, milliseconds, or days of a spreadsheet, as a moment."""
    how = to_str(arg(args, 0, ""))
    if isinstance(value, str):
        if how in ("ms", "s", "us", "excel"):
            return _moment(run, _text_num(run, value, []), args)
        if how:
            return dates.DateTime.from_format(value, how, run.zone, run.locale)
        made = dates.DateTime.from_iso(value, run.zone, run.locale, own=True)
        made = made if made.valid else dates.DateTime(dates.read_ms(value, run.zone), run.zone, run.locale)
        if not made.valid:
            raise error("Error", f"{value[:60]!r} is not a date", stops=True)
        return made
    ms = {"s": value * 1000, "us": value / 1000, "excel": (value - 25569) * 86400000}.get(how, value)
    return dates.DateTime(ms, run.zone, run.locale)


# -- lists -------------------------------------------------------------------------------------------------------------
def _fn(args: list[Any], what: str) -> Any:
    fn = arg(args, 0)
    if not isinstance(fn, Callable_):
        raise error("TypeError", f"{what} needs a function")
    return fn


def _each(run: Any, items: list[Any], args: list[Any], what: str) -> Any:
    """What the given function says of each element, one by one."""
    fn, this = _fn(args, what), arg(args, 1)
    for i, x in enumerate(list(items)):
        yield x, fn.call(run, this, [x, i, items])


def _order(run: Any, fn: Any) -> Any:
    if fn is undefined:
        return cmp_to_key(lambda a, b: (a > b) - (a < b))

    def compare(a: Any, b: Any) -> int:
        n = to_num(run.call(fn, undefined, [a, b]))
        return 0 if n != n else (n > 0) - (n < 0)
    return cmp_to_key(compare)


def _sorted(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    fn = arg(args, 0)
    there = [x for x in items if x is not undefined]
    if fn is undefined:
        there.sort(key=lambda x: _halves(to_str(x)))
    else:
        there.sort(key=_order(run, fn))
    return there + [undefined] * (len(items) - len(there))


def _sort(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    items[:] = _sorted(run, items, args)
    return items


def _reduce(run: Any, items: list[Any], args: list[Any], *, right: bool = False) -> Any:
    fn = _fn(args, "reduce")
    order = list(enumerate(items))
    if right:
        order.reverse()
    if len(args) > 1:
        out = args[1]
    elif order:
        out = order.pop(0)[1]
    else:
        raise error("TypeError", "Reduce of empty array with no initial value")
    for i, x in order:
        out = fn.call(run, undefined, [out, x, i, items])
    return out


def _flat(items: list[Any], depth: int) -> list[Any]:
    out: list[Any] = []
    for x in items:
        if type(x) is list and depth > 0:
            out.extend(_flat(x, depth - 1))
        else:
            out.append(x)
    takes(100 + 8 * grown(len(out)))
    return out


def _splice(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    n = len(items)
    start = _at(to_int(arg(args, 0)), n)
    count = n - start if len(args) == 1 else min(max(0, to_int(arg(args, 1))), n - start)
    taken = items[start:start + count] if args else []
    if args:
        items[start:start + count] = args[2:]
    return taken


def _push(run: Any, items: list[Any], args: list[Any]) -> int:
    items.extend(args)
    grown(len(items))
    return len(items)


def _unshift(run: Any, items: list[Any], args: list[Any]) -> int:
    items[:0] = args
    return len(items)


def _find(run: Any, items: list[Any], args: list[Any], *, index: bool = False, last: bool = False) -> Any:
    fn = _fn(args, "find")
    order = range(len(items) - 1, -1, -1) if last else range(len(items))
    for i in order:
        if truthy(fn.call(run, undefined, [items[i], i, items])):
            return i if index else items[i]
    return -1 if index else undefined


def _has(items: list[Any], value: Any) -> bool:
    return any(same(x, value) or x != x and value != value for x in items)


def _place_of(run: Any, items: list[Any], args: list[Any]) -> int:
    value = arg(args, 0)
    return next((i for i in range(max(0, _at(to_int(arg(args, 1)), len(items))), len(items)) if same(items[i], value)),
                -1)


def _fill(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    n = len(items)
    for i in range(_at(to_int(arg(args, 1)), n), _at(to_int(arg(args, 2), n), n)):
        items[i] = arg(args, 0)
    return items


def _key(value: Any) -> Any:
    """What two equal values have in common, to find those that repeat."""
    if isinstance(value, (dict, list, Thing)):
        return to_json(None, value)
    return type(value).__name__ if value is None or value is undefined else (isinstance(value, bool), value)


def _unique(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    names = [to_str(a) for a in args if isinstance(a, str)] or [to_str(x) for a in args if isinstance(a,
                                                                                                      list) for x in a]
    seen, out = set(), []
    for x in items:
        k = tuple(_key(fields(x).get(n)) for n in names) if names else _key(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def _numbers(items: list[Any]) -> list[Any]:
    found = []
    for x in items:
        n = to_num(x)
        if n != n or isinstance(x, (dict, list)):
            raise error("TypeError", f"{to_str(x)[:60]!r} is not a number")
        found.append(n)
    return found


def _sum(items: list[Any]) -> Any:
    out: Any = 0
    for n in _numbers(items):
        out += n
    return norm(out)


def _pluck(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    names = [to_str(a) for a in args]
    if not names:
        return list(items)
    if len(names) == 1:
        return [fields(x)[names[0]] for x in items if names[0] in fields(x)]
    return [{n: fields(x)[n] for n in names if n in fields(x)} for x in items]


def _compact(value: Any) -> Any:
    def empty(v: Any) -> bool:
        return v is None or v is undefined or v == "" and isinstance(v,
                                                                     str) or v == "nil" or v == {} and type(v) is dict
    if isinstance(value, dict):
        return {k: _compact(v) if isinstance(v, dict) else v for k, v in value.items() if not empty(v)}
    return [_compact(x) if isinstance(x, dict) else x for x in value if not empty(x)]


def _chunk(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    n = max(1, to_int(arg(args, 0)))
    return [items[i:i + n] for i in range(0, len(items), n)]


def _joined(run: Any, items: list[Any], args: list[Any]) -> str:
    sep = "," if arg(args, 0) is undefined else to_str(args[0])
    return glued(sep, ["" if nullish(x) else to_str(x) for x in items])


def _join_fields(run: Any, items: list[Any], args: list[Any]) -> dict[str, Any]:
    name, value = to_str(arg(args, 0)), to_str(arg(args, 1))
    return {to_str(fields(x)[name]): fields(x)[value] for x in items if name in fields(x) and value in fields(x)}


def _renamed(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    names = {to_str(a): to_str(b) for a, b in zip(args[::2], args[1::2])}
    return [{names.get(k, k): v for k, v in x.items()} if isinstance(x, dict) else x for x in items]


def _merged(run: Any, items: list[Any], args: list[Any]) -> Any:
    if args and isinstance(args[0], list):
        return [{**fields(b), **fields(a)} for a, b in zip(items, args[0])]
    out: dict[str, Any] = {}
    for x in items:
        out.update(fields(x))
    return out


def _with(run: Any, items: list[Any], args: list[Any]) -> list[Any]:
    out = list(items)
    out[to_int(arg(args, 0))] = arg(args, 1)
    return out


LIST: dict[str, Method] = {
    "at": lambda r, x, a: x[to_int(arg(a, 0))] if -len(x) <= to_int(arg(a, 0)) < len(x) else undefined,
    "concat": lambda r, x, a: x + [z for y in a for z in (y if type(y) is list else [y])],
    "entries": lambda r, x, a: Iterator([[i, v] for i, v in enumerate(x)]),
    "every": lambda r, x, a: all(truthy(v) for _, v in _each(r, x, a, "every")),
    "fill": _fill,
    "filter": lambda r, x, a: [e for e, v in _each(r, x, a, "filter") if truthy(v)],
    "find": _find, "findIndex": lambda r, x, a: _find(r, x, a, index=True),
    "findLast": lambda r, x, a: _find(r, x, a, last=True),
    "findLastIndex": lambda r, x, a: _find(r, x, a, index=True, last=True),
    "flat": lambda r, x, a: _flat(x, min(100, to_int(arg(a, 0), 1))),
    "flatMap": lambda r, x, a: _flat([v for _, v in _each(r, x, a, "flatMap")], 1),
    "forEach": lambda r, x, a: [None for _ in _each(r, x, a, "forEach")] and undefined or undefined,
    "includes": lambda r, x, a: _has(x, arg(a, 0)), "indexOf": _place_of,
    "join": _joined, "keys": lambda r, x, a: Iterator(list(range(len(x)))),
    "lastIndexOf": lambda r, x, a: next((i for i in range(len(x) - 1, -1, -1) if same(x[i], arg(a, 0))), -1),
    "map": lambda r, x, a: [v for _, v in _each(r, x, a, "map")],
    "pop": lambda r, x, a: x.pop() if x else undefined, "push": _push, "reduce": _reduce,
    "reduceRight": lambda r, x, a: _reduce(r, x, a, right=True),
    "reverse": lambda r, x, a: (x.reverse(), x)[1], "shift": lambda r, x, a: x.pop(0) if x else undefined,
    "slice": lambda r, x, a: x[_at(to_int(arg(a, 0)), len(x)):_at(to_int(arg(a, 1), len(x)), len(x))],
    "some": lambda r, x, a: any(truthy(v) for _, v in _each(r, x, a, "some")),
    "sort": _sort, "splice": _splice, "toLocaleString": _joined, "toReversed": lambda r, x, a: x[::-1],
    "toSorted": _sorted, "toSpliced": lambda r, x, a: (_splice(r, y := list(x), a), y)[1],
    "toString": lambda r, x, a: to_str(x), "unshift": _unshift, "values": lambda r, x, a: Iterator(list(x)),
    "valueOf": lambda r, x, a: x, "with": _with,
    # the short ones
    "append": lambda r, x, a: x + a, "average": lambda r, x, a: norm(_sum(x) / len(x)) if x else 0, "chunk": _chunk,
    "compact": lambda r, x, a: _compact(x),
    "difference": lambda r, x, a: [v for v in x if _key(v) not in {_key(y) for y in arg(a, 0, [])}],
    "first": lambda r, x, a: x[0] if x else undefined,
    "intersection": lambda r, x, a: _unique(r, [v for v in x if _key(v) in {_key(y) for y in arg(a, 0, [])}], []),
    "isEmpty": lambda r, x, a: not x, "isNotEmpty": lambda r, x, a: bool(x),
    "last": lambda r, x, a: x[-1] if x else undefined, "max": lambda r, x, a: max(_numbers(x)) if x else undefined,
    "merge": _merged, "mergeIntoObject": lambda r, x, a: _merged(r, x, []),
    "min": lambda r, x, a: min(_numbers(x)) if x else undefined, "pluck": _pluck,
    "randomItem": lambda r, x, a: random.choice(x) if x else undefined, "removeDuplicates": _unique,
    "renameKeys": _renamed, "smartJoin": _join_fields, "sum": lambda r, x, a: _sum(x),
    "toJsonString": lambda r, x, a: to_json(r, x), "union": lambda r, x, a: _unique(r, x + list(arg(a, 0, [])), []),
    "unique": _unique,
}


# -- objects -----------------------------------------------------------------------------------------------------------
def _without(run: Any, d: dict[str, Any], args: list[Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in [to_str(a) for a in args]}


OBJECT: dict[str, Method] = {
    "hasOwnProperty": lambda r, d, a: prop_name(arg(a, 0)) in d, "toString": lambda r, d, a: "[object Object]",
    "valueOf": lambda r, d, a: d, "toLocaleString": lambda r, d, a: "[object Object]",
    "propertyIsEnumerable": lambda r, d, a: prop_name(arg(a, 0)) in d,
    "compact": lambda r, d, a: _compact(d), "hasField": lambda r, d, a: prop_name(arg(a, 0)) in d,
    "isEmpty": lambda r, d, a: not d, "isNotEmpty": lambda r, d, a: bool(d),
    "keepFieldsContaining": lambda r, d, a: {k: v for k, v in d.items() if isinstance(v,
                                                                                      str) and to_str(arg(a, 0)) in v},
    "keys": lambda r, d, a: own_keys(d), "merge": lambda r, d, a: {**fields(arg(a, 0)), **d}, "removeField": _without,
    "removeFieldsContaining": lambda r, d, a: {k: v for k, v in d.items()
                                               if not (isinstance(v, str) and to_str(arg(a, 0)) in v)},
    "toJsonString": lambda r, d, a: to_json(r, d),
    "urlEncode": lambda r, d, a: urlencode([(k, to_str(v)) for k, v in d.items()], quote_via=quote_plus),
    "values": lambda r, d, a: [d[k] for k in own_keys(d)],
}


# -- numbers -----------------------------------------------------------------------------------------------------------
_WIDE = Context(prec=450)  # digits: of the largest number with as many after its point as may be asked for


def _exact(x: Any, digits: int) -> Decimal:
    return Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP, context=_WIDE)


def _fixed(run: Any, x: Any, args: list[Any]) -> str:
    digits = to_int(arg(args, 0))
    if not 0 <= digits <= 100:
        raise error("RangeError", "toFixed() digits argument must be between 0 and 100")
    if x != x or abs(x) >= 1e21:
        return num_str(x)
    made = str(_exact(abs(x), digits))
    return ("-" if x < 0 else "") + (f"{Decimal(made):f}")


def _based(run: Any, x: Any, args: list[Any]) -> str:
    base = to_int(arg(args, 0), 10)
    if not 2 <= base <= 36:
        raise error("RangeError", "toString() radix must be between 2 and 36")
    if base == 10 or x != x or x in (math.inf, -math.inf):
        return num_str(x)
    signs = "0123456789abcdefghijklmnopqrstuvwxyz"
    n, frac, out = int(abs(x)), abs(x) - int(abs(x)), ""
    while n:
        n, d = divmod(n, base)
        out = signs[d] + out
    out = out or "0"
    if frac:
        out += "."
        delta = max(0.5 * (math.nextafter(abs(x), math.inf) - abs(x)), 5e-324)
        while True:
            frac *= base
            delta *= base
            d = int(frac)
            out += signs[d]
            frac -= d
            if frac > 0.5 or frac == 0.5 and d & 1:
                if frac + delta > 1:
                    return ("-" if x < 0 else "") + _carried(out, base, signs)
            if frac < delta:
                break
    return ("-" if x < 0 else "") + out


def _carried(text: str, base: int, signs: str) -> str:
    """A fraction rounded up in its last place."""
    whole, _, frac = text.partition(".")
    digits = [signs.index(c) for c in frac]
    while digits:
        if digits[-1] + 1 < base:
            digits[-1] += 1
            return whole + "." + "".join(signs[d] for d in digits)
        digits.pop()
    return _based(None, int(whole, base) + 1, [base])


def _precise(run: Any, x: Any, args: list[Any]) -> str:
    if arg(args, 0) is undefined or x != x:
        return num_str(x)
    p = to_int(args[0])
    if x == 0:
        return "0" + ("." + "0" * (p - 1) if p > 1 else "")
    e = math.floor(math.log10(abs(x)))
    d = _exact(abs(x), p - 1 - e)
    if d >= Decimal(10) ** (e + 1):
        e += 1
        d = _exact(abs(x), p - 1 - e)
    sign = "-" if x < 0 else ""
    if e < -6 or e >= p:
        m = f"{d.scaleb(-e):f}"
        return f"{sign}{m}e{'+' if e >= 0 else '-'}{abs(e)}"
    return f"{sign}{d:f}"


def _rounded(run: Any, x: Any, args: list[Any]) -> Any:
    digits = to_int(arg(args, 0))
    return norm(math.floor(x * 10 ** digits + 0.5) / 10 ** digits) if digits else _round(x)


def _round(x: Any) -> Any:
    return x if type(x) is int or x != x or x in (math.inf, -math.inf) else norm(float(math.floor(x + 0.5))) \
        if abs(x) < 2 ** 52 and x != 0.49999999999999994 else x if x != 0.49999999999999994 else 0


def _floor(fn: Callable[[float], int]) -> Callable[[Any], Any]:
    return lambda x: x if type(x) is int or x != x or x in (math.inf, -math.inf) else norm(fn(x))


NUMBER: dict[str, Method] = {
    "toFixed": _fixed, "toString": _based, "toPrecision": _precise, "valueOf": lambda r, x, a: x,
    "toLocaleString": lambda r, x, a: number_text(x, arg(a, 0), arg(a, 1), r.locale),
    "toExponential": lambda r, x, a: re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{x:.{to_int(arg(a, 0), 6)}e}"),
    # the short ones
    "abs": lambda r, x, a: abs(x), "ceil": lambda r, x, a: _floor(math.ceil)(x),
    "floor": lambda r, x, a: _floor(math.floor)(x), "round": _rounded,
    "format": lambda r, x, a: number_text(x, arg(a, 0), arg(a, 1), r.locale),
    "isEmpty": lambda r, x, a: False, "isNotEmpty": lambda r, x, a: True,
    "isEven": lambda r, x, a: x % 2 == 0, "isOdd": lambda r, x, a: x % 2 == 1,
    "isInteger": lambda r, x, a: type(x) is int, "toBoolean": lambda r, x, a: x != 0,
    "toDateTime": lambda r, x, a: _moment(r, x, a), "toFloat": lambda r, x, a: x, "toInt": _rounded,
    "toNumber": lambda r, x, a: x, "toJsonString": lambda r, x, a: num_str(x),
}
BOOL: dict[str, Method] = {
    "toLocaleString": lambda r, x, a: to_str(x),
    "toString": lambda r, x, a: to_str(x), "valueOf": lambda r, x, a: x, "toBoolean": lambda r, x, a: x,
    "isEmpty": lambda r, x, a: False, "isNotEmpty": lambda r, x, a: True, "toJsonString": lambda r, x, a: to_str(x),
    **{n: (lambda r, x, a: int(x)) for n in ("toNumber", "toInt", "toFloat")},
}


for _table in (TEXT, LIST, NUMBER, BOOL):  # what every value can be asked
    _table.setdefault("hasOwnProperty", lambda r, x, a: prop_name(arg(a, 0)) in fields(x))
    _table.setdefault("toLocaleString", lambda r, x, a: to_str(x))


def _list_text(run: Any, items: list[Any], args: list[Any]) -> str:
    """``[1234.5, date].toLocaleString('de-DE')``: each element written the way of the country."""
    said = []
    for v in items:
        table = LIST if isinstance(v, list) else {str: TEXT, dict: OBJECT, bool: BOOL, int: NUMBER,
                                                  float: NUMBER}.get(type(v))
        how = table["toLocaleString"] if table else getattr(v, "METHODS", {}).get("toLocaleString")
        said.append("" if nullish(v) else to_str(how(run, v, args)) if how else to_str(v))
    return ",".join(said)


LIST["toLocaleString"] = _list_text
_NATIVE = set("""
    abs at ceil floor round merge keys values valueOf toString toLocaleString hasOwnProperty concat entries every
    fill filter find findIndex findLast findLastIndex flat flatMap forEach includes indexOf join lastIndexOf map
    pop push reduce reduceRight reverse shift slice some sort splice toReversed toSorted toSpliced unshift with
    charAt charCodeAt codePointAt endsWith localeCompare match matchAll normalize padEnd padStart repeat replace
    replaceAll search split startsWith substr substring toLocaleLowerCase toLocaleUpperCase toLowerCase toUpperCase
    trim trimEnd trimStart propertyIsEnumerable toFixed toPrecision toExponential format min max first last sum
    union intersection difference
""".split())
SHORT = frozenset(n for table in (TEXT, LIST, OBJECT, NUMBER, BOOL) for n in table
                  if n not in _NATIVE)  # ours, not JavaScript's


# -- maps and sets -----------------------------------------------------------------------------------------------------
class Map(Thing):
    kind = "Map"

    def __init__(self, pairs: Any = ()) -> None:
        self.d: dict[Any, tuple[Any, Any]] = {}
        for p in pairs:
            self.d[self.key(p[0])] = (p[0], p[1])

    @staticmethod
    def key(v: Any) -> Any:
        """Lists and objects are themselves, not what is in them; a number is one whatever it is written as."""
        if isinstance(v, (dict, list, Thing)):
            return ("id", id(v))
        return "nan" if v != v else (type(v) is str, isinstance(v, bool), v)

    def each(self) -> list[Any]:
        return [[k, v] for k, v in self.d.values()]

    def plain(self) -> Any:
        return {}


def _map_set(run: Any, m: Map, args: list[Any]) -> Map:
    m.d[m.key(arg(args, 0))] = (arg(args, 0), arg(args, 1))
    return m


def _map_get(run: Any, m: Map, args: list[Any]) -> Any:
    return m.d.get(m.key(arg(args, 0)), (None, undefined))[1]


def _for_each(run: Any, m: Any, args: list[Any]) -> Any:
    fn = _fn(args, "forEach")
    for k, v in list(m.d.values()):
        fn.call(run, undefined, [v, k, m])
    return undefined


Map.GETTERS = {"size": lambda m: len(m.d)}
Map.METHODS = {
    "get": _map_get, "set": _map_set, "has": lambda r, m, a: m.key(arg(a, 0)) in m.d,
    "delete": lambda r, m, a: m.d.pop(m.key(arg(a, 0)), None) is not None, "forEach": _for_each,
    "clear": lambda r, m, a: m.d.clear() or undefined, "entries": lambda r, m, a: Iterator(m.each()),
    "keys": lambda r, m, a: Iterator([k for k, _ in m.d.values()]),
    "values": lambda r, m, a: Iterator([v for _, v in m.d.values()]),
}


class Set(Map):
    kind = "Set"

    def __init__(self, items: Any = ()) -> None:
        self.d = {self.key(x): (x, x) for x in items}

    def each(self) -> list[Any]:
        return [k for k, _ in self.d.values()]


def _set_of(run: Any, value: Any) -> list[Any]:
    return list(iterate(value))


Set.METHODS = {
    **Map.METHODS, "add": lambda r, m, a: (m.d.setdefault(m.key(arg(a, 0)), (arg(a, 0), arg(a, 0))), m)[1],
    "values": lambda r, m, a: Iterator(m.each()), "entries": lambda r, m, a: Iterator([[x, x] for x in m.each()]),
    "union": lambda r, m, a: Set(m.each() + _set_of(r, arg(a, 0))),
    "intersection": lambda r, m, a: Set([x for x in m.each() if arg(a, 0).key(x) in arg(a, 0).d]),
    "difference": lambda r, m, a: Set([x for x in m.each() if arg(a, 0).key(x) not in arg(a, 0).d]),
    "isSubsetOf": lambda r, m, a: all(k in arg(a, 0).d for k in m.d),
}


# -- bytes, addresses, hashes ------------------------------------------------------------------------------------------
class Buffer(Thing):
    kind = "Buffer"

    def __init__(self, data: bytes) -> None:
        self.data = data

    def each(self) -> list[int]:
        return list(self.data)

    def get(self, key: str) -> Any:
        return self.data[int(key)] if key.isdigit() and int(key) < len(self.data) else super().get(key)

    def text(self, how: str = "utf8") -> str:
        how = how.lower().replace("-", "")
        if how == "base64":
            return base64.b64encode(self.data).decode()
        if how == "base64url":
            return base64.urlsafe_b64encode(self.data).decode().rstrip("=")
        if how == "hex":
            return self.data.hex()
        return self.data.decode({"latin1": "latin-1", "binary": "latin-1", "ascii": "latin-1", "utf16le": "utf-16-le",
                                 "ucs2": "utf-16-le"}.get(how, "utf-8"), "replace")

    def string(self) -> str:
        return self.text()

    def plain(self) -> Any:
        return {"type": "Buffer", "data": list(self.data)}


def bytes_of(value: Any, how: str = "utf8") -> bytes:
    if isinstance(value, Buffer):
        return value.data
    if isinstance(value, list):
        return bytes(int32(x) & 255 for x in value)
    text, how = to_str(value), how.lower().replace("-", "")
    if how in ("base64", "base64url"):
        return _from64(text)
    if how == "hex":
        return bytes.fromhex(re.match(r"(?:[0-9a-fA-F]{2})*", text).group())  # type: ignore[union-attr]
    return text.encode({"latin1": "latin-1", "binary": "latin-1", "ascii": "latin-1", "utf16le": "utf-16-le"}.get(
        how, "utf-8"), "replace")


Buffer.GETTERS = {"length": lambda b: len(b.data), "byteLength": lambda b: len(b.data)}
Buffer.METHODS = {
    "toString": lambda r, b, a: b.text(to_str(arg(a, 0, "utf8"))),
    "slice": lambda r, b, a: Buffer(b.data[_at(to_int(arg(a, 0)), len(b.data)):_at(to_int(arg(a, 1), len(b.data)),
                                                                                  len(b.data))]),
    "equals": lambda r, b, a: b.data == bytes_of(arg(a, 0)), "toJSON": lambda r, b, a: b.plain(),
    "includes": lambda r, b, a: bytes_of(arg(a, 0)) in b.data,
}
Buffer.METHODS["subarray"] = Buffer.METHODS["slice"]


class Hash(Thing):
    kind = "Hash"

    def __init__(self, made: Any) -> None:
        self.made = made


def _digest(run: Any, h: Hash, args: list[Any]) -> Any:
    made = Buffer(h.made.digest())
    return made if arg(args, 0) is undefined else made.text(to_str(args[0]))


Hash.METHODS = {"update": lambda r, h, a: (h.made.update(bytes_of(arg(a, 0), to_str(arg(a, 1, "utf8")))), h)[1],
                "digest": _digest}


def _hashing(name: Any) -> str:
    name = to_str(name).lower().replace("-", "")
    if name not in ("md5", "sha1", "sha224", "sha256", "sha384", "sha512"):
        raise error("Error", f"Digest method not supported: {name}")
    return name


CRYPTO = {
    "createHash": Native(lambda r, a: Hash(hashlib.new(_hashing(arg(a, 0)))), "createHash"),
    "createHmac": Native(lambda r, a: Hash(hmac.new(bytes_of(arg(a, 1)), digestmod=_hashing(arg(a, 0)))), "createHmac"),
    "randomUUID": Native(lambda r, a: str(uuid.uuid4()), "randomUUID"),
    "randomBytes": Native(lambda r, a: Buffer(random.randbytes(min(1 << 20, to_int(arg(a, 0))))), "randomBytes"),
    "randomInt": Native(lambda r, a: random.randrange(*[to_int(x) for x in a[:2]]), "randomInt"),
}


class Query(Thing):
    kind = "URLSearchParams"

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self.pairs = pairs

    def each(self) -> list[Any]:
        return [[k, v] for k, v in self.pairs]

    def string(self) -> str:
        return "&".join(f"{_formed(k)}={_formed(v)}" for k, v in self.pairs)

    def set(self, name: str, value: str) -> None:
        at = next((i for i, (k, _) in enumerate(self.pairs) if k == name), None)
        self.pairs[:] = [(k, v) for i, (k, v) in enumerate(self.pairs) if k != name or i == at]
        if at is None:
            self.pairs.append((name, value))
        else:
            self.pairs[next(i for i, (k, _) in enumerate(self.pairs) if k == name)] = (name, value)


def _formed(text: str) -> str:
    return quote(text, safe="*-._ ", errors="replace").replace(" ", "+").replace("~", "%7E")


def _query(run: Any, args: list[Any]) -> Query:
    v = arg(args, 0)
    if nullish(v):
        return Query([])
    if isinstance(v, str):
        return Query(parse_qsl(v.lstrip("?"), keep_blank_values=True))
    if isinstance(v, (list, Query, Map)):
        return Query([(to_str(k), to_str(x)) for k, x in (list(iterate(p)) for p in iterate(v))])
    return Query([(k, to_str(x)) for k, x in fields(v).items()])


Query.METHODS = {
    "get": lambda r, q, a: next((v for k, v in q.pairs if k == to_str(arg(a, 0))), None),
    "getAll": lambda r, q, a: [v for k, v in q.pairs if k == to_str(arg(a, 0))],
    "has": lambda r, q, a: any(k == to_str(arg(a, 0)) for k, _ in q.pairs),
    "set": lambda r, q, a: q.set(to_str(arg(a, 0)), to_str(arg(a, 1))) or undefined,
    "append": lambda r, q, a: q.pairs.append((to_str(arg(a, 0)), to_str(arg(a, 1)))) or undefined,
    "delete": lambda r, q, a: q.pairs.__setitem__(slice(None), [p for p in q.pairs if p[0] != to_str(arg(a, 0))])
    or undefined,
    "toString": lambda r, q, a: q.string(), "entries": lambda r, q, a: Iterator(q.each()),
    "keys": lambda r, q, a: Iterator([k for k, _ in q.pairs]), "values": lambda r, q,
    a: Iterator([v for _, v in q.pairs]),
    "forEach": lambda r, q, a: [r.call(a[0], undefined, [v, k, q]) for k, v in list(q.pairs)] and undefined
    or undefined,
}


class Address(Thing):
    kind = "URL"

    def __init__(self, text: str) -> None:
        m = re.fullmatch(r"([a-zA-Z][\w+.\-]*):(?://(?:([^/?#@]*)@)?([^/?#:]*)(?::(\d+))?)?([^?#]*)(\?[^#]*)?(#.*)?",
                         text.strip())
        if not m or m.group(1).lower() in ("http", "https") and not m.group(3):
            raise error("TypeError", "Invalid URL")
        scheme = m.group(1).lower()
        port = m.group(4) or ""
        self.parts: dict[str, Any] = {
            "protocol": scheme + ":", "username": (m.group(2) or "").partition(":")[0],
            "password": (m.group(2) or "").partition(":")[2], "hostname": (m.group(3) or "").lower(),
            "port": "" if port == {"http": "80", "https": "443"}.get(scheme) else port,
            "pathname": quote(m.group(5), safe="/%:@!$&'()*+,;=-._~") or ("/" if m.group(3) else ""),
            "hash": (m.group(7) or "") if m.group(7) != "#" else ""}
        self.raw = (m.group(6) or "").replace(" ", "%20") if m.group(6) != "?" else ""
        self.query = Query(parse_qsl(self.raw.lstrip("?"), keep_blank_values=True))
        self.was = self.query.string()

    def search(self) -> str:
        made = self.query.string()
        return self.raw if made == self.was else "?" + made if made else ""

    def host(self) -> str:
        return self.parts["hostname"] + (":" + self.parts["port"] if self.parts["port"] else "")

    def string(self) -> str:
        p = self.parts
        who = f"{p['username']}{':' + p['password'] if p['password'] else ''}@" if p["username"] else ""
        marks = "//" if p["hostname"] else ""
        return f"{p['protocol']}{marks}{who}{self.host()}{p['pathname']}{self.search()}{p['hash']}"

    def plain(self) -> Any:
        return self.string()

    def get(self, key: str) -> Any:
        return self.parts[key] if key in self.parts else super().get(key)

    def put(self, key: str, value: Any) -> None:
        if key in self.parts:
            self.parts[key] = to_str(value)
        elif key == "search":
            self.raw = "?" + to_str(value).lstrip("?")
            self.query = Query(parse_qsl(self.raw[1:], keep_blank_values=True))
            self.was = self.query.string()


Address.GETTERS = {"href": lambda u: u.string(), "search": lambda u: u.search(), "searchParams": lambda u: u.query,
                   "host": lambda u: u.host(), "origin": lambda u: f"{u.parts['protocol']}//{u.host()}"}
Address.METHODS = {"toString": lambda r, u, a: u.string(), "toJSON": lambda r, u, a: u.string()}


def _address(run: Any, args: list[Any]) -> Address:
    text, base = to_str(arg(args, 0)), arg(args, 1)
    if base is not undefined and not re.match(r"[a-zA-Z][\w+.\-]*:", text):
        from urllib.parse import urljoin
        text = urljoin(to_str(base), text)
    return Address(text)


# -- the names that are always there -----------------------------------------------------------------------------------
def _json_parse(run: Any, args: list[Any]) -> Any:
    value, change = from_json(to_str(arg(args, 0))), arg(args, 1)
    if not isinstance(change, Callable_):
        return value

    def walk(holder: Any, key: Any) -> Any:
        v = holder[key]
        if isinstance(v, (dict, list)):
            for k in (own_keys(v) if isinstance(v, dict) else range(len(v))):
                made = walk(v, k)
                if made is undefined and isinstance(v, dict):
                    del v[k]
                else:
                    v[k] = made
        return run.call(change, holder, [prop_name(key), v])
    return walk({"": value}, "")


def _array(run: Any, args: list[Any]) -> list[Any]:
    if len(args) == 1 and isinstance(args[0], (int, float)) and not isinstance(args[0], bool):
        if type(args[0]) is not int or args[0] < 0:
            raise error("RangeError", "Invalid array length")
        takes(8 * grown(args[0]))
        return [undefined] * args[0]
    return list(args)


def _array_from(run: Any, args: list[Any]) -> list[Any]:
    v, fn = arg(args, 0), arg(args, 1)
    if type(v) is dict:
        n = to_int(v.get("length", 0))
        takes(8 * grown(n))
        items = [v.get(str(i), undefined) for i in range(max(0, n))]
    elif nullish(v):
        raise error("TypeError", f"{to_str(v)} is not iterable")
    else:
        items = list(iterate(v)) if not isinstance(v, (int, float)) else []
    return [run.call(fn, undefined, [x, i]) for i, x in enumerate(items)] if fn is not undefined else items


def _assign(run: Any, args: list[Any]) -> Any:
    into = arg(args, 0)
    for more in args[1:]:
        if isinstance(into, dict):
            into.update(fields(more))
        elif isinstance(into, Thing):
            for k, v in fields(more).items():
                into.put(k, v)
    return into


def _grouped(run: Any, args: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, x in enumerate(iterate(arg(args, 0))):
        out.setdefault(prop_name(run.call(arg(args, 1), undefined, [x, i])), []).append(x)
    return out


def _parse_int(run: Any, args: list[Any]) -> Any:
    text, base = to_str(arg(args, 0)).strip(_BLANK), to_int(arg(args, 1))
    sign = -1 if text[:1] == "-" else 1
    text = text.lstrip("+-") if text[:1] in "+-" else text
    if text[:2].lower() == "0x" and base in (0, 16):
        text, base = text[2:], 16
    base = base or 10
    digits = 0
    n = 0
    for c in text.lower():
        d = "0123456789abcdefghijklmnopqrstuvwxyz".find(c)
        if d < 0 or d >= base:
            break
        n, digits = n * base + d, digits + 1
    return norm(sign * n) if digits else math.nan


def _parse_float(run: Any, args: list[Any]) -> Any:
    m = re.match(r"[+-]?(?:Infinity|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", to_str(arg(args, 0)).strip(_BLANK))
    return to_num(m.group()) if m else math.nan


def _error_type(name: str) -> Native:
    def made(run: Any, args: list[Any]) -> ErrorThing:
        out = ErrorThing(name, "" if arg(args, 0) is undefined else to_str(args[0]))
        more = arg(args, 1)
        if isinstance(more, dict) and "cause" in more:
            out.put("cause", more["cause"])
        return out
    return Native(made, name, None, made)


def _promise(run: Any, args: list[Any]) -> Promise:
    """``new Promise((resolve, reject) => …)``: the first of the two that is called says what it comes to."""
    made, said = Promise(), []

    def say(value: Any = undefined, failed: Any = None) -> Any:
        if not said:
            said.append(True)
            made.value, made.failed = (value.value, value.failed) if isinstance(value, Promise) else (value, failed)
        return undefined
    try:
        run.call(arg(args, 0), undefined, [Native(lambda r, a: say(arg(a, 0)), "resolve"),
                                           Native(lambda r, a: say(failed=Thrown(arg(a, 0))), "reject")])
    except Thrown as exc:
        say(failed=exc)
    return made


def _all_of(run: Any, args: list[Any]) -> Promise:
    return promised(lambda: [awaited(x) for x in iterate(arg(args, 0))])


def _settled(run: Any, args: list[Any]) -> Promise:
    return Promise([{"status": "rejected", "reason": x.failed.value} if isinstance(x, Promise) and x.failed else
                    {"status": "fulfilled", "value": awaited(x)} for x in iterate(arg(args, 0))])


def _first_good(run: Any, args: list[Any]) -> Promise:
    for x in iterate(arg(args, 0)):
        if not (isinstance(x, Promise) and x.failed):
            return Promise(awaited(x))
    return Promise(failed=error("AggregateError", "All promises were rejected"))


def _decoded(text: str) -> str:
    try:
        if re.search(r"%(?![0-9a-fA-F]{2})", text):
            raise ValueError
        return unquote(text, errors="strict")
    except ValueError:
        raise error("URIError", "URI malformed") from None


def _units(char: str) -> list[int]:
    raw = char.encode("utf-16-be", "surrogatepass")
    return [raw[i] << 8 | raw[i + 1] for i in range(0, len(raw), 2)]


def _raw_text(run: Any, args: list[Any]) -> str:
    texts = args[0].fields["raw"] if isinstance(arg(args, 0), Listing) else iterate(fields(arg(args, 0)).get("raw", []))
    return "".join(x + to_str(arg(args, i + 1, "")) for i, x in enumerate(texts))


def _later(run: Any, args: list[Any]) -> int:
    """``setTimeout``: at once; a pause is a step of the process, not of a program."""
    if isinstance(arg(args, 0), Callable_):
        run.call(args[0], undefined, args[2:])
    return 0


def _log(run: Any, args: list[Any]) -> Any:
    if len(run.logs) < 200:
        run.logs.append(" ".join(x if isinstance(x, str) else to_str(to_json(run, x)) if isinstance(x, (dict, list))
                                 else to_str(x) for x in args)[:2000])
    return undefined


def _copied(value: Any) -> Any:
    if type(value) is dict:
        return {k: _copied(v) for k, v in value.items()}
    return [_copied(v) for v in value] if type(value) is list else value


def _refused(name: str, why: str) -> Native:
    def f(run: Any, args: list[Any]) -> Any:
        raise error("Error", f"{name} is not here: {why}")
    return Native(f, name, None, f)


def _required(run: Any, args: list[Any]) -> Any:
    name = to_str(arg(args, 0)).removeprefix("node:")
    made = {"crypto": CRYPTO, "buffer": {"Buffer": WORLD["Buffer"]}, "luxon": {"DateTime": WORLD["DateTime"],
            "Duration": WORLD["Duration"]}, "url": {"URL": WORLD["URL"],
                                                    "URLSearchParams": WORLD["URLSearchParams"]}}.get(name)
    if made is None:
        raise error("Error", f"the module {name!r} is not here: a program has no files and no network, and reads "
                             "nothing but what it is given")
    return made


def _math(name: str, fn: Callable[..., Any]) -> Native:
    def f(run: Any, args: list[Any]) -> Any:
        x = [to_num(a) for a in args] or [math.nan]
        if any(v != v for v in x):
            return math.nan
        try:
            return norm(fn(*x))
        except (ValueError, ZeroDivisionError):
            return math.nan
        except OverflowError:
            return math.inf
    return Native(f, name)


def _of_all(name: str, fn: Callable[..., Any], empty: float) -> Native:
    return Native(lambda r, a: (math.nan if any(x != x for x in xs) else fn(xs)) if (xs := [to_num(x) for x in a])
                  else empty, name)


def _imul(a: Any, b: Any) -> int:
    return int32(int32(a) * int32(b))


def _root(x: float, by: float) -> float:
    return math.copysign(abs(x) ** by, x)


MATH: dict[str, Any] = {
    "PI": math.pi, "E": math.e, "LN2": math.log(2), "LN10": math.log(10), "SQRT2": math.sqrt(2),
    "SQRT1_2": math.sqrt(.5),
    "LOG2E": 1 / math.log(2), "LOG10E": 1 / math.log(10),
    "random": Native(lambda r, a: random.random(), "random"), "max": _of_all("max", max, -math.inf),
    "min": _of_all("min", min, math.inf), "round": _math("round", _round), "floor": _math("floor", _floor(math.floor)),
    "ceil": _math("ceil", _floor(math.ceil)), "trunc": _math("trunc", _floor(math.trunc)), "abs": _math("abs", abs),
    "sign": _math("sign", lambda x: (x > 0) - (x < 0)), "sqrt": _math("sqrt", math.sqrt),
    "cbrt": _math("cbrt", lambda x: round(_root(x, 1 / 3)) if round(_root(x, 1 / 3)) ** 3 == x else _root(x, 1 / 3)),
    "pow": _math("pow", lambda a, b: float(a) ** b if b < 0 or type(a) is float or abs(b) > 64 else a ** b),
    "log": _math("log", lambda x: -math.inf if x == 0 else math.log(x)),
    "log2": _math("log2", lambda x: -math.inf if x == 0 else math.log2(x)),
    "log10": _math("log10", lambda x: -math.inf if x == 0 else math.log10(x)), "log1p": _math("log1p", math.log1p),
    "hypot": _math("hypot", math.hypot), "imul": _math("imul", _imul),
    **{n: _math(n, getattr(math, n)) for n in ("exp", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh",
                                               "cosh",
                                               "tanh")},
}
OBJECTS: dict[str, Any] = {
    "keys": Native(lambda r, a: own_keys(_given(a)), "keys"),
    "values": Native(lambda r, a: [d[k] for k in own_keys(d)] if (d := _given(a)) else [], "values"),
    "entries": Native(lambda r, a: [[k, d[k]] for k in own_keys(d)] if (d := _given(a)) else [], "entries"),
    "assign": Native(_assign, "assign"), "freeze": Native(lambda r, a: arg(a, 0), "freeze"),
    "seal": Native(lambda r, a: arg(a, 0), "seal"), "isFrozen": Native(lambda r, a: False, "isFrozen"),
    "isSealed": Native(lambda r, a: False, "isSealed"),
    "fromEntries": Native(lambda r, a: {prop_name(list(iterate(p))[0]): list(iterate(p))[1]
                                        for p in iterate(arg(a, 0))},
                          "fromEntries"),
    "create": Native(lambda r, a: {**fields(arg(a, 0))}, "create"), "groupBy": Native(_grouped, "groupBy"),
    "hasOwn": Native(lambda r, a: prop_name(arg(a, 1)) in fields(arg(a, 0)), "hasOwn"),
    "is": Native(lambda r, a: same(arg(a, 0), arg(a, 1)) or a[0] != a[0] and a[1] != a[1], "is"),
    "getOwnPropertyNames": Native(lambda r, a: own_keys(_given(a)), "getOwnPropertyNames"),
}


def _given(args: list[Any]) -> dict[str, Any]:
    if nullish(arg(args, 0)):
        raise error("TypeError", "Cannot convert undefined or null to object")
    return fields(args[0])


class _Own(Native):
    """``Object.prototype.hasOwnProperty.call(value, key)``: the way careful programs ask for a field."""

    def call(self, run: Any, this: Any, args: list[Any]) -> Any:
        if self.name == "toString":
            kind = "Null" if this is None else "Array" if isinstance(this, list) else this.kind if isinstance(
                this, Thing) else typeof(this).capitalize()
            return f"[object {kind}]"
        return prop_name(arg(args, 0)) in fields(this)


OBJECTS["prototype"] = {n: _Own(lambda r, a: False, n) for n in ("hasOwnProperty", "toString")}
NUMBERS: dict[str, Any] = {
    "isFinite": Native(lambda r, a: _number(arg(a, 0)) and math.isfinite(a[0]), "isFinite"),
    "isInteger": Native(lambda r, a: _number(arg(a, 0)) and math.isfinite(a[0]) and float(a[0]).is_integer(),
                        "isInteger"),
    "isSafeInteger": Native(lambda r, a: type(arg(a, 0)) is int and abs(a[0]) < 2 ** 53, "isSafeInteger"),
    "isNaN": Native(lambda r, a: _number(arg(a, 0)) and a[0] != a[0], "isNaN"),
    "parseFloat": Native(_parse_float, "parseFloat"), "parseInt": Native(_parse_int, "parseInt"),
    "MAX_SAFE_INTEGER": 2 ** 53 - 1, "MIN_SAFE_INTEGER": 1 - 2 ** 53, "EPSILON": 2.0 ** -52, "MIN_VALUE": 5e-324,
    "MAX_VALUE": 1.7976931348623157e308, "POSITIVE_INFINITY": math.inf, "NEGATIVE_INFINITY": -math.inf, "NaN": math.nan,
}


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pattern_of(run: Any, args: list[Any]) -> Pattern:
    v, flags = arg(args, 0), arg(args, 1)
    if isinstance(v, Pattern):
        return Pattern(v.source, v.flags if flags is undefined else to_str(flags))
    return Pattern("(?:)" if v is undefined else to_str(v), "" if flags is undefined else to_str(flags))


def _function(fn: Callable[[Any, list[Any]], Any], name: str, props: dict[str, Any] | None = None) -> Native:
    """A function that ``new`` calls just the same."""
    return Native(fn, name, props, fn)


_console = {n: Native(_log, n) for n in ("log", "error", "warn", "info", "debug", "table", "trace")}
_promises = {
    "all": Native(_all_of, "all"), "allSettled": Native(_settled, "allSettled"), "any": Native(_first_good, "any"),
    "race": Native(lambda r, a: promised(lambda: awaited(next(iter(iterate(arg(a, 0))), undefined))), "race"),
    "resolve": Native(lambda r, a: promised(lambda: arg(a, 0)), "resolve"),
    "reject": Native(lambda r, a: Promise(failed=Thrown(arg(a, 0))), "reject"),
}
NO_NET = "a program has no network: make the request a step of its own"
WORLD: dict[str, Any] = {
    "NaN": math.nan, "Infinity": math.inf, "undefined": undefined, "JSON": {
        "parse": Native(_json_parse, "parse"),
        "stringify": Native(lambda r, a: to_json(r, arg(a, 0), arg(a, 1), arg(a, 2)), "stringify")},
    "Math": MATH, "console": _console, "Object": _function(lambda r, a: arg(a, 0) if not nullish(arg(a, 0)) else {},
                                                           "Object",
                                                           OBJECTS),
    "Array": _function(_array, "Array", {"isArray": Native(lambda r, a: isinstance(arg(a, 0), list), "isArray"),
                                         "from": Native(_array_from, "from"), "of": Native(lambda r, a: list(a),
                                                                                           "of")}),
    "String": _function(lambda r, a: to_str(a[0]) if a else "", "String", {
        "fromCharCode": Native(lambda r, a: _whole("".join(chr(int32(x) & 0xFFFF) for x in a)), "fromCharCode"),
        "fromCodePoint": Native(lambda r, a: "".join(chr(to_int(x)) for x in a), "fromCodePoint"),
        "raw": Native(_raw_text, "raw")}),
    "Number": _function(lambda r, a: to_num(a[0]) if a else 0, "Number", NUMBERS),
    "Boolean": _function(lambda r, a: truthy(arg(a, 0)), "Boolean"),
    "BigInt": _function(lambda r, a: to_int(arg(a, 0)), "BigInt"),
    "Symbol": Native(lambda r, a: f"Symbol({to_str(arg(a, 0, ''))})", "Symbol"),
    "RegExp": _function(_pattern_of, "RegExp"), "Map": _function(lambda r, a: Map(
        list(iterate(p)) for p in (iterate(a[0]) if a and not nullish(a[0]) else [])), "Map"),
    "Set": _function(lambda r, a: Set(iterate(a[0]) if a and not nullish(a[0]) else []), "Set"),
    "WeakMap": _function(lambda r, a: Map(), "WeakMap"), "WeakSet": _function(lambda r, a: Set(), "WeakSet"),
    "Promise": Native(lambda r, a: undefined, "Promise", _promises, _promise),
    "URL": _function(_address, "URL"), "URLSearchParams": _function(_query, "URLSearchParams"),
    "Buffer": _function(lambda r, a: Buffer(bytes_of(arg(a, 0))), "Buffer", {
        "from": Native(lambda r, a: Buffer(bytes_of(arg(a, 0), to_str(arg(a, 1, "utf8")))), "from"),
        "isBuffer": Native(lambda r, a: isinstance(arg(a, 0), Buffer), "isBuffer"),
        "concat": Native(lambda r, a: Buffer(b"".join(bytes_of(x) for x in iterate(arg(a, 0)))), "concat"),
        "byteLength": Native(lambda r, a: len(bytes_of(arg(a, 0), to_str(arg(a, 1, "utf8")))), "byteLength"),
        "alloc": Native(lambda r, a: (grown(to_int(arg(a, 0))), Buffer(bytes(to_int(arg(a, 0)))))[1], "alloc")}),
    "Date": Native(lambda r, a: dates.JSDate(r.now()).text(r), "Date", {
        "now": Native(lambda r, a: norm(r.now()), "now"), "UTC": Native(dates.utc_ms, "UTC"),
        "parse": Native(lambda r, a: norm(dates.read_ms(to_str(arg(a, 0)), r.zone)), "parse")}, dates.make_date),
    "Intl": {"DateTimeFormat": _function(dates.date_format, "DateTimeFormat"),
             "NumberFormat": _function(dates.number_format, "NumberFormat")},
    "DateTime": Native(lambda r, a: undefined, "DateTime", dates.MOMENTS), "Duration": Native(
        lambda r, a: undefined, "Duration", dates.DURATIONS), "Interval": Native(lambda r, a: undefined, "Interval",
                                                                               dates.INTERVALS),
    "parseInt": Native(_parse_int, "parseInt"), "parseFloat": Native(_parse_float, "parseFloat"),
    "isNaN": Native(lambda r, a: to_num(arg(a, 0)) != to_num(arg(a, 0)), "isNaN"),
    "isFinite": Native(lambda r, a: math.isfinite(to_num(arg(a, 0))), "isFinite"),
    "encodeURIComponent": Native(lambda r, a: _encoded(to_str(arg(a, 0)), _COMPONENT), "encodeURIComponent"),
    "encodeURI": Native(lambda r, a: _encoded(to_str(arg(a, 0)), _URI), "encodeURI"),
    "decodeURIComponent": Native(lambda r, a: _decoded(to_str(arg(a, 0))), "decodeURIComponent"),
    "decodeURI": Native(lambda r, a: _decoded(to_str(arg(a, 0))), "decodeURI"),
    "escape": Native(lambda r, a: re.sub(r"[^A-Za-z0-9@*_+\-./]",
                                         lambda m: f"%{ord(m[0]):02X}" if m[0] < "\u0100" else "".join(
        f"%u{u:04X}" for u in _units(m[0])), to_str(arg(a, 0))), "escape"),
    "unescape": Native(lambda r, a: joined(re.sub(r"%u([0-9a-fA-F]{4})|%([0-9a-fA-F]{2})", lambda m: chr(int(
        m[1] or m[2], 16)), to_str(arg(a, 0)))), "unescape"),
    "btoa": Native(lambda r, a: Buffer(bytes_of(arg(a, 0), "latin1")).text("base64"), "btoa"),
    "atob": Native(lambda r, a: _from64(to_str(arg(a, 0))).decode("latin-1"), "atob"),
    "structuredClone": Native(lambda r, a: _copied(arg(a, 0)), "structuredClone"),
    "setTimeout": Native(_later, "setTimeout"), "setInterval": _refused("setInterval", "a program does not wait"),
    "clearTimeout": Native(lambda r, a: undefined, "clearTimeout"), "crypto": CRYPTO,
    "fetch": _refused("fetch", NO_NET), "require": Native(_required, "require"),
    **{n: _error_type(n) for n in ("Error", "TypeError", "RangeError", "SyntaxError", "ReferenceError", "EvalError",
                                   "URIError")},
}


def _pick(run: Any, args: list[Any]) -> Any:
    return arg(args, 1) if truthy(arg(args, 0)) else arg(args, 2)


def _or_else(run: Any, args: list[Any]) -> Any:
    v = arg(args, 0)
    return arg(args, 1) if nullish(v) or v == "" and isinstance(v, str) or isinstance(v, (list, dict)) and not v else v


def _number_list(run: Any, args: list[Any]) -> list[Any]:
    a, b = to_int(arg(args, 0)), to_int(arg(args, 1))
    takes(8 * grown(abs(a - b)))
    return list(range(a, b + 1)) if a <= b else list(range(a, b - 1, -1))


WORLD.update({
    "$if": Native(_pick, "$if"), "$ifEmpty": Native(_or_else, "$ifEmpty"), "$min": MATH["min"], "$max": MATH["max"],
    "$not": Native(lambda r, a: not truthy(arg(a, 0)), "$not"),
    "$average": Native(lambda r, a: norm(_sum(a) / len(a)) if a else 0, "$average"),
    "numberList": Native(_number_list, "numberList"),
    "zip": Native(lambda r, a: {prop_name(k): v for k, v in zip(iterate(arg(a, 0)), iterate(arg(a, 1)))}, "zip")})
WORLD["globalThis"] = {k: v for k, v in WORLD.items() if k != "globalThis"}
