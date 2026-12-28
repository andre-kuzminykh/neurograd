"""The values of the formula language and what is common to them: what counts as true, how a value reads as text or as a
number, what equals what.

``null`` is None, texts, numbers and booleans are Python's own, a list is a list, an object is a dict. Everything else
(a date, a pattern, a function) is a ``Thing``, whose fields and methods are named one by one: nothing of Python can be
reached from a program.
"""
from __future__ import annotations

import json
import math
import re
import threading
from typing import Any, Callable, Iterable

SAFE = 2 ** 53
_HALF = re.compile("[\ud800-\udfff]")
MAX_SIZE = 20_000_000  # characters of a text, elements of a list
ROOM = 250_000_000  # bytes, or so, that one run may fill in all
here = threading.local()  # ``run``: the run this thread is in


class Undefined:
    __slots__ = ()

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "undefined"

    def __copy__(self) -> "Undefined":
        return self

    def __deepcopy__(self, memo: Any) -> "Undefined":
        return self


undefined = Undefined()


class Limit(RuntimeError):
    """The program went over what it may take: a program cannot catch it."""


class ScriptError(ValueError):
    """The text is not a program this language can read; ``pos`` is where."""

    def __init__(self, message: str, pos: int = 0) -> None:
        super().__init__(message)
        self.pos = pos


def takes(size: int) -> None:
    """``size`` bytes or so that a run fills. It may fill so much in all and no more (``Run.room``): what it has let go of
    counts too, so a program that makes and forgets for ever ends as well."""
    run = getattr(here, "run", None)
    if run is not None:
        run.room -= size
        if run.room < 0:
            raise Limit("the program makes too much data")


def grown(size: int) -> int:
    """The size of one value that is about to be made: characters, or elements of a list."""
    if size > MAX_SIZE:
        raise Limit(f"a value grew over {MAX_SIZE} characters or elements")
    return size


def glued(mark: str, parts: list[str]) -> str:
    """Texts put together."""
    size = grown(sum(map(len, parts)) + len(mark) * len(parts))
    if size > 100:
        takes(size)
    return mark.join(parts)


def joined(text: str) -> str:
    """Halves of a character written as two escapes, made one character."""
    if any("\ud800" <= c <= "\udfff" for c in text):
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return text


class Thrown(RuntimeError):
    """What a program threw, or an error of its own making; ``value`` is what its ``catch`` gets. ``stops``: even where
    a field that is not there counts as empty, this is an error (``toNumber()`` of what is no number)."""

    stops = False

    def __init__(self, value: Any) -> None:
        said = value.told() if isinstance(value, ErrorThing) else to_str(value)
        super().__init__(said.removeprefix("Error: ") or "the program stopped with an error")  # (its words, for a person)
        self.value = value


class Thing:
    """A value with fields and methods of its own. ``METHODS``: name → ``fn(run, self, args)``; ``GETTERS``: name →
    ``fn(self)``; ``props``: what a program put on it."""

    kind = "Object"
    METHODS: dict[str, Callable[..., Any]] = {}
    GETTERS: dict[str, Callable[..., Any]] = {}
    props: dict[str, Any] | None = None

    def get(self, key: str) -> Any:
        if self.props and key in self.props:
            return self.props[key]
        getter = self.GETTERS.get(key)
        if getter is not None:
            return getter(self)
        method = self.METHODS.get(key)
        return Bound(method, self, key) if method is not None else undefined

    def put(self, key: str, value: Any) -> None:
        if self.props is None:
            self.props = {}
        self.props[key] = value

    def string(self) -> str:
        return f"[object {self.kind}]"

    def number(self) -> Any:
        return to_num(self.string())

    def plain(self) -> Any:
        """What JSON makes of it."""
        return dict(self.props or {})

    def each(self) -> Iterable[Any]:
        raise error("TypeError", f"{self.kind} is not iterable")


class ErrorThing(Thing):
    kind = "Error"

    def __init__(self, name: str, message: str) -> None:
        self.props = {"message": message, "name": name}

    def get(self, key: str) -> Any:
        if key == "stack" and "stack" not in (self.props or {}):
            return self.told()
        if key == "constructor":
            return Native(lambda run, args: undefined, to_str((self.props or {}).get("name") or "Error"))
        return super().get(key)

    def told(self) -> str:
        props = self.props or {}
        name, message = to_str(props.get("name") or "Error"), to_str(props.get("message") or "")
        return f"{name}: {message}" if message else name

    def string(self) -> str:
        return self.told()

    def plain(self) -> Any:
        return {k: v for k, v in (self.props or {}).items() if k not in ("message", "name", "stack")}


def error(name: str, message: str, *, stops: bool = False) -> Thrown:
    made = Thrown(ErrorThing(name, message))
    made.stops = stops
    return made


class Listing(list):
    """A list with fields of its own: what a match gives, the texts of a tagged template."""

    def __init__(self, items: Iterable[Any], fields: dict[str, Any]) -> None:
        super().__init__(items)
        self.fields = fields


class Promise(Thing):
    """What an async function gives. Nothing waits here, so it has always come already: with a value or an error."""

    kind = "Promise"

    def __init__(self, value: Any = undefined, failed: Thrown | None = None) -> None:
        self.value, self.failed = value, failed

    def get(self, key: str) -> Any:
        return Native(lambda run, args: self.after(run, key, args), key) if key in ("then", "catch",
                                                                                    "finally") else undefined

    def after(self, run: Any, how: str, args: list[Any]) -> "Promise":
        fn = args[1] if how == "then" and self.failed and len(args) > 1 else args[0] if args else undefined
        if how == "finally":
            return promised(lambda: (run.call(fn, undefined, []), awaited(self))[1])
        if not isinstance(fn, Callable_) or how == ("catch" if not self.failed else "then") and not (
                self.failed and len(args) > 1):
            return self
        return promised(lambda: run.call(fn, undefined, [self.failed.value if self.failed else self.value]))


def awaited(value: Any) -> Any:
    if isinstance(value, Promise):
        if value.failed:
            raise value.failed
        return value.value
    return value


def promised(fn: Any) -> Promise:
    """What ``fn`` comes to, or what it threw, for whoever waits for it."""
    try:
        made = fn()
    except Thrown as exc:
        return Promise(failed=exc)
    return made if isinstance(made, Promise) else Promise(made)


class Callable_(Thing):
    """What can be called: ``call(run, this, args)``."""

    kind = "Function"
    name = ""

    def call(self, run: Any, this: Any, args: list[Any]) -> Any:
        raise NotImplementedError

    def make(self, run: Any, args: list[Any]) -> Any:
        """``new f(…)``."""
        raise error("TypeError", f"{self.name or 'it'} is not a constructor")

    def string(self) -> str:
        return f"function {self.name}() {{ [native code] }}"

    def number(self) -> Any:
        return math.nan

    def get(self, key: str) -> Any:
        if self.props and key in self.props:
            return self.props[key]
        if key == "name":
            return self.name
        if key in ("call", "apply", "bind"):
            return Native(lambda run, args: _called(run, self, key, args), key)
        return super().get(key)


def _called(run: Any, fn: Callable_, how: str, args: list[Any]) -> Any:
    this, rest = (args[0] if args else undefined), args[1:]
    if how == "call":
        return fn.call(run, this, rest)
    if how == "apply":
        return fn.call(run, this, list(iterate(rest[0])) if rest and not nullish(rest[0]) else [])
    return Native(lambda r, more: fn.call(r, this, rest + more), fn.name)


class Native(Callable_):
    """A function of the language: ``fn(run, args)``; ``made``: what ``new`` makes with it."""

    def __init__(self, fn: Callable[[Any, list[Any]], Any], name: str = "", props: dict[str, Any] | None = None,
                 made: Callable[[Any, list[Any]], Any] | None = None) -> None:
        self.fn, self.name, self.props, self.made = fn, name, props, made

    def call(self, run: Any, this: Any, args: list[Any]) -> Any:
        try:
            return self.fn(run, args)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
            raise error("TypeError", f"{self.name}: {exc}") from None

    def make(self, run: Any, args: list[Any]) -> Any:
        return self.made(run, args) if self.made is not None else super().make(run, args)

    # every program shares it: none may write into it
    def get(self, key: str) -> Any:
        value = super().get(key)
        return dict(value) if type(value) is dict else value

    def put(self, key: str, value: Any) -> None:
        raise error("TypeError", f"{self.name or 'a function'} belongs to the language: {key!r} cannot be written into it")


class Bound(Callable_):
    """A method taken off its value: ``const f = text.trim``."""

    def __init__(self, fn: Callable[..., Any], this: Any, name: str) -> None:
        self.fn, self.this, self.name = fn, this, name

    def call(self, run: Any, this: Any, args: list[Any]) -> Any:
        return self.fn(run, self.this, args)


class Iterator(Thing):
    """What ``entries()``, ``values()`` or ``matchAll()`` give: a list that is gone over once."""

    kind = "Iterator"

    def __init__(self, items: list[Any]) -> None:
        self.items, self.at = items, 0

    def each(self) -> Iterable[Any]:
        rest, self.at = self.items[self.at:], len(self.items)
        return rest

    def next(self) -> dict[str, Any]:
        if self.at >= len(self.items):
            return {"value": undefined, "done": True}
        self.at += 1
        return {"value": self.items[self.at - 1], "done": False}


Iterator.METHODS = {
    "next": lambda run, self, args: self.next(),
    "toArray": lambda run, self, args: list(self.each()),
    "map": lambda run, self, args: Iterator([run.call(args[0], undefined, [x, i]) for i, x in enumerate(self.each())]),
    "filter": lambda run, self, args: Iterator([x for i, x in enumerate(self.each())
                                                if truthy(run.call(args[0], undefined, [x, i]))]),
    "forEach": lambda run, self, args: [run.call(args[0], undefined, [x, i]) for i, x in enumerate(self.each())] and
    undefined,
}


# -- what a value is ---------------------------------------------------------------------------------------------------
def nullish(v: Any) -> bool:
    return v is None or v is undefined


def truthy(v: Any) -> bool:
    t = type(v)
    if t is dict or t is list:
        return True
    if t is float:
        return v == v and v != 0
    if isinstance(v, Thing):
        return True
    return bool(v)


def typeof(v: Any) -> str:
    if v is undefined:
        return "undefined"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    return "function" if isinstance(v, Callable_) else "object"


def told(v: Any) -> str:
    """The type of a value, as an error names it."""
    return "null" if v is None else "a list" if isinstance(v, list) else {
        "undefined": "undefined", "string": "a text", "number": "a number", "boolean": "a yes or no",
        "function": "a function"}.get(typeof(v), "an object")


# -- numbers -----------------------------------------------------------------------------------------------------------
def norm(x: Any) -> Any:
    """A number as the language keeps it: a whole one an ``int`` while it is exact, any other a ``float``."""
    if type(x) is float:
        if x.is_integer() and -SAFE <= x <= SAFE and (x != 0 or math.copysign(1.0, x) > 0):
            return int(x)
        return x
    if -SAFE <= x <= SAFE:
        return x
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def num_str(x: Any) -> str:
    if type(x) is int and -SAFE <= x <= SAFE:
        return str(x)
    x = float(x)
    if x != x:
        return "NaN"
    if x in (math.inf, -math.inf):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        return "0"
    sign, r = ("-", repr(-x)) if x < 0 else ("", repr(x))
    mantissa, _, exp = r.partition("e")
    whole, _, frac = mantissa.partition(".")
    frac = "" if frac == "0" else frac
    digits = (whole + frac).lstrip("0")
    n = len(whole) + int(exp or 0) if whole.strip("0") else int(exp or 0) - (len(frac) - len(frac.lstrip("0")))
    digits = digits.rstrip("0")
    k = len(digits)
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * -n + digits
    e = n - 1
    return f"{sign}{digits[0]}{'.' + digits[1:] if k > 1 else ''}e{'+' if e >= 0 else '-'}{abs(e)}"


def to_num(v: Any) -> Any:
    t = type(v)
    if t is int or t is float:
        return v
    if v is None or v is False:
        return 0
    if v is True:
        return 1
    if v is undefined:
        return math.nan
    if t is str:
        return text_num(v)
    if isinstance(v, Thing):
        return v.number()
    if isinstance(v, list):
        return text_num(to_str(v))
    return math.nan


def text_num(text: str) -> Any:
    s = text.strip(" \t\n\r\v\f\u00a0\ufeff\u2028\u2029")
    if not s:
        return 0
    try:
        if s[0] in "0123456789.+-" and "_" not in s:
            if s[:2].lower() in ("0x", "0o", "0b"):
                return norm(int(s, 0))
            if re.match(r"[+-]?(?:\d|\.\d)", s):
                return norm(float(s))
        return {"Infinity": math.inf, "+Infinity": math.inf, "-Infinity": -math.inf}.get(s, math.nan)
    except ValueError:
        return math.nan


def to_int(v: Any, default: int = 0) -> int:
    """A place in a list, a count of something."""
    if v is undefined:
        return default
    n = to_num(v)
    if n != n:
        return 0
    if n in (math.inf, -math.inf):
        return SAFE if n > 0 else -SAFE
    return int(n)


def int32(v: Any) -> int:
    n = to_num(v)
    if n != n or n in (math.inf, -math.inf):
        return 0
    n = int(n) & 0xFFFFFFFF
    return n - 0x100000000 if n >= 0x80000000 else n


# -- texts -------------------------------------------------------------------------------------------------------------
def to_str(v: Any) -> str:
    t = type(v)
    if t is str:
        return v
    if t is int or t is float:
        return num_str(v)
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if v is undefined:
        return "undefined"
    if isinstance(v, list):
        takes(100)
        return glued(",", ["" if nullish(x) else to_str(x) for x in v])
    if isinstance(v, Thing):
        return v.string()
    if t is dict:
        made = v.get("toString")
        if isinstance(made, Callable_):
            return to_str(made.call(None, v, []))
        return "[object Object]"
    return str(v)


def prop_name(key: Any) -> str:
    return key if type(key) is str else to_str(key)


# -- comparing ---------------------------------------------------------------------------------------------------------
def same(a: Any, b: Any) -> bool:
    """``===``."""
    ta, tb = type(a), type(b)
    if ta is bool or tb is bool:
        return a is b
    if (ta is int or ta is float) and (tb is int or tb is float):
        return a == b
    if ta is str and tb is str:
        return a == b
    return a is b


def equal(a: Any, b: Any) -> bool:
    """``==``."""
    if nullish(a) or nullish(b):
        return nullish(a) and nullish(b)
    simple = (str, int, float, bool)
    if isinstance(a, simple) and isinstance(b, simple):
        return a == b if type(a) is str and type(b) is str else to_num(a) == to_num(b)
    if isinstance(a, simple):
        a, b = b, a
    if isinstance(b, simple):
        a = primitive(a)
        return equal(a, b) if isinstance(a, simple) else False
    return a is b


def primitive(v: Any, *, number: bool = False) -> Any:
    """An object as the text or the number it counts as in ``+`` and in comparisons."""
    if isinstance(v, Thing):
        return v.number() if number or v.kind in ("DateTime", "Duration") else v.string()
    return to_str(v) if isinstance(v, (list, dict)) else v


def add(a: Any, b: Any) -> Any:
    ta, tb = type(a), type(b)
    if (ta is int or ta is float) and (tb is int or tb is float):
        return norm(a + b)
    a, b = primitive(a), primitive(b)
    if isinstance(a, str) or isinstance(b, str):
        a, b = to_str(a), to_str(b)
        if len(a) + len(b) > 100:
            takes(grown(len(a) + len(b)))
        return a + b
    return norm(to_num(a) + to_num(b))


def less(a: Any, b: Any) -> bool | None:
    """``a < b``; None when they cannot be compared (NaN)."""
    a, b = primitive(a, number=True), primitive(b, number=True)
    if isinstance(a, str) and isinstance(b, str):
        return a < b
    x, y = to_num(a), to_num(b)
    return None if x != x or y != y else x < y


# -- going over a value ------------------------------------------------------------------------------------------------
def iterate(v: Any) -> Iterable[Any]:
    if isinstance(v, (list, str)):
        return v
    if isinstance(v, Thing):
        return v.each()
    raise error("TypeError", f"{'undefined' if v is undefined else told(v)} is not iterable")


def own_keys(d: dict[str, Any]) -> list[str]:
    """The keys in the language's order: those that are whole numbers first, by size."""
    keys = list(d)
    if any(k[:1].isdigit() for k in keys):
        whole = sorted((k for k in keys if k.isdigit() and str(int(k)) == k), key=int)
        if whole:
            taken = set(whole)
            return whole + [k for k in keys if k not in taken]
    return keys


# -- JSON --------------------------------------------------------------------------------------------------------------
_quoted = json.encoder.encode_basestring


def to_json(run: Any, value: Any, replacer: Any = undefined, indent: Any = undefined) -> Any:
    pad = " " * min(10, max(0, to_int(indent))) if isinstance(indent, (int, float)) and not isinstance(indent, bool) \
        else indent[:10] if isinstance(indent, str) else ""
    only = list(dict.fromkeys(to_str(k) for k in replacer)) if isinstance(replacer, list) else None
    change = replacer if isinstance(replacer, Callable_) else None
    seen: list[int] = []

    def told_(v: Any, key: str, holder: Any, at: str) -> str | None:
        if isinstance(v, Thing) and not isinstance(v, Callable_):
            v = v.plain()
        elif type(v) is dict and isinstance(v.get("toJSON"), Callable_):
            v = run.call(v["toJSON"], v, [key])
        if change is not None:
            v = run.call(change, holder, [key, v])
            if isinstance(v, Thing) and not isinstance(v, Callable_):
                v = v.plain()
        t = type(v)
        if t is str:
            return _quoted(v)
        if v is None:
            return "null"
        if v is True or v is False:
            return "true" if v else "false"
        if t is int or t is float:
            return num_str(v) if v == v and v not in (math.inf, -math.inf) else "null"
        if v is undefined or isinstance(v, Callable_):
            return None
        if id(v) in seen:
            raise error("TypeError", "Converting circular structure to JSON")
        seen.append(id(v))
        inner = at + pad
        if isinstance(v, list):
            parts = [told_(x, str(i), v, inner) or "null" for i, x in enumerate(v)]
            marks = "[]"
        else:
            parts = []
            for k in own_keys(v) if only is None else [k for k in only if k in v]:
                text = told_(v[k], k, v, inner)
                if text is not None:
                    parts.append(f"{_quoted(k)}:{' ' if pad else ''}{text}")
            marks = "{}"
        seen.pop()
        takes(100)
        if not parts:
            return marks
        if pad:
            return f"{marks[0]}\n{inner}" + glued(f",\n{inner}", parts) + f"\n{at}{marks[1]}"
        return marks[0] + glued(",", parts) + marks[1]

    text = told_(value, "", {"": value}, "")
    return undefined if text is None else text


def _refuse(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def from_json(text: str) -> Any:
    takes(10 * len(text))
    try:
        return json.loads(text, parse_constant=_refuse, parse_float=lambda s: norm(float(s)),
                          parse_int=lambda s: norm(int(s)))
    except (ValueError, RecursionError) as exc:
        raise error("SyntaxError", f"this is not JSON: {exc}") from None


def plain(value: Any) -> Any:
    """What a program made, as data: dates as text, no functions, no ``undefined``, no halves of a sign (half an emoji
    can be neither stored nor sent)."""
    t = type(value)
    if t is str:
        return value if value.isascii() or not _HALF.search(value) else _HALF.sub("\ufffd", joined(value))
    if t is dict:
        takes(100 + 50 * len(value))
        return {plain(k): plain(value[k]) for k in own_keys(value)
                if value[k] is not undefined and not isinstance(value[k], Callable_)}
    if isinstance(value, list):
        takes(100 + 8 * len(value))
        return [plain(v) for v in value]
    if value is undefined or isinstance(value, Callable_):
        return None
    if t is float and (value != value or value in (math.inf, -math.inf)):
        return None
    if isinstance(value, Thing):
        return plain(value.plain())
    return value
