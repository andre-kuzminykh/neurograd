"""Runs what ``parse`` read: each part of the tree becomes a function of the scope it stands in.

A program reaches its values, the language's own functions and what it was given by name, nothing else: no files, no
network, no Python. It has a limit on its steps, on its time and on the size of what it makes.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

from . import library
from .parse import Node
from .values import (Bound, Callable_, Limit, Listing, Native, ROOM, Thing, Thrown, add, awaited, equal, error,
                     glued, grown, here, int32, iterate, less, norm, nullish, own_keys, plain, promised, prop_name,
                     same, takes, to_num, to_str, told, truthy, typeof, undefined)

Fn = Callable[["Scope"], Any]
SHORT = object()  # what ``a?.b.c`` comes to when ``a`` is not there
BREAK, CONTINUE = ("break", ""), ("continue", "")
MAX_DEPTH = 120  # calls inside calls


class Run:
    """One run of a program: its limits, what it wrote to the console, the time zone and the language it counts in."""

    def __init__(self, *, steps: int = 3_000_000, seconds: float = 20.0, zone: str = "", locale: str = "en-US",
                 now: float | None = None, depth: int = MAX_DEPTH, room: int = ROOM) -> None:
        self.room = room  # what it may still fill, in bytes or so (``values.takes``)
        self.left, self.seconds, self.until = steps, seconds, time.monotonic() + seconds
        self.zone, self.locale, self.fixed = zone, locale, now
        self.logs: list[str] = []
        self.depth, self.max_depth = 0, depth
        self.own: dict[str, Any] = {}

    def now(self) -> float:
        """The time, in milliseconds."""
        return self.fixed if self.fixed is not None else math.floor(time.time() * 1000)

    def step(self) -> None:
        self.left -= 1
        if self.left <= 0:
            raise Limit("the program takes too many steps")
        if self.room < 0:
            raise Limit("the program makes too much data")
        if not self.left & 1023 and time.monotonic() > self.until:
            raise Limit(f"the program runs longer than {self.seconds:g} seconds")

    def call(self, fn: Any, this: Any, args: list[Any]) -> Any:
        if not isinstance(fn, Callable_):
            raise error("TypeError", f"{told(fn)} is not a function")
        return fn.call(self, this, args)


class Scope:
    __slots__ = ("v", "up", "run", "fixed")

    def __init__(self, up: "Scope | None", run: Run, v: dict[str, Any] | None = None) -> None:
        self.up, self.run, self.v = up, run, {} if v is None else v
        self.fixed: set[str] | None = None

    def set(self, name: str, value: Any) -> None:
        s: Scope | None = self
        while s is not None and s.up is not None:
            if name in s.v:
                if s.fixed is not None and name in s.fixed:
                    raise error("TypeError", "Assignment to constant variable.")
                s.v[name] = value
                return
            s = s.up
        self.run.own[name] = value  # a name nobody declared is the program's own


class Function(Callable_):
    def __init__(self, name: str, scope: Scope, bind: Callable[[Scope, list[Any]], None], body: Fn, arrow: bool,
                 hoisted: list[str], waits: bool = False) -> None:
        self.name, self.scope, self.bind, self.body, self.arrow, self.hoisted = name, scope, bind, body, arrow, hoisted
        self.waits = waits

    def call(self, run: Any, this: Any, args: list[Any]) -> Any:
        return promised(lambda: self.now(this, args)) if self.waits else self.now(this, args)

    def now(self, this: Any, args: list[Any]) -> Any:
        run = self.scope.run
        run.step()
        if run.depth >= run.max_depth:
            raise Limit(f"functions call each other over {run.max_depth} deep")
        run.depth += 1
        try:
            s = Scope(self.scope, run)
            if not self.arrow:
                s.v["this"], s.v["arguments"] = this, args
            for name in self.hoisted:
                s.v[name] = undefined
            self.bind(s, args)
            return self.body(s)
        finally:
            run.depth -= 1

    def make(self, run: Any, args: list[Any]) -> Any:
        made: dict[str, Any] = {}
        out = self.call(run, made, args)
        return out if isinstance(out, (dict, list, Thing)) else made


# -- reading and writing fields ----------------------------------------------------------------------------------------
def get(run: Run, obj: Any, key: Any) -> Any:
    t = type(obj)
    if t is dict:
        if type(key) is not str:
            key = prop_name(key)
        if key in obj:
            return obj[key]
        method = library.OBJECT.get(key)
    elif t is list:
        if type(key) is int:
            return obj[key] if 0 <= key < len(obj) else undefined
        if key == "length":
            return len(obj)
        key = prop_name(key)
        if key.isdigit():
            return obj[int(key)] if int(key) < len(obj) else undefined
        method = library.LIST.get(key)
    elif t is str:
        if type(key) is int:
            return library.char(obj, key)
        if key == "length":
            return library.size(obj)
        key = prop_name(key)
        if key.isdigit():
            return library.char(obj, int(key))
        method = library.TEXT.get(key)
    elif isinstance(obj, Thing):
        return obj.get(prop_name(key))
    elif obj is None or obj is undefined:
        name = prop_name(key)
        if name in ("isEmpty", "isNotEmpty"):  # nothing is empty
            return Native(lambda r, a: name == "isEmpty", name)
        what = "null" if obj is None else "undefined"
        raise error("TypeError", f"Cannot read properties of {what} (reading '{name}')", stops=name in library.SHORT)
    elif t is not bool and isinstance(obj, Listing):
        return obj.fields[key] if key in obj.fields else get(run, list(obj), key)
    elif t is bool:
        method = library.BOOL.get(prop_name(key))
    else:
        method = library.NUMBER.get(prop_name(key))
    return Bound(method, obj, key) if method is not None else undefined


def put(run: Run, obj: Any, key: Any, value: Any) -> None:
    t = type(obj)
    if t is dict:
        obj[prop_name(key)] = value
    elif t is list:
        if key == "length":
            size = grown(max(0, int(to_num(value) or 0)))
            takes(8 * max(0, size - len(obj)))
            del obj[size:]
            obj.extend([undefined] * (size - len(obj)))
            return
        at = key if type(key) is int else int(key) if isinstance(key, str) and key.isdigit() else None
        if at is None:
            if isinstance(key, float) or not isinstance(key, str):
                return
            raise error("TypeError", f"a list has no field {prop_name(key)!r}")
        if at < len(obj):
            obj[at] = value
        else:
            takes(8 * (grown(at) - len(obj)))
            obj.extend([undefined] * (at - len(obj)))
            obj.append(value)
    elif isinstance(obj, Thing):
        obj.put(prop_name(key), value)
    elif obj is None or obj is undefined:
        raise error("TypeError", f"Cannot set properties of {'null' if obj is None else 'undefined'} "
                                 f"(setting '{prop_name(key)}')")


def has(obj: Any, key: Any) -> bool:
    if type(obj) is dict:
        return prop_name(key) in obj
    if type(obj) is list:
        key = prop_name(key)
        return key.isdigit() and int(key) < len(obj)
    if isinstance(obj, Thing):
        return obj.get(prop_name(key)) is not undefined
    raise error("TypeError", f"Cannot use 'in' to search for {prop_name(key)!r} in {told(obj)}")


def method_of(obj: Any, key: str) -> Any:
    """The language's own method of a value, called without being taken off it first."""
    t = type(obj)
    if t is str:
        return library.TEXT.get(key)
    if t is list:
        return library.LIST.get(key)
    if t is dict:
        return None if key in obj else library.OBJECT.get(key)
    if t is int or t is float:
        return library.NUMBER.get(key)
    if t is bool:
        return library.BOOL.get(key)
    if isinstance(obj, Thing):
        return None if obj.props and key in obj.props else obj.METHODS.get(key)
    return None


_SLIPS = (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError)  # of a wrong argument


# -- operators ---------------------------------------------------------------------------------------------------------
def _divide(a: Any, b: Any) -> Any:
    a, b = to_num(a), to_num(b)
    if b == 0:
        return math.nan if a == 0 or a != a else math.copysign(math.inf, a) * math.copysign(1.0, b)
    return norm(a / b)


def _rest(a: Any, b: Any) -> Any:
    a, b = to_num(a), to_num(b)
    if b == 0 or a != a or b != b or a in (math.inf, -math.inf):
        return math.nan
    return norm(math.fmod(a, b))


def _power(a: Any, b: Any) -> Any:
    a, b = to_num(a), to_num(b)
    try:
        made = float(a) ** float(b) if abs(b) > 64 or type(a) is float or type(b) is float or b < 0 else a ** b
        return norm(made) if not isinstance(made, complex) else math.nan
    except ZeroDivisionError:
        return math.inf
    except OverflowError:
        return math.inf


def _compare(op: str) -> Callable[[Any, Any], bool]:
    if op == "<":
        return lambda a, b: a < b if type(a) is int and type(b) is int else less(a, b) is True
    if op == ">":
        return lambda a, b: a > b if type(a) is int and type(b) is int else less(b, a) is True
    if op == "<=":
        return lambda a, b: less(b, a) is False
    return lambda a, b: less(a, b) is False


def _instance(a: Any, b: Any) -> bool:
    if not isinstance(b, Callable_):
        raise error("TypeError", "Right-hand side of 'instanceof' is not callable")
    if b.name == "Object":
        return isinstance(a, (dict, list, Thing))
    if b.name == "Array":
        return isinstance(a, list)
    if b.name == "Error":
        return isinstance(a, Thing) and a.kind == "Error"
    if isinstance(a, Thing) and a.kind == "Error":
        return (a.props or {}).get("name") == b.name
    return isinstance(a, Thing) and a.kind == b.name


OPS: dict[str, Callable[[Any, Any], Any]] = {
    "+": add, "-": lambda a, b: norm(to_num(a) - to_num(b)), "*": lambda a, b: norm(to_num(a) * to_num(b)),
    "/": _divide, "%": _rest, "**": _power, "===": same, "!==": lambda a, b: not same(a, b), "==": equal,
    "!=": lambda a, b: not equal(a, b), "<": _compare("<"), ">": _compare(">"), "<=": _compare("<="),
    ">=": _compare(">="), "&": lambda a, b: int32(int32(a) & int32(b)), "|": lambda a, b: int32(int32(a) | int32(b)),
    "^": lambda a, b: int32(int32(a) ^ int32(b)), "<<": lambda a, b: int32(int32(a) << (int32(b) & 31)),
    ">>": lambda a, b: int32(a) >> (int32(b) & 31), ">>>": lambda a, b: (int32(a) & 0xFFFFFFFF) >> (int32(b) & 31),
    "in": lambda a, b: has(b, a), "instanceof": _instance}


# -- what a tree becomes -----------------------------------------------------------------------------------------------
def holds(node: Any, kinds: tuple[str, ...], stop: tuple[str, ...] = ()) -> bool:
    """Whether a tree has a part of one of these kinds, without looking into those of ``stop``."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, tuple):
            if n and isinstance(n[0], str):
                if n[0] in kinds:
                    return True
                if n[0] in stop:
                    continue
            stack.extend(n)
        elif isinstance(n, list):
            stack.extend(n)
    return False


def _names(target: Node) -> list[str]:
    kind = target[0]
    if kind == "id":
        return [target[1]]
    if kind == "list":
        return [n for p in target[1] if p is not None for n in _names(p[1])]
    if kind == "fields":
        return [n for f in target[1] for n in _names(f[1])] + (_names(target[2]) if target[2] else [])
    return []


def _hoisted(body: list[Node]) -> list[str]:
    """The names a function's ``var`` declares, wherever in it they stand."""
    found: list[str] = []
    stack: list[Any] = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, tuple) and n:
            if n[0] == "fn":
                continue
            if n[0] == "decl" and n[1] == "var":
                found += [x for target, _ in n[2] for x in _names(target)]
            elif n[0] in ("forof", "forin") and n[1] == "var":
                found += _names(n[2])
            stack.extend(n)
        elif isinstance(n, list):
            stack.extend(n)
    return list(dict.fromkeys(found))


def compiled(node: Node) -> Fn:
    return _MAKERS[node[0]](*node[1:])


def _lit(value: Any) -> Fn:
    return lambda s: value


def _id(name: str) -> Fn:
    if name == "undefined":
        return lambda s: undefined

    def f(s: Scope) -> Any:
        at: Scope | None = s
        while at is not None:
            v = at.v
            if name in v:
                value = v[name]
                if at.up is None and type(value) is dict:  # every program shares it: this one gets its own to write into
                    value = s.run.own[name] = _own(value)
                return value
            at = at.up
        raise error("ReferenceError", f"{name} is not defined")
    return f


def _own(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _own(v) if type(v) is dict else v for k, v in d.items()}


def _this() -> Fn:
    def f(s: Scope) -> Any:
        at: Scope | None = s
        while at is not None:
            if "this" in at.v:
                return at.v["this"]
            at = at.up
        return undefined
    return f


def _re(source: str, flags: str) -> Fn:
    library.pattern(source, flags)  # a pattern that cannot be read is said before the program runs
    return lambda s: library.Pattern(source, flags)


def _tpl(texts: list[str], parts: list[Node]) -> Fn:
    fns = [compiled(p) for p in parts]

    def f(s: Scope) -> str:
        out = [texts[0]]
        for fn, text in zip(fns, texts[1:]):
            out.append(to_str(fn(s)))
            out.append(text)
        return glued("", out)
    return f


def _await(node: Node) -> Fn:
    fn = compiled(node)
    return lambda s: awaited(fn(s))


def _each(node: Node) -> Fn:
    """What ``for await`` goes over: each element waited for."""
    fn = compiled(node)
    return lambda s: [awaited(x) for x in iterate(awaited(fn(s)))]


def _all(items: list[Any]) -> Fn:
    """The values of a list or of a call, those spread out put in their places."""
    fns = [(it is not None and it[0] == "spread", _lit(undefined) if it is None else compiled(
        it[1] if it[0] == "spread" else it)) for it in items]
    if not any(spread for spread, _ in fns):
        plain_fns = [fn for _, fn in fns]
        size = 60 + 8 * len(fns)

        def g(s: Scope) -> list[Any]:
            s.run.room -= size  # looked at by the next step (``Run.step``)
            return [fn(s) for fn in plain_fns]
        return g

    def f(s: Scope) -> list[Any]:
        out: list[Any] = []
        for spread, fn in fns:
            if spread:
                out.extend(iterate(fn(s)))
                grown(len(out))
            else:
                out.append(fn(s))
        takes(60 + 8 * len(out))
        return out
    return f


def _obj(props: list[Node]) -> Fn:
    made: list[tuple[Any, Fn, Fn | None]] = []
    for p in props:
        if p[0] == "spread":
            made.append((None, compiled(p[1]), None))
        elif p[1][0] == "str":
            value = p[2]
            if value[0] == "fn" and not value[1]:
                value = ("fn", p[1][1], *value[2:])
            made.append((p[1][1], compiled(value), None))
        else:
            made.append((None, compiled(p[2]), compiled(p[1])))

    def f(s: Scope) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, fn, key_fn in made:
            if key is not None:
                out[key] = fn(s)
            elif key_fn is not None:
                name = prop_name(key_fn(s))
                out[name] = fn(s)
            else:
                out.update(library.fields(fn(s)))
        s.run.room -= 60 + 50 * len(out)
        return out
    return f


def _mem(obj: Node, key: Node, optional: bool) -> Fn:
    of, at = compiled(obj), compiled(key)
    fixed = key[1] if key[0] == "str" else None

    def f(s: Scope) -> Any:
        o = of(s)
        if o is SHORT:
            return SHORT
        if optional and (o is None or o is undefined):
            return SHORT
        if fixed is not None:
            if type(o) is dict and fixed in o:
                return o[fixed]
            return get(s.run, o, fixed)
        return get(s.run, o, at(s))
    return f


def _call(callee: Node, args: list[Node], optional: bool) -> Fn:
    given = _all(args)
    name = _spoken(callee)
    if callee[0] == "mem":
        of, at, safe = compiled(callee[1]), compiled(callee[2]), callee[3]

        def f(s: Scope) -> Any:
            o = of(s)
            if o is SHORT or safe and (o is None or o is undefined):
                return SHORT
            key = at(s)
            run = s.run
            if type(key) is str:
                method = method_of(o, key)
                if method is not None:
                    run.step()
                    args = given(s)
                    try:
                        return weighed(run, method(run, o, args))
                    except _SLIPS as exc:
                        raise error("TypeError", f"{name}: {exc}") from None
            fn = get(run, o, key)
            if optional and nullish(fn):
                return SHORT
            if not isinstance(fn, Callable_):
                raise error("TypeError", f"{name} is not a function: it is {told(o)}" if key in library.SHORT else
                            f"{name} is not a function", stops=key in library.SHORT and fn is undefined)
            return weighed(run, fn.call(run, o, given(s)))
        return f
    fn_of = compiled(callee)

    def g(s: Scope) -> Any:
        fn = fn_of(s)
        if fn is SHORT or optional and nullish(fn):
            return SHORT
        if not isinstance(fn, Callable_):
            raise error("TypeError", f"{name} is not a function")
        return weighed(s.run, fn.call(s.run, undefined, given(s)))
    return g


def weighed(run: Run, made: Any) -> Any:
    """What a call gave, its size counted."""
    t = type(made)
    if t is str or t is list or t is dict:
        size = len(made) if t is str else (8 if t is list else 50) * len(made)
        if size > 100:
            run.room -= size
            if run.room < 0:
                raise Limit("the program makes too much data")
    return made


def _spoken(node: Node) -> str:
    """A part of the program as its error names it."""
    if node[0] == "id":
        return node[1]
    if node[0] == "mem":
        return f"{_spoken(node[1])}.{node[2][1]}" if node[2][0] == "str" else f"{_spoken(node[1])}[…]"
    if node[0] == "call":
        return f"{_spoken(node[1])}(…)"
    return {"this": "this", "paren": "(…)", "chain": "(…)"}.get(node[0], "it")


def _chain(node: Node) -> Fn:
    fn = compiled(node)

    def f(s: Scope) -> Any:
        v = fn(s)
        return undefined if v is SHORT else v
    return f


def _new(what: Node, args: list[Node]) -> Fn:
    fn, given, name = compiled(what), _all(args), _spoken(what)

    def f(s: Scope) -> Any:
        made = fn(s)
        if not isinstance(made, Callable_):
            raise error("TypeError", f"{name} is not a constructor")
        s.run.step()
        return made.make(s.run, given(s))
    return f


def _un(op: str, node: Node) -> Fn:
    fn = compiled(node)
    if op == "!":
        return lambda s: not truthy(fn(s))
    if op == "-":
        return lambda s: norm(-to_num(fn(s)))
    if op == "+":
        return lambda s: to_num(fn(s))
    if op == "~":
        return lambda s: ~int32(fn(s))
    if op == "void":
        return lambda s: (fn(s), undefined)[1]
    if node[0] == "id":  # typeof of a name nobody declared is not an error

        def f(s: Scope) -> str:
            at: Scope | None = s
            while at is not None and node[1] not in at.v:
                at = at.up
            return "undefined" if at is None else typeof(at.v[node[1]])
        return f
    return lambda s: typeof(fn(s))


def _delete(node: Node) -> Fn:
    if node[0] == "chain":
        node = node[1]
    if node[0] != "mem":
        return lambda s: True
    of, at = compiled(node[1]), compiled(node[2])

    def f(s: Scope) -> bool:
        o, key = of(s), at(s)
        if type(o) is dict:
            o.pop(prop_name(key), None)
        elif type(o) is list and type(key) is int and 0 <= key < len(o):
            o[key] = undefined
        elif isinstance(o, Thing) and o.props:
            o.props.pop(prop_name(key), None)
        return True
    return f


def _bin(op: str, left: Node, right: Node) -> Fn:
    a, b, fn = compiled(left), compiled(right), OPS[op]
    return lambda s: fn(a(s), b(s))


def _logic(op: str, left: Node, right: Node) -> Fn:
    a, b = compiled(left), compiled(right)

    def f(s: Scope) -> Any:
        v = a(s)
        if op == "&&":
            return b(s) if truthy(v) else v
        if op == "||":
            return v if truthy(v) else b(s)
        return b(s) if nullish(v) else v
    return f


def _cond(test: Node, then: Node, other: Node) -> Fn:
    t, a, b = compiled(test), compiled(then), compiled(other)
    return lambda s: a(s) if truthy(t(s)) else b(s)


def _seq(parts: list[Node]) -> Fn:
    fns = [compiled(p) for p in parts]

    def f(s: Scope) -> Any:
        out: Any = undefined
        for fn in fns:
            out = fn(s)
        return out
    return f


# -- putting a value into its place ------------------------------------------------------------------------------------
Bind = Callable[[Scope, Any], None]


def _place(target: Node, declare: str = "") -> Bind:
    """What puts a value into a name, a field, or the parts of a list or an object. ``declare``: the names are new
    (``let``, ``const``), or are the function's own (``var``)."""
    kind = target[0]
    if kind == "id":
        name = target[1]
        if declare in ("let", "const", "param"):
            fixed = declare == "const"

            def f(s: Scope, value: Any) -> None:
                s.v[name] = value
                if fixed:
                    if s.fixed is None:
                        s.fixed = set()
                    s.fixed.add(name)
            return f
        return lambda s, value: s.set(name, value)
    if kind == "mem":
        of, at = compiled(target[1]), compiled(target[2])
        return lambda s, value: put(s.run, of(s), at(s), value)
    if kind == "list":
        parts = [None if p is None else (p[0], _place(p[1], declare), compiled(p[2]) if p[0] == "part" and p[2]
                 else None) for p in target[1]]

        def g(s: Scope, value: Any) -> None:
            items = list(iterate(value))
            for i, p in enumerate(parts):
                if p is None:
                    continue
                if p[0] == "rest":
                    p[1](s, items[i:])
                    break
                v = items[i] if i < len(items) else undefined
                p[1](s, p[2](s) if v is undefined and p[2] is not None else v)
        return g
    fields = [(compiled(key), _place(to, declare), compiled(other) if other else None)
              for key, to, other in target[1]]
    rest = _place(target[2], declare) if target[2] else None

    def h(s: Scope, value: Any) -> None:
        if nullish(value):
            raise error("TypeError", f"Cannot destructure {'null' if value is None else 'undefined'}")
        taken = []
        for key, to, other in fields:
            name = prop_name(key(s))
            taken.append(name)
            v = get(s.run, value, name)
            to(s, other(s) if v is undefined and other is not None else v)
        if rest is not None:
            rest(s, {k: v for k, v in library.fields(value).items() if k not in taken})
    return h


def _assign(op: str, target: Node, value: Node) -> Fn:
    fn = compiled(value)
    if op == "=":
        to = _place(target)
        if target[0] == "id" and value[0] == "fn" and not value[1]:
            fn = compiled(("fn", target[1], *value[2:]))

        def f(s: Scope) -> Any:
            v = fn(s)
            to(s, v)
            return v
        return f
    act = OPS.get(op[:-1])
    read, write = _spot(target)

    def g(s: Scope) -> Any:
        spot = write(s)
        old = read(s, spot)
        if act is not None:
            v = act(old, fn(s))
        elif op == "&&=" and not truthy(old) or op == "||=" and truthy(old) or op == "??=" and not nullish(old):
            return old
        else:
            v = fn(s)
        _write(s, spot, v)
        return v
    return g


def _spot(target: Node) -> tuple[Callable[[Scope, Any], Any], Fn]:
    """A place read and then written: what is reckoned to find it is reckoned once."""
    if target[0] == "id":
        fn = _id(target[1])
        return (lambda s, spot: fn(s)), (lambda s: (target[1],))
    of, at = compiled(target[1]), compiled(target[2])
    return (lambda s, spot: get(s.run, spot[0], spot[1])), (lambda s: (of(s), at(s)))


def _write(s: Scope, spot: tuple[Any, ...], value: Any) -> None:
    if len(spot) == 1:
        s.set(spot[0], value)
    else:
        put(s.run, spot[0], spot[1], value)


def _step(op: str, before: bool, target: Node) -> Fn:
    read, write = _spot(target)
    by = 1 if op == "++" else -1

    def f(s: Scope) -> Any:
        spot = write(s)
        old = to_num(read(s, spot))
        new = norm(old + by)
        _write(s, spot, new)
        return new if before else old
    return f


def _fn(name: str, params: list[Node], body: Node, arrow: bool, is_async: bool) -> Fn:
    parts = [(p[0], _place(p[1], "param"), compiled(p[2]) if p[0] == "part" and p[2] else None) for p in params]

    def bind(s: Scope, args: list[Any]) -> None:
        for i, (kind, to, other) in enumerate(parts):
            if kind == "rest":
                to(s, list(args[i:]))
                return
            v = args[i] if i < len(args) else undefined
            to(s, other(s) if v is undefined and other is not None else v)

    if body[0] == "value":
        run, hoisted = compiled(body[1]), []
    else:
        run, hoisted = _returned(body[1]), _hoisted(body[1])
        own = {n for p in params for n in _names(p[1])}
        hoisted = [n for n in hoisted if n not in own]
    if name and not arrow:

        def named(s: Scope) -> Function:
            around = Scope(s, s.run)
            made = Function(name, around, bind, run, arrow, hoisted, is_async)
            around.v[name] = made
            return made
        return named
    return lambda s: Function(name, s, bind, run, arrow, hoisted, is_async)


# -- statements: each gives None, or how it left -----------------------------------------------------------------------
def _returned(body: list[Node]) -> Fn:
    """The body of a function, or a program: what it returned."""
    run = _statements(body)

    def f(s: Scope) -> Any:
        out = run(s)
        return out[1] if out is not None and out[0] == "return" else undefined
    return f


def _statements(body: list[Node]) -> Fn:
    """Statements one after another; the functions among them are there before any runs."""
    first = [(n[1], compiled(n[2])) for n in body if n[0] == "function"]
    fns = [compiled(n) for n in body if n[0] != "function"]

    def f(s: Scope) -> Any:
        for name, fn in first:
            s.v[name] = fn(s)
        for fn in fns:
            out = fn(s)
            if out is not None:
                return out
        return None
    return f


def _block(body: list[Node]) -> Fn:
    run = _statements(body)
    if any(n[0] == "function" or n[0] == "decl" and n[1] != "var" for n in body):
        return lambda s: run(Scope(s, s.run))
    return run


def _expr(node: Node) -> Fn:
    fn = compiled(node)

    def f(s: Scope) -> None:
        fn(s)
    return f


def _decl(kind: str, parts: list[tuple[Node, Node | None]]) -> Fn:
    made = []
    for target, value in parts:
        if value is not None and value[0] == "fn" and not value[1] and target[0] == "id":
            value = ("fn", target[1], *value[2:]) if value[4] else value
        made.append((_place(target, "" if kind == "var" else kind), compiled(value) if value is not None else None))

    def f(s: Scope) -> None:
        for to, fn in made:
            if fn is not None:
                to(s, fn(s))
            elif kind != "var":
                to(s, undefined)
    return f


def _if(test: Node, then: Node, other: Node | None) -> Fn:
    t, a, b = compiled(test), compiled(then), compiled(other) if other else None

    def f(s: Scope) -> Any:
        if truthy(t(s)):
            return a(s)
        return b(s) if b is not None else None
    return f


def _left(out: Any, label: str) -> tuple[bool, Any]:
    """What a loop does with how its body left: whether it stops, and what it gives then."""
    if out is None or out == CONTINUE or out == ("continue", label):
        return False, None
    if out == BREAK or out == ("break", label):
        return True, None
    return True, out


def _loop(test: Node | None, body: Node, step: Node | None = None, first: Node | None = None, before: bool = True,
          label: str = "") -> Fn:
    t, run, by = compiled(test) if test else None, compiled(body), compiled(step) if step else None
    begin = compiled(first) if first else None
    fresh = first is not None and first[0] == "decl" and first[1] != "var" and holds(body, ("fn",))

    def f(s: Scope) -> Any:
        if begin is not None:
            s = Scope(s, s.run)
            begin(s)
        skip = not before
        while skip or t is None or truthy(t(s)):
            skip = False
            s.run.step()
            stops, out = _left(run(s), label)
            if stops:
                return out
            if fresh:  # what the body's functions hold is this turn's value
                s = Scope(s.up, s.run, dict(s.v))
            if by is not None:
                by(s)
        return None
    return f


def _over(items: Callable[[Any], Any]) -> Callable[..., Fn]:
    def maker(kind: str, target: Node, over: Node, body: Node, label: str = "") -> Fn:
        to, fn, run = _place(target, "" if kind in ("", "var") else kind), compiled(over), compiled(body)

        def f(s: Scope) -> Any:
            for item in items(fn(s)):
                s.run.step()
                turn = Scope(s, s.run)
                to(turn, item)
                stops, out = _left(run(turn), label)
                if stops:
                    return out
            return None
        return f
    return maker


def _keys(value: Any) -> list[str]:
    if nullish(value):
        return []
    if isinstance(value, (list, str)):
        return [str(i) for i in range(len(value))]
    return own_keys(library.fields(value))


def _label(name: str, node: Node) -> Fn:
    if node[0] in ("for", "while", "dowhile", "forof", "forin"):
        return _MAKERS[node[0]](*node[1:], label=name)
    fn = compiled(node)

    def f(s: Scope) -> Any:
        out = fn(s)
        return None if out == ("break", name) else out
    return f


def _return(node: Node | None) -> Fn:
    if node is None:
        return _lit(("return", undefined))
    fn = compiled(node)
    return lambda s: ("return", fn(s))


def _throw(node: Node) -> Fn:
    fn = compiled(node)

    def f(s: Scope) -> Any:
        raise Thrown(fn(s))
    return f


def _try(body: list[Node], param: Node | None, handler: list[Node] | None, final: list[Node] | None) -> Fn:
    run, to = _block(body), _place(param, "let") if param else None
    catch, last = _block(handler) if handler is not None else None, _block(final) if final is not None else None

    def f(s: Scope) -> Any:
        out: Any = None
        thrown: Thrown | None = None
        depth = s.run.depth
        try:
            out = run(s)
        except Thrown as exc:
            s.run.depth = depth
            if catch is None:
                thrown = exc
            else:
                inner = Scope(s, s.run)
                if to is not None:
                    to(inner, exc.value)
                try:
                    out = catch(inner)
                except Thrown as again:
                    thrown = again
        if last is not None:
            left = last(s)
            if left is not None:
                return left
        if thrown is not None:
            raise thrown
        return out
    return f


def _switch(value: Node, cases: list[tuple[Node | None, list[Node]]]) -> Fn:
    fn = compiled(value)
    made = [(compiled(test) if test is not None else None, _statements(body)) for test, body in cases]

    def f(s: Scope) -> Any:
        v, inner = fn(s), Scope(s, s.run)
        at = next((i for i, (test, _) in enumerate(made) if test is not None and same(v, test(inner))), None)
        if at is None:
            at = next((i for i, (test, _) in enumerate(made) if test is None), len(made))
        for _, run in made[at:]:
            out = run(inner)
            if out is not None:
                return None if out == BREAK else out
        return None
    return f


_MAKERS: dict[str, Callable[..., Fn]] = {
    "num": _lit, "str": _lit, "lit": _lit, "id": _id, "this": _this, "re": _re, "tpl": _tpl, "arr": _all, "obj": _obj,
    "mem": _mem, "call": _call, "chain": _chain, "paren": compiled, "new": _new, "un": _un, "delete": _delete,
    "bin": _bin, "logic": _logic, "cond": _cond, "seq": _seq, "assign": _assign, "step": _step, "fn": _fn,
    "await": _await, "each": _each, "block": _block, "expr": _expr, "decl": _decl, "if": _if,
    "while": lambda test, body, label="": _loop(test, body, label=label),
    "dowhile": lambda body, test, label="": _loop(test, body, before=False, label=label),
    "for": lambda first, test, step, body, label="": _loop(test, body, step, first, label=label),
    "forof": _over(iterate), "forin": _over(_keys), "label": _label, "return": _return, "throw": _throw, "try": _try,
    "switch": _switch, "break": lambda name: _lit(("break", name)), "continue": lambda name: _lit(("continue", name)),
    "function": lambda name, fn: _expr(fn),
}


class Program:
    """A program or a formula, ready to run any number of times, by several threads at once."""

    def __init__(self, tree: Node | list[Node]) -> None:
        if isinstance(tree, list):
            self.fn, self.hoisted = _returned(tree), _hoisted(tree)
        else:
            self.fn, self.hoisted = compiled(tree), []

    def run(self, names: Any, run: Run | None = None) -> Any:
        """What it comes to. ``names``: what it can reach besides the language's own functions."""
        run = run or Run()
        top = Scope(None, run, library.WORLD)
        given = Scope(top, run, names)
        run.own = {n: undefined for n in self.hoisted}
        own = Scope(given, run, run.own)
        return _in(run, lambda: awaited(self.fn(own)))


def result(value: Any, run: Run | None = None) -> Any:
    """What a program came to, as plain data."""
    return _in(run or Run(), lambda: plain(value))


def _in(run: Run, fn: Callable[[], Any]) -> Any:
    """What ``fn`` gives, with all it makes counted as the run's."""
    before, here.run = getattr(here, "run", None), run
    try:
        return fn()
    except RecursionError:
        raise Limit("the program is nested too deep") from None
    finally:
        here.run = before
