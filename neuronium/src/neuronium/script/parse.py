"""Reads a formula or a small program into a tree. The language is the everyday part of JavaScript (what people write in
an automation's fields and code steps): no classes, generators or modules.

A tree is made of tuples, its kind first: ``("mem", object, key, optional)``. ``run`` turns it into something to run.
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple

from .values import Listing, ScriptError, joined


class Token(NamedTuple):
    t: str  # num, str, tpl, re, id, kw, op, eof
    v: Any
    pos: int
    nl: bool  # on a new line: a statement may end before it


KEYWORDS = {"break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete", "do", "else",
            "export", "extends", "finally", "for", "function", "if", "import", "in", "instanceof", "new", "return",
            "super", "switch", "this", "throw", "try", "typeof", "var", "void", "while", "with", "yield", "null",
            "true", "false"}
OPERATORS = (">>>=", "...", "===", "!==", "**=", "<<=", ">>=", ">>>", "&&=", "||=", "??=", "=>", "==", "!=", "<=", ">=",
             "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "**", "{",
             "}", "(", ")", "[", "]", ";", ",", "<", ">", "+", "-", "*", "/", "%", "&", "|", "^", "!", "~", "?", ":",
             "=", ".")
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "**=", "<<=", ">>=", ">>>=", "&=", "|=", "^=", "&&=", "||=", "??="}
BINARY = {"??": 1, "||": 2, "&&": 3, "|": 4, "^": 5, "&": 6, "==": 7, "!=": 7, "===": 7, "!==": 7, "<": 8, ">": 8,
          "<=": 8, ">=": 8, "instanceof": 8, "in": 8, "<<": 9, ">>": 9, ">>>": 9, "+": 10, "-": 10, "*": 11, "/": 11,
          "%": 11, "**": 12}
_SPACE = re.compile(r"(?:[\s\ufeff\u200b]|//[^\n\r\u2028\u2029]*|/\*.*?\*/)+", re.S)
_NUMBER = re.compile(r"0[xX][0-9a-fA-F_]+n?|0[oO][0-7_]+n?|0[bB][01_]+n?|"
                     r"(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?n?")
_NAME = re.compile(r"[^\W\d][\w$]*|\$[\w$]*")
_REGEX = re.compile(r"/((?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+)/([a-z]*)")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}
MAX_CHARS = 400_000


def tokens(text: str, pos: int = 0, stop: str = "") -> tuple[list[Token], int]:
    """The tokens of ``text`` from ``pos``, and where they end. ``stop``: ``}`` ends at the brace that closes what was
    opened before ``pos`` (a part of a template string), ``}}`` at the pair that closes a formula."""
    if len(text) > MAX_CHARS:
        raise ScriptError(f"the program is too long ({len(text)} characters)")
    out: list[Token] = []
    depth, size, start = 0, len(text), pos
    while True:
        m = _SPACE.match(text, pos)
        nl = pos == start or (m is not None and bool(re.search(r"[\n\r\u2028\u2029]", m.group())))
        if m:
            pos = m.end()
        if pos >= size:
            if stop:
                raise ScriptError(f"{stop!r} is missing", pos)
            out.append(Token("eof", "", pos, True))
            return out, pos
        c = text[pos]
        if stop and depth == 0 and text.startswith(stop, pos):
            out.append(Token("eof", "", pos, True))
            return out, pos + len(stop)
        if c.isdigit() or c == "." and text[pos + 1:pos + 2].isdigit():
            m = _NUMBER.match(text, pos)
            assert m is not None
            out.append(Token("num", _number(m.group()), pos, nl))
            pos = m.end()
        elif c in "'\"":
            value, end = _string(text, pos)
            out.append(Token("str", value, pos, nl))
            pos = end
        elif c == "`":
            value, end = _template(text, pos)
            out.append(Token("tpl", value, pos, nl))
            pos = end
        elif c == "/" and _regex_here(out) and (m := _REGEX.match(text, pos)):
            out.append(Token("re", (m.group(1), m.group(2)), pos, nl))
            pos = m.end()
        elif m := _NAME.match(text, pos):
            name = m.group()
            after_dot = bool(out) and out[-1].t == "op" and out[-1].v in (".", "?.")
            out.append(Token("kw" if name in KEYWORDS and not after_dot else "id", name, pos, nl))
            pos = m.end()
        else:
            op = next((o for o in OPERATORS if text.startswith(o, pos)), "")
            if op == "?." and text[pos + 2:pos + 3].isdigit():  # a ? .5 : 1
                op = "?"
            if not op:
                raise ScriptError(f"{c!r} is not expected here", pos)
            depth += {"{": 1, "}": -1}.get(op, 0)
            if depth < 0:
                raise ScriptError("'}' closes nothing", pos)
            out.append(Token("op", op, pos, nl))
            pos += len(op)


def _regex_here(out: list[Token]) -> bool:
    """Whether a ``/`` begins a regular expression here, or divides what is before it."""
    if not out:
        return True
    last = out[-1]
    if last.t == "op":
        return last.v not in (")", "]", "}")
    return last.t == "kw" and last.v not in ("this", "null", "true", "false", "super")


def _number(text: str) -> int | float:
    text = text.replace("_", "").rstrip("n") if text[:2].lower() != "0x" else text.replace("_", "").rstrip("n")
    low = text.lower()
    if low[:2] in ("0x", "0o", "0b"):
        return int(low, 0)
    value = float(text)
    return int(value) if value.is_integer() and abs(value) < 1e21 else value


def _escape(text: str, pos: int) -> tuple[str, int]:
    """What the escape at ``pos`` (its backslash) stands for, and where it ends."""
    c = text[pos + 1:pos + 2]
    if c == "x" and re.fullmatch(r"[0-9a-fA-F]{2}", text[pos + 2:pos + 4]):
        return chr(int(text[pos + 2:pos + 4], 16)), pos + 4
    if c == "u":
        m = re.compile(r"\{([0-9a-fA-F]{1,6})\}|([0-9a-fA-F]{4})").match(text, pos + 2)
        if m and int(m.group(1) or m.group(2), 16) <= 0x10FFFF:
            return chr(int(m.group(1) or m.group(2), 16)), m.end()
        raise ScriptError("a broken \\u escape", pos)
    if c == "\r" and text[pos + 2:pos + 3] == "\n":
        return "", pos + 3
    if c in ("\n", "\r", "\u2028", "\u2029"):
        return "", pos + 2
    return _ESCAPES.get(c, c), pos + 2


def _string(text: str, pos: int) -> tuple[str, int]:
    quote, out, at = text[pos], [], pos + 1
    while at < len(text):
        c = text[at]
        if c == quote:
            return joined("".join(out)), at + 1
        if c == "\\":
            part, at = _escape(text, at)
            out.append(part)
        elif c == "\n":
            break
        else:
            out.append(c)
            at += 1
    raise ScriptError("a string is not closed", pos)


def _template(text: str, pos: int) -> tuple[tuple[list[str], list[list[Token]], list[str]], int]:
    """A template string: its texts, the tokens of what stands between them, and its texts as they are written."""
    texts, parts, raws, out, at = [], [], [], [], pos + 1
    begun = at
    while at < len(text):
        c = text[at]
        if c == "`":
            texts.append(joined("".join(out)))
            return (texts, parts, [*raws, text[begun:at]]), at + 1
        if c == "\\":
            part, at = _escape(text, at)
            out.append(part)
        elif text.startswith("${", at):
            texts.append(joined("".join(out)))
            raws.append(text[begun:at])
            out = []
            inner, at = tokens(text, at + 2, "}")
            parts.append(inner)
            begun = at
        else:
            out.append(c)
            at += 1
    raise ScriptError("a template string is not closed", pos)


Node = tuple


class Parser:
    def __init__(self, toks: list[Token]) -> None:
        self.toks = toks
        self.i = 0
        self.nested = 0

    # -- moving on -----------------------------------------------------------------------------------------------------
    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def next(self) -> Token:
        tok = self.toks[self.i]
        self.i = min(self.i + 1, len(self.toks) - 1)
        return tok

    def at(self, *ops: str) -> bool:
        return self.tok.t in ("op", "kw") and self.tok.v in ops

    def word(self, *names: str) -> bool:
        return self.tok.t == "id" and self.tok.v in names

    def take(self, *ops: str) -> bool:
        if self.at(*ops):
            self.next()
            return True
        return False

    def need(self, op: str) -> None:
        if not self.take(op):
            raise self.wrong(f"{op!r} is expected")

    def wrong(self, why: str) -> ScriptError:
        found = "the end" if self.tok.t == "eof" else repr(self.tok.v if self.tok.t != "tpl" else "`")
        return ScriptError(f"{why}, found {found}", self.tok.pos)

    def ahead(self, n: int = 1) -> Token:
        return self.toks[min(self.i + n, len(self.toks) - 1)]

    # -- statements ----------------------------------------------------------------------------------------------------
    def program(self) -> list[Node]:
        out = []
        while self.tok.t != "eof":
            out.append(self.statement())
        return out

    def end(self) -> None:
        """The end of a statement: ``;``, or a new line, a closing brace, the end of the text."""
        if not self.take(";") and not self.at("}") and self.tok.t != "eof" and not self.tok.nl:
            raise self.wrong("the statement goes on in a way that cannot be read")

    def block(self) -> list[Node]:
        self.need("{")
        out = []
        while not self.at("}"):
            if self.tok.t == "eof":
                raise self.wrong("'}' is expected")
            out.append(self.statement())
        self.next()
        return out

    def statement(self) -> Node:
        self.nested += 1
        if self.nested > 200:
            raise ScriptError("the program is nested too deep", self.tok.pos)
        try:
            return self._statement()
        finally:
            self.nested -= 1

    def _statement(self) -> Node:
        tok = self.tok
        if tok.t == "op":
            if tok.v == "{":
                return ("block", self.block())
            if tok.v == ";":
                self.next()
                return ("block", [])
        if tok.t == "kw" and (made := getattr(self, f"_{tok.v}", None)) is not None and tok.v in STATEMENTS:
            self.next()
            return made()
        if tok.t == "kw" and tok.v in ("class", "import", "export", "with", "yield", "super"):
            if tok.v != "import" or self.ahead().v != "(":
                raise ScriptError(f"{tok.v!r} is not part of this language", tok.pos)
        if self.word("let") and (self.ahead().t == "id" or self.ahead().v in ("[", "{")):
            self.next()
            return self._declared("let")
        if self.word("async") and self.ahead().v == "function" and not self.ahead().nl:
            self.next()
            self.next()
            return self._function(is_async=True)
        if tok.t == "id" and self.ahead().v == ":" and self.ahead().t == "op":
            self.next()
            self.next()
            return ("label", tok.v, self.statement())
        made = ("expr", self.expression())
        self.end()
        return made

    def _var(self) -> Node:
        return self._declared("var")

    def _const(self) -> Node:
        return self._declared("const")

    def _declared(self, kind: str) -> Node:
        made = self.declarations(kind)
        self.end()
        return made

    def declarations(self, kind: str, *, no_in: bool = False) -> Node:
        out = []
        while True:
            target = self.pattern()
            out.append((target, self.assignment(no_in) if self.take("=") else None))
            if not self.take(","):
                return ("decl", kind, out)

    def _function(self, is_async: bool = False) -> Node:
        if self.at("*"):
            raise self.wrong("generators are not part of this language")
        name = self.name()
        return ("function", name, self.function(name, is_async))

    def _if(self) -> Node:
        test = self.parens()
        then = self.statement()
        return ("if", test, then, self.statement() if self.take("else") else None)

    def _while(self) -> Node:
        return ("while", self.parens(), self.statement())

    def _do(self) -> Node:
        body = self.statement()
        self.need("while")
        test = self.parens()
        self.take(";")
        return ("dowhile", body, test)

    def _for(self) -> Node:
        waits = self.word("await") and bool(self.next())
        self.need("(")
        first: Node | None = None
        if self.at("var", "const") or self.word("let"):
            kind = self.next().v
            target = self.pattern()
            if self.word("of") or self.at("in"):
                how = self.next().v
                over = self.assignment() if how == "of" else self.expression()
                self.need(")")
                return ("for" + how, kind, target, ("each", over) if waits else over, self.statement())
            out = [(target, self.assignment(True) if self.take("=") else None)]
            while self.take(","):
                target = self.pattern()
                out.append((target, self.assignment(True) if self.take("=") else None))
            first = ("decl", kind, out)
        elif not self.at(";"):
            made = self.expression(True)
            if self.word("of") or self.at("in"):
                how = self.next().v
                over = self.assignment() if how == "of" else self.expression()
                self.need(")")
                return ("for" + how, "", self.target(made), ("each", over) if waits else over, self.statement())
            first = ("expr", made)
        self.need(";")
        test = None if self.at(";") else self.expression()
        self.need(";")
        step = None if self.at(")") else self.expression()
        self.need(")")
        return ("for", first, test, step, self.statement())

    def _return(self) -> Node:
        value = None if self.at(";", "}") or self.tok.t == "eof" or self.tok.nl else self.expression()
        self.end()
        return ("return", value)

    def _jump(self, kind: str) -> Node:
        label = self.next().v if self.tok.t == "id" and not self.tok.nl else ""
        self.end()
        return (kind, label)

    def _break(self) -> Node:
        return self._jump("break")

    def _continue(self) -> Node:
        return self._jump("continue")

    def _throw(self) -> Node:
        value = self.expression()
        self.end()
        return ("throw", value)

    def _try(self) -> Node:
        body, param, handler, final = self.block(), None, None, None
        if self.take("catch"):
            if self.take("("):
                param = self.pattern()
                self.need(")")
            handler = self.block()
        if self.take("finally"):
            final = self.block()
        if handler is None and final is None:
            raise self.wrong("'catch' or 'finally' is expected")
        return ("try", body, param, handler, final)

    def _switch(self) -> Node:
        value = self.parens()
        self.need("{")
        cases: list[tuple[Node | None, list[Node]]] = []
        while not self.take("}"):
            test = None
            if self.take("case"):
                test = self.expression()
            elif not self.take("default"):
                raise self.wrong("'case' is expected")
            self.need(":")
            body = []
            while not self.at("case", "default", "}"):
                if self.tok.t == "eof":
                    raise self.wrong("'}' is expected")
                body.append(self.statement())
            cases.append((test, body))
        return ("switch", value, cases)

    def _debugger(self) -> Node:
        self.end()
        return ("block", [])

    def parens(self) -> Node:
        self.need("(")
        made = self.expression()
        self.need(")")
        return made

    def name(self) -> str:
        if self.tok.t != "id":
            raise self.wrong("a name is expected")
        return self.next().v

    # -- what a value is put into --------------------------------------------------------------------------------------
    def pattern(self) -> Node:
        """A name, or the parts of a list or an object put into names."""
        if self.take("["):
            parts: list[Node | None] = []
            while not self.take("]"):
                if self.take(","):
                    parts.append(None)
                    continue
                rest = self.take("...")
                target = self.pattern()
                parts.append(("rest", target) if rest else ("part", target,
                                                            self.assignment() if self.take("=") else None))
                if not self.at("]"):
                    self.need(",")
            return ("list", parts)
        if self.take("{"):
            fields: list[tuple[Node, Node, Node | None]] = []
            rest_of: Node | None = None
            while not self.take("}"):
                if self.take("..."):
                    rest_of = self.pattern()
                else:
                    key, plain = self.key()
                    if self.take(":"):
                        target = self.pattern()
                    elif plain:
                        target = ("id", key[1])
                    else:
                        raise self.wrong("':' is expected")
                    fields.append((key, target, self.assignment() if self.take("=") else None))
                if not self.at("}"):
                    self.need(",")
            return ("fields", fields, rest_of)
        return ("id", self.name())

    def target(self, made: Node) -> Node:
        """What was read as a value, as the place an assignment puts one into."""
        kind = made[0]
        if kind in ("id", "mem"):
            return made
        if kind == "arr":
            return ("list", [None if x is None else ("rest", self.target(x[1])) if x[0] == "spread" else
                             ("part", self.target(x[2]), x[3]) if x[0] == "assign" and x[1] == "=" else
                             ("part", self.target(x), None) for x in made[1]])
        if kind == "obj":
            fields, rest_of = [], None
            for prop in made[1]:
                if prop[0] == "spread":
                    rest_of = self.target(prop[1])
                elif prop[2][0] == "assign" and prop[2][1] == "=":
                    fields.append((prop[1], self.target(prop[2][2]), prop[2][3]))
                else:
                    fields.append((prop[1], self.target(prop[2]), None))
            return ("fields", fields, rest_of)
        if kind in ("list", "fields"):
            return made
        raise self.wrong("this cannot be assigned to")

    def key(self) -> tuple[Node, bool]:
        """The key of a field, and whether it is a plain name (which can stand for its own value)."""
        tok = self.next()
        if tok.t in ("id", "kw"):
            return ("str", tok.v), tok.t == "id"
        if tok.t == "str":
            return ("str", tok.v), False
        if tok.t == "num":
            return ("num", tok.v), False
        if tok.t == "op" and tok.v == "[":
            made = self.assignment()
            self.need("]")
            return made, False
        raise ScriptError(f"{tok.v!r} cannot name a field", tok.pos)

    # -- expressions ---------------------------------------------------------------------------------------------------
    def expression(self, no_in: bool = False) -> Node:
        first = self.assignment(no_in)
        if not self.at(","):
            return first
        parts = [first]
        while self.take(","):
            parts.append(self.assignment(no_in))
        return ("seq", parts)

    def assignment(self, no_in: bool = False) -> Node:
        self.nested += 1
        if self.nested > 200:
            raise ScriptError("the program is nested too deep", self.tok.pos)
        try:
            if (arrow := self.arrow(no_in)) is not None:
                return arrow
            left = self.conditional(no_in)
            if self.tok.t == "op" and self.tok.v in ASSIGN:
                op = self.next().v
                place = self.target(left) if op == "=" else left
                if place[0] not in ("id", "mem") and op != "=":
                    raise self.wrong("this cannot be assigned to")
                return ("assign", op, place, self.assignment(no_in))
            return left
        finally:
            self.nested -= 1

    def arrow(self, no_in: bool) -> Node | None:
        """An arrow function, when one begins here."""
        at = self.i
        is_async = self.word("async") and not self.ahead().nl and (self.ahead().t == "id" or self.ahead().v == "(")
        first = self.ahead(1) if is_async else self.tok
        if first.t == "id":
            if self.ahead(2 if is_async else 1).v != "=>" or self.ahead(2 if is_async else 1).t != "op":
                return None
            self.i += 1 + is_async
            params: list[Node] = [("part", ("id", first.v), None)]
        elif first.t == "op" and first.v == "(":
            j, depth = at + is_async, 0
            while j < len(self.toks):
                tok = self.toks[j]
                if tok.t == "op":
                    depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(tok.v, 0)
                    if depth == 0:
                        break
                j += 1
            after = self.toks[min(j + 1, len(self.toks) - 1)]
            if after.t != "op" or after.v != "=>":
                return None
            self.i += is_async
            params = self.params()
        else:
            return None
        self.need("=>")
        body = ("body", self.block()) if self.at("{") else ("value", self.assignment(no_in))
        return ("fn", "", params, body, True, is_async)

    def params(self) -> list[Node]:
        self.need("(")
        out: list[Node] = []
        while not self.take(")"):
            rest = self.take("...")
            target = self.pattern()
            out.append(("rest", target) if rest else ("part", target, self.assignment() if self.take("=") else None))
            if not self.at(")"):
                self.need(",")
        return out

    def function(self, name: str, is_async: bool = False) -> Node:
        params = self.params()
        return ("fn", name, params, ("body", self.block()), False, is_async)

    def conditional(self, no_in: bool) -> Node:
        test = self.binary(0, no_in)
        if not self.take("?"):
            return test
        then = self.assignment()
        self.need(":")
        return ("cond", test, then, self.assignment(no_in))

    def binary(self, least: int, no_in: bool) -> Node:
        left = self.unary()
        while True:
            op = self.tok.v if self.tok.t in ("op", "kw") else ""
            power = BINARY.get(op, 0) if not (no_in and op == "in") else 0
            if not power or power <= least:
                return left
            self.next()
            right = self.binary(power - 1 if op == "**" else power, no_in)
            left = ("logic" if op in ("&&", "||", "??") else "bin", op, left, right)

    def unary(self) -> Node:
        tok = self.tok
        if tok.t in ("op", "kw") and tok.v in ("!", "~", "+", "-", "typeof", "void", "delete"):
            self.next()
            self.nested += 1
            if self.nested > 200:
                raise ScriptError("the program is nested too deep", tok.pos)
            made = self.unary()
            self.nested -= 1
            if tok.v == "-" and made[0] == "num":
                return ("num", -made[1])
            return ("delete", made) if tok.v == "delete" else ("un", tok.v, made)
        if tok.t == "op" and tok.v in ("++", "--"):
            self.next()
            return ("step", tok.v, True, self.target(self.unary()))
        if self.word("await") and self.ahead().t != "eof" and not (
                self.ahead().t == "op" and self.ahead().v not in ("(", "[", "{", "!", "+", "-", "`")):
            self.next()
            return ("await", self.unary())
        made = self.calls(self.primary())
        if self.at("++", "--") and not self.tok.nl:
            return ("step", self.next().v, False, self.target(made))
        return made

    def calls(self, made: Node, *, news: bool = False) -> Node:
        """What follows a value: its fields, the calls of it. ``news``: up to the first call, which gives ``new`` its
        arguments."""
        safe = False
        while True:
            if self.take("."):
                made = ("mem", made, ("str", self.field()), False)
            elif self.at("?.") and not news:
                self.next()
                safe = True
                if self.at("("):
                    made = ("call", made, self.args(), True)
                elif self.take("["):
                    made = ("mem", made, self.expression(), True)
                    self.need("]")
                else:
                    made = ("mem", made, ("str", self.field()), True)
            elif self.take("["):
                made = ("mem", made, self.expression(), False)
                self.need("]")
            elif self.at("(") and not news:
                made = ("call", made, self.args(), False)
            elif self.tok.t == "tpl" and not news:
                texts, parts, raws = self.next().v
                made = ("call", made, [("lit", Listing(texts, {"raw": raws})), *(_whole(p) for p in parts)], False)
            else:
                return ("chain", made) if safe else made

    def field(self) -> str:
        if self.tok.t not in ("id", "kw"):
            raise self.wrong("the name of a field is expected")
        return self.next().v

    def args(self) -> list[Node]:
        self.need("(")
        out: list[Node] = []
        while not self.take(")"):
            spread = self.take("...")
            made = self.assignment()
            out.append(("spread", made) if spread else made)
            if not self.at(")"):
                self.need(",")
        return out

    def primary(self) -> Node:
        tok = self.next()
        if tok.t == "num":
            return ("num", tok.v)
        if tok.t == "str":
            return ("str", tok.v)
        if tok.t == "tpl":
            texts, parts, _ = tok.v
            return ("tpl", texts, [_whole(p) for p in parts])
        if tok.t == "re":
            return ("re", *tok.v)
        if tok.t == "id":
            if tok.v == "async" and self.at("function") and not self.tok.nl:
                self.next()
                return self.function(self.next().v if self.tok.t == "id" else "", True)
            return ("id", tok.v)
        if tok.t == "kw":
            if tok.v in ("true", "false", "null"):
                return ("lit", {"true": True, "false": False, "null": None}[tok.v])
            if tok.v == "this":
                return ("this",)
            if tok.v == "function":
                if self.at("*"):
                    raise self.wrong("generators are not part of this language")
                return self.function(self.next().v if self.tok.t == "id" else "")
            if tok.v == "new":
                made = self._new_of()
                return self.calls(made)
        if tok.t == "op":
            if tok.v == "(":
                made = self.expression()
                self.need(")")
                return ("paren", made) if made[0] in ("arr", "obj", "chain") else made
            if tok.v == "[":
                return self.list()
            if tok.v == "{":
                return self.object()
        self.i -= tok.t != "eof"
        raise self.wrong("a value is expected")

    def _new_of(self) -> Node:
        if self.take("."):
            raise self.wrong("'new.target' is not part of this language")
        what = self._new_of() if self.take("new") else self.primary()
        what = self.calls(what, news=True)
        return ("new", what, self.args() if self.at("(") else [])

    def list(self) -> Node:
        out: list[Node | None] = []
        while not self.take("]"):
            if self.take(","):
                out.append(None)
                continue
            spread = self.take("...")
            made = self.assignment()
            out.append(("spread", made) if spread else made)
            if not self.at("]"):
                self.need(",")
        return ("arr", out)

    def object(self) -> Node:
        props: list[Node] = []
        while not self.take("}"):
            if self.take("..."):
                props.append(("spread", self.assignment()))
            else:
                props.append(self.prop())
            if not self.at("}"):
                self.need(",")
        return ("obj", props)

    def prop(self) -> Node:
        ends = (",", "}", ":", "(", "=")
        if self.word("async") and not (self.ahead().t == "op" and self.ahead().v in ends):
            self.next()
            key, _ = self.key()
            return ("prop", key, self.function(str(key[1]), True))
        if self.word("get", "set") and not (self.ahead().t == "op" and self.ahead().v in ends):
            raise self.wrong("fields that are computed (get, set) are not part of this language")
        key, plain = self.key()
        if self.at("("):
            return ("prop", key, self.function(str(key[1]) if key[0] == "str" else ""))
        if self.take(":"):
            return ("prop", key, self.assignment())
        if not plain:
            raise self.wrong("':' is expected")
        value: Node = ("id", key[1])
        if self.take("="):  # {a = 1}: only as the place of an assignment
            value = ("assign", "=", value, self.assignment())
        return ("prop", key, value)


STATEMENTS = {"var", "const", "function", "if", "while", "do", "for", "return", "break", "continue", "throw", "try",
              "switch", "debugger"}


def _whole(toks: list[Token]) -> Node:
    p = Parser(toks)
    made = p.expression()
    if p.tok.t != "eof":
        raise p.wrong("the end of the formula is expected")
    return made


def formula(text: str) -> Node:
    """A formula: one expression."""
    toks, _ = tokens(text)
    while len(toks) > 1 and toks[-2].t == "op" and toks[-2].v == ";":
        del toks[-2]
    return _whole(toks)


def program(text: str) -> list[Node]:
    """A program: statements, whose ``return`` gives its result."""
    return Parser(tokens(text)[0]).program()


def split(text: str, opens: str = "{{=") -> list[str | tuple[bool, str]]:
    """A text with formulas in it: its plain parts, and of every formula whether it is lenient (``{{=? … }}``) and what
    it says. The end of a formula is where the language sees it: ``}}`` inside a text of it is not one."""
    out: list[str | tuple[bool, str]] = []
    pos = 0
    while (at := text.find(opens, pos)) >= 0:
        if at > pos:
            out.append(text[pos:at])
        at += len(opens)
        lenient = text.startswith("?", at)
        at += lenient
        _, end = tokens(text, at, "}}")
        out.append((lenient, text[at:end - 2]))
        pos = end
    if pos < len(text):
        out.append(text[pos:])
    return out
