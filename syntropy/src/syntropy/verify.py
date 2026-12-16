"""Verifiers: deterministic checks that decide whether an answer is right. No model ever decides here.

A synthetic example enters a training set only when a verifier says its answer is right, and a reinforcement
learning reward is a verifier's verdict. That is how Syntropy keeps the family's rule on synthetic data: a
synthetic *task* may train a model; a synthetic *judgement* may not. A model's opinion of an answer is an agent's
judgement (``origin: agent``), so a ``judge`` verifier does not exist and asking for one is an error.

A verifier is data, so it travels with a task into ``rl.jsonl`` and a trainer can compute the reward from it::

    {"kind": "numeric", "expect": 129.5, "tol": 0.01}
    {"kind": "choice", "options": ["allow", "hold"], "expect": "hold"}
    {"kind": "tool_calls", "expect": [{"name": "refund", "arguments": {"order": "A7", "amount": 129.5}}]}

Kinds: ``exact``, ``numeric``, ``choice``, ``contains``, ``regex``, ``json``, ``tool_calls``, ``all`` (every one of
``checks``) and ``python`` (a function registered in this process with ``register``; never code in the data).

An answer is a string or a message: ``{"content", "tool_calls", "reasoning_content"}``. Verifiers read the
content (and the tool calls), never the reasoning: a right answer reached by any reasoning counts, and a wrong one
is wrong however it was argued.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

KINDS = ("exact", "numeric", "choice", "contains", "regex", "json", "tool_calls", "all", "python")
_REGISTRY: dict[str, Callable[[dict[str, Any], dict[str, Any]], Any]] = {}
_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:[ ,  ]\d{3})+|\d+)(?:[.,]\d+)?")


def register(name: str, fn: Callable[[dict[str, Any], dict[str, Any]], Any]) -> None:
    """Make ``{"kind": "python", "fn": name, ...}`` call ``fn(spec, answer)``, which returns a bool or
    ``{"ok", "why"}``. Registered in code, by whoever defines the task family: data never carries code."""
    if not name or not callable(fn):
        raise ValueError("register(name, fn) needs a name and a function")
    _REGISTRY[name] = fn


def check_spec(spec: Any) -> list[str]:
    """Problems with a verifier spec, without running it."""
    if not isinstance(spec, dict):
        return ["a verifier is an object"]
    kind = spec.get("kind")
    if kind in ("judge", "model", "llm"):
        return ["a model's verdict is not a verifier: synthetic judgements do not train (use a deterministic check, "
                "or a person's verdict)"]
    if kind not in KINDS:
        return [f"unknown verifier kind {kind!r}; known: {', '.join(KINDS)}"]
    if kind == "all":
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            return ["an 'all' verifier lists its checks"]
        return [p for c in checks for p in check_spec(c)]
    if kind == "python":
        return [] if spec.get("fn") in _REGISTRY else [f"no verifier function {spec.get('fn')!r} is registered"]
    if kind == "choice" and (not isinstance(spec.get("options"), list) or spec.get("expect") not in spec["options"]):
        return ["a choice verifier lists its options, and its expected label is one of them"]
    if kind == "numeric" and not _is_number(spec.get("expect")):
        return ["a numeric verifier expects a number"]
    if kind == "tool_calls" and not isinstance(spec.get("expect"), list):
        return ["a tool_calls verifier expects a list of calls"]
    if kind in ("exact", "contains", "regex") and spec.get("expect") in (None, "", []):
        return [f"a {kind} verifier needs what to expect"]
    return []


def check(spec: dict[str, Any], answer: Any) -> dict[str, Any]:
    """``{"ok": bool, "why": str}``: whether the answer passes the verifier. A broken spec raises."""
    problems = check_spec(spec)
    if problems:
        raise ValueError("; ".join(problems))
    msg = as_message(answer)
    ok, why = _CHECKS[spec["kind"]](spec, msg)
    return {"ok": bool(ok), "why": why}


def reward(spec: dict[str, Any], answer: Any) -> float:
    """1.0 for an answer that passes, 0.0 otherwise: a verifiable reward."""
    return 1.0 if check(spec, answer)["ok"] else 0.0


_THINK = re.compile(r"<think>.*?</think>", re.S)
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def as_message(answer: Any) -> dict[str, Any]:
    """An answer as ``{"content": str, "tool_calls": [{"name", "arguments": dict}]}``.

    A raw completion (a string, as a trainer samples it) is read the way chat templates of the Qwen family write
    it: a ``<think>`` block is reasoning and is dropped, and each ``<tool_call>`` block is a tool call, in either of
    their two formats — JSON (``{"name", "arguments"}``, Qwen3 and Hermes) or XML (``<function=NAME>`` with one
    ``<parameter=ARG>value</parameter>`` per argument, Qwen3.5 and Qwen3-Coder; a value that reads as JSON, such
    as a number, is taken as that)."""
    if isinstance(answer, str) or answer is None:
        text = _THINK.sub("", answer or "")
        if "</think>" in text:  # a template that opens the block in the prompt leaves only its end here
            text = text.split("</think>", 1)[1]
        raw = [{"function": _loads(block)} for block in _TOOL_CALL.findall(text)]
        answer = {"content": _TOOL_CALL.sub("", text).strip(), "tool_calls": raw}
    if not isinstance(answer, dict):
        raise TypeError(f"an answer is a string or a message, not {type(answer).__name__}")
    calls = []
    for call in answer.get("tool_calls") or []:
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"__unparsed__": args}
        calls.append({"name": str(fn.get("name") or ""), "arguments": args if isinstance(args, dict) else {}})
    return {"content": str(answer.get("content") or ""), "tool_calls": calls}


# -- the kinds ------------------------------------------------------------------------------------------------------
def _norm(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _exact(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    wanted = spec["expect"] if isinstance(spec["expect"], list) else [spec["expect"]]
    got = _norm(msg["content"]) if not spec.get("case") else " ".join(msg["content"].split())
    ok = any(got == (_norm(w) if not spec.get("case") else " ".join(str(w).split())) for w in wanted)
    return ok, "matches" if ok else f"expected {wanted[0]!r}"


def _numbers(text: str) -> list[float]:
    out = []
    for raw in _NUMBER.findall(text):
        s = raw.replace(" ", "").replace(" ", "").replace(" ", "")
        if "," in s and "." in s:
            s = s.replace(",", "")
        elif s.count(",") == 1 and len(s.split(",")[1]) != 3:
            s = s.replace(",", ".")  # a decimal comma
        else:
            s = s.replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            continue
    return out


def _numeric(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    """The answer's figure is its last number (or ``field`` of its JSON); within ``tol`` (absolute, 0.005 by
    default) or ``rel`` (relative) of the expected one."""
    want = float(spec["expect"])
    value: float | None = None
    if spec.get("field"):
        data = _json(msg["content"])
        got = data.get(spec["field"]) if isinstance(data, dict) else None
        value = float(got) if _is_number(got) else None
    else:
        found = _numbers(msg["content"])
        value = found[-1] if found else None
    if value is None:
        return False, "no number in the answer"
    tol = float(spec.get("tol", 0.005))
    if spec.get("rel") is not None:
        tol = max(tol, abs(want) * float(spec["rel"]))
    ok = math.isclose(value, want, abs_tol=tol, rel_tol=0.0)
    return ok, f"{value:g} {'=' if ok else '≠'} {want:g}"


def _label(text: str) -> str:
    first = next((line for line in str(text).splitlines() if line.strip()), "")
    data = _json(text)
    if isinstance(data, dict):
        for key in ("label", "decision", "verdict", "answer"):
            if isinstance(data.get(key), str):
                return _norm(data[key])
    return _norm(re.sub(r"^[\W_]+|[\W_]+$", "", first.split(":")[-1] if ":" in first[:20] else first))


def _choice(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    """The first line (or a ``label``/``decision`` in JSON) is one of the options, and the expected one."""
    options = {_norm(o): o for o in spec["options"]}
    got = _label(msg["content"])
    if got not in options:
        first = re.sub(r"\W+$", "", got.split(" ")[0]) if got else ""
        got = first if first in options else got
    if got not in options:
        return False, f"the answer is none of {list(spec['options'])}"
    ok = options[got] == spec["expect"]
    return ok, f"{options[got]!r}" + ("" if ok else f", expected {spec['expect']!r}")


def _contains(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    wanted = spec["expect"] if isinstance(spec["expect"], list) else [spec["expect"]]
    text = _norm(msg["content"])
    missing = [w for w in wanted if _norm(w) not in text]
    banned = [w for w in spec.get("not", []) if _norm(w) in text]
    if missing:
        return False, f"missing {missing[:3]}"
    if banned:
        return False, f"says {banned[:3]}"
    return True, "contains every expected part"


def _regex(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    ok = re.search(str(spec["expect"]), msg["content"], flags=re.S | (0 if spec.get("case") else re.I)) is not None
    return ok, "matches" if ok else "does not match"


def _json(text: str) -> Any:
    s = str(text).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.S)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _json_kind(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    """The answer is JSON (alone or in one fenced block), has every key of ``require`` and the values of
    ``equals`` (numbers within ``tol``)."""
    data = _json(msg["content"])
    if data is None:
        return False, "not JSON"
    if not isinstance(data, dict):
        return (not spec.get("require") and not spec.get("equals")), "JSON, not an object"
    missing = [k for k in spec.get("require", []) if k not in data]
    if missing:
        return False, f"missing keys {missing[:3]}"
    for key, want in (spec.get("equals") or {}).items():
        if not _same(data.get(key), want, float(spec.get("tol", 0.005))):
            return False, f"{key} is {data.get(key)!r}, expected {want!r}"
    return True, "the expected JSON"


def _same(got: Any, want: Any, tol: float) -> bool:
    if _is_number(want) and _is_number(got):
        return math.isclose(float(got), float(want), abs_tol=tol, rel_tol=0.0)
    if isinstance(want, str) and _is_number(got) or isinstance(got, str) and _is_number(want):
        a, b = _as_number(got), _as_number(want)  # a template that writes arguments as text ("129.5", "123")
        if _is_number(a) and _is_number(b):
            return math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0.0)
        return _norm(str(got)) == _norm(str(want))
    if isinstance(want, str) and isinstance(got, str):
        return _norm(got) == _norm(want)
    if isinstance(want, dict) and isinstance(got, dict):
        return all(_same(got.get(k), v, tol) for k, v in want.items())
    if isinstance(want, list) and isinstance(got, list):
        return len(got) == len(want) and all(_same(g, w, tol) for g, w in zip(got, want))
    return got == want


def _tool_calls(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    """The answer's tool calls are the expected ones: the same names, in order unless ``ordered`` is false, each
    with at least the expected arguments (numbers within ``tol``); ``extra`` (false by default) allows calls beyond
    them. An expected call with ``"arguments": null`` checks the name only."""
    want, got = spec["expect"], list(msg["tool_calls"])
    tol = float(spec.get("tol", 0.005))
    if not want:
        return (not got), "no call, as expected" if not got else f"called {got[0]['name']!r}, expected no call"

    def fits(g: dict[str, Any], w: dict[str, Any]) -> bool:
        if g["name"] != w.get("name"):
            return False
        args = w.get("arguments")
        return args is None or all(_same(g["arguments"].get(k), v, tol) for k, v in args.items())

    if spec.get("ordered", True):
        if len(got) < len(want) or (len(got) > len(want) and not spec.get("extra")):
            return False, f"{len(got)} call(s), expected {len(want)}"
        i = 0
        for g in got:
            if i < len(want) and fits(g, want[i]):
                i += 1
            elif not spec.get("extra"):
                w = want[min(i, len(want) - 1)]
                if g["name"] != w.get("name"):
                    return False, f"call {g['name']!r} is not the expected {w.get('name')!r}"
                off = next(k for k, v in (w.get("arguments") or {}).items()
                           if not _same(g["arguments"].get(k), v, tol))
                return False, f"call {g['name']!r} has {off}={g['arguments'].get(off)!r}, expected {w['arguments'][off]!r}"
        return i == len(want), "the expected calls" if i == len(want) else f"{len(want) - i} expected call(s) missing"
    left = list(got)
    for w in want:
        hit = next((g for g in left if fits(g, w)), None)
        if hit is None:
            return False, f"no call fits {w.get('name')!r} with its arguments"
        left.remove(hit)
    if left and not spec.get("extra"):
        return False, f"unexpected call {left[0]['name']!r}"
    return True, "the expected calls"


def _all(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    for sub in spec["checks"]:
        ok, why = _CHECKS[sub["kind"]](sub, msg)
        if not ok:
            return False, why
    return True, "every check passed"


def _python(spec: dict[str, Any], msg: dict[str, Any]) -> tuple[bool, str]:
    res = _REGISTRY[spec["fn"]](spec, msg)
    if isinstance(res, dict):
        return bool(res.get("ok")), str(res.get("why") or "")
    return bool(res), spec["fn"]


_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _loads(text: str) -> dict[str, Any]:
    """One tool-call block: JSON, or the XML of ``<function=…>`` and ``<parameter=…>``."""
    xml = _XML_FUNCTION.search(text)
    if xml and not text.lstrip().startswith("{"):
        args: dict[str, Any] = {}
        for name, raw in _XML_PARAMETER.findall(xml.group(2)):
            try:
                args[name] = json.loads(raw)
            except json.JSONDecodeError:
                args[name] = raw
        return {"name": xml.group(1), "arguments": args}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"name": "", "arguments": {"__unparsed__": text}}
    return data if isinstance(data, dict) else {"name": "", "arguments": {}}


def _as_number(x: Any) -> Any:
    """A number written as text ("123", "12.50") as that number; anything else as it is."""
    if isinstance(x, str):
        try:
            value = float(x.strip())
        except ValueError:
            return x
        return value if math.isfinite(value) else x
    return x


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


_CHECKS: dict[str, Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]]] = {
    "exact": _exact, "numeric": _numeric, "choice": _choice, "contains": _contains, "regex": _regex,
    "json": _json_kind, "tool_calls": _tool_calls, "all": _all, "python": _python,
}
