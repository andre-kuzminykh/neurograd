"""Synthetic tasks, made where the plan says a Work Model is weak, and kept only when a verifier passes them.

A **task family** is a kind of business task written once: a template with slots, the values each slot draws
from, and a function that computes from the drawn slots what a right result is, as a verifier
(``syntropy.verify``). "Refund an order delivered {days} days ago for {amount}" with a rule that says whether the
refund is allowed and how much is one family; every draw is a new task whose answer is known without asking a
model. Families are Python (``Family``) because the rule is code; fixed cases can also come as JSON lines.

``synthesize(plan, families, teacher=…)`` draws as many tasks for each slice as the plan gives it, asks a
**teacher** (any object with ``sample(messages, tools=, n=, seed=)``; ``OpenAICompatTeacher`` talks to vLLM,
llama.cpp, Ollama or any OpenAI-compatible server) for ``samples`` answers to each, and has the task's verifier
decide every answer. Nothing a model says about an answer counts. The result keeps, per task:

* the answers that passed (supervised examples) and those that failed (the rejected side of preference pairs and
  the negatives of binary feedback), each with the verifier's reason;
* the task with its verifier (a reinforcement learning prompt: the reward is computed again on the trainer's own
  samples), and the teacher's pass rate on it. Tasks the teacher sometimes solves and sometimes not are the ones a
  group-relative method learns most from; those it always or never solves give a group no contrast.

A family can also give a right answer by construction (``reference``), so a model is not needed at all: a
decision family whose rule computes the label is a supervised example by itself. Everything made here is
``origin: synthetic`` and says which family, which slots, which teacher and which verifier made it.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

from . import verify
from .roles import ROLES

SYNTHESIS = "syntropy.synthesis/1"


@runtime_checkable
class Teacher(Protocol):
    name: str

    def sample(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, n: int = 1,
               seed: int = 0) -> list[dict[str, Any]]: ...


@dataclass
class Family:
    """A kind of task, written once and drawn many times.

    * ``template`` — the user's message, with ``{slot}`` fields; ``system`` — an optional system message (it may
      use the slots too); ``tools`` — the tools offered, as OpenAI-style function schemas;
    * ``slots`` — the values each slot draws from; ``fill(slots)`` adds fields computed from the drawn ones
      (a date from a number of days, a total from prices); ``keep(slots)`` rejects a combination that makes no
      sense;
    * ``verify(slots)`` — the verifier of a right result for this draw (``syntropy.verify``);
    * ``reference(slots)`` — optionally, a right answer by construction (a string or a message)."""

    id: str
    role: str
    task_type: str
    template: str
    slots: dict[str, Sequence[Any]]
    verify: Callable[[dict[str, Any]], dict[str, Any]]
    system: str | None = None
    tools: list[dict[str, Any]] | None = None
    fill: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    keep: Callable[[dict[str, Any]], bool] | None = None
    reference: Callable[[dict[str, Any]], Any] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"family {self.id!r}: role must be one of {', '.join(ROLES)}")
        if not self.slots or any(not list(v) for v in self.slots.values()):
            raise ValueError(f"family {self.id!r}: every slot draws from at least one value")

    def draw(self, rng: random.Random) -> dict[str, Any] | None:
        slots = {k: rng.choice(list(v)) for k, v in sorted(self.slots.items())}
        if self.fill:
            slots.update(self.fill(dict(slots)))
        if self.keep and not self.keep(dict(slots)):
            return None
        return slots

    def instance(self, slots: dict[str, Any]) -> dict[str, Any]:
        spec = self.verify(dict(slots))
        problems = verify.check_spec(spec)
        if problems:
            raise ValueError(f"family {self.id!r} made a bad verifier: " + "; ".join(problems))
        messages = ([{"role": "system", "content": self.system.format(**slots)}] if self.system else [])
        messages.append({"role": "user", "content": self.template.format(**slots)})
        key = json.dumps(slots, sort_keys=True, ensure_ascii=False, default=str)
        inst = {"id": f"syn_{self.id}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]}", "family": self.id,
                "role": self.role, "task_type": self.task_type, "messages": messages, "verify": spec,
                "slots": json.loads(key), "origin": "synthetic"}
        if self.tools:
            inst["tools"] = self.tools
        if self.reference:
            inst["reference"] = self.reference(dict(slots))
        return inst


def case(record: dict[str, Any]) -> dict[str, Any]:
    """A fixed task from a JSON line: ``{"id", "role", "task_type", "messages" or "task", "tools"?, "verify",
    "reference"?, "origin"?}``. ``origin`` is ``synthetic`` (made up) unless it says ``reference`` (real-world
    data someone vouches for)."""
    if record.get("role") not in ROLES:
        raise ValueError(f"case {record.get('id')!r}: role must be one of {', '.join(ROLES)}")
    problems = verify.check_spec(record.get("verify"))
    if problems:
        raise ValueError(f"case {record.get('id')!r}: " + "; ".join(problems))
    messages = record.get("messages") or [{"role": "user", "content": str(record.get("task") or "")}]
    if not any(m.get("role") == "user" and str(m.get("content") or "").strip() for m in messages):
        raise ValueError(f"case {record.get('id')!r} has no task")
    origin = record.get("origin", "synthetic")
    if origin not in ("synthetic", "reference"):
        raise ValueError(f"case {record.get('id')!r}: origin is synthetic or reference, not {origin!r}")
    key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    out = {"id": str(record.get("id") or "case_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]),
           "family": str(record.get("family") or "case"), "role": record["role"],
           "task_type": str(record.get("task_type") or "untyped"), "messages": messages,
           "verify": record["verify"], "slots": {}, "origin": origin}
    for k in ("tools", "reference"):
        if record.get(k) is not None:
            out[k] = record[k]
    return out


def matches(slice_: str, task_type: str) -> bool:
    """Whether a family of this task type serves a plan's slice: the same, or one inside the other (by ``.``)."""
    s, t = slice_.strip().lower(), task_type.strip().lower()
    return s == t or s.startswith(t + ".") or t.startswith(s + ".") or s in ("*", "all")


def synthesize(plan: dict[str, Any] | Iterable[dict[str, Any]], families: Iterable[Family] = (), *,
               cases: Iterable[dict[str, Any]] = (), teacher: Teacher | None = None, samples: int = 4,
               seed: int = 0, max_draws: int = 20) -> dict[str, Any]:
    """Draw tasks for every slice the plan gives examples to, sample the teacher, verify every answer.

    ``plan`` is a ``syntropy.plan/1`` (or its items): each item's ``examples`` is how many distinct tasks to
    make for its role and slice. Families whose task type fits the slice are used; when none fits, the role's
    families are, and the report says so. ``cases`` are fixed tasks, used before drawing. With no teacher,
    only answers by construction (``reference``) exist. Deterministic for the same inputs and ``seed``
    (the teacher's own randomness aside)."""
    items = plan["items"] if isinstance(plan, dict) else list(plan)
    fams = list(families)
    fixed = [case(c) if "slots" not in c else c for c in cases]
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    report: list[dict[str, Any]] = []
    for item in items:
        want = int(item.get("examples") or 0)
        if want <= 0:
            continue
        role, slice_ = item["role"], str(item["slice"])
        pool = [f for f in fams if f.role == role and matches(slice_, f.task_type)]
        fallback = not pool
        if fallback:
            pool = [f for f in fams if f.role == role]
        made: list[dict[str, Any]] = []
        for c in fixed:
            if len(made) >= want:
                break
            if c["role"] == role and c["id"] not in seen and (matches(slice_, c["task_type"]) or fallback):
                made.append(c)
                seen.add(c["id"])
        rng = random.Random(f"{seed}:{role}:{slice_}")
        draws = 0
        while pool and len(made) < want and draws < max_draws * want:
            draws += 1
            fam = pool[draws % len(pool)] if len(pool) > 1 else pool[0]
            slots = fam.draw(rng)
            if slots is None:
                continue
            inst = fam.instance(slots)
            if inst["id"] in seen:
                continue
            seen.add(inst["id"])
            made.append(inst)
        for inst in made:
            records.append(_answer(inst, teacher, samples, seed))
        report.append({"role": role, "slice": slice_, "wanted": want, "made": len(made),
                       "families": sorted({m["family"] for m in made}), "fallback": fallback and bool(pool),
                       "short": want - len(made),
                       "why_short": ("" if len(made) >= want else
                                     "no family or case for this role" if not pool and len(made) == 0 else
                                     "the families ran out of distinct tasks")})
    return {"format": SYNTHESIS, "seed": seed, "samples": samples,
            "teacher": getattr(teacher, "name", None) if teacher else None,
            "records": records, "report": report, "families": _family_stats(records)}


def _answer(inst: dict[str, Any], teacher: Teacher | None, samples: int, seed: int) -> dict[str, Any]:
    answers: list[dict[str, Any]] = []
    if inst.get("reference") is not None:
        msg = _message(inst["reference"])
        answers.append({"message": msg, **verify.check(inst["verify"], msg), "by": "reference"})
    if teacher is not None and samples > 0:
        s = int(hashlib.sha256(f"{seed}:{inst['id']}".encode("utf-8")).hexdigest()[:8], 16)
        try:
            out = teacher.sample(inst["messages"], tools=inst.get("tools"), n=samples, seed=s)
        except Exception as exc:  # a teacher that fails is reported on the task, never silently skipped
            inst = {**inst, "teacher_error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            out = []
        for m in out:
            msg = _message(m)
            answers.append({"message": msg, **verify.check(inst["verify"], msg), "by": f"teacher:{teacher.name}"})
    taught = [a for a in answers if a["by"] != "reference"]
    rate = (sum(a["ok"] for a in taught) / len(taught)) if taught else None
    return {"instance": inst, "answers": answers, "teacher_pass": rate}


def _message(answer: Any) -> dict[str, Any]:
    if isinstance(answer, str):
        return {"role": "assistant", "content": answer}
    if not isinstance(answer, dict):
        raise TypeError("an answer is a string or a message")
    out = {"role": "assistant", "content": str(answer.get("content") or "")}
    if answer.get("reasoning_content"):
        out["reasoning_content"] = str(answer["reasoning_content"])
    if answer.get("tool_calls"):
        out["tool_calls"] = [_tool_call(c) for c in answer["tool_calls"]]
    return out


def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return {"type": "function", "function": {"name": str(fn.get("name") or ""), "arguments": args or {}}}


def _family_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        f = out.setdefault(r["instance"]["family"], {"tasks": 0, "solved": 0, "mixed": 0, "never": 0,
                                                     "teacher_errors": 0})
        f["tasks"] += 1
        f["solved"] += any(a["ok"] for a in r["answers"])
        p = r["teacher_pass"]
        f["mixed"] += p is not None and 0 < p < 1
        f["never"] += p == 0
        f["teacher_errors"] += "teacher_error" in r["instance"]
    return out


class OpenAICompatTeacher:
    """A teacher behind an OpenAI-compatible chat API: vLLM, SGLang, llama.cpp's server, Ollama, or a provider.

    The key is read from the environment variable ``api_key_env`` names (none for a local server) and is sent
    only in the request's header. ``extra`` goes into every request's body as is (``{"chat_template_kwargs":
    {"enable_thinking": true}}`` for vLLM, ``{"reasoning_effort": "high"}``). Check the teacher's terms of use
    before training on its answers: some providers forbid training a model on them; an open-weight teacher under
    a permissive licence does not."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8000/v1", *, api_key_env: str | None = None,
                 temperature: float = 0.8, max_tokens: int = 2048, timeout: float = 300,
                 extra: dict[str, Any] | None = None, name: str | None = None) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key_env, self.temperature, self.max_tokens = api_key_env, temperature, max_tokens
        self.timeout, self.extra = timeout, dict(extra or {})
        self.name = name or model

    def sample(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, n: int = 1,
               seed: int = 0) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "n": n, "seed": seed,
                                "temperature": self.temperature, "max_tokens": self.max_tokens, **self.extra}
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if self.api_key_env and not key:
            raise RuntimeError(f"the teacher's key variable {self.api_key_env} is not set")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode("utf-8"), headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"the teacher answered {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from None
        out = []
        for choice in data.get("choices") or []:
            m = choice.get("message") or {}
            out.append({"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [],
                        "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or ""})
        return out


@dataclass
class ScriptedTeacher:
    """A teacher for tests and dry runs: ``answer(messages, i)`` gives the i-th sample. Says it is one."""

    answer: Callable[[list[dict[str, Any]], int], Any]
    name: str = "scripted"
    calls: list[int] = field(default_factory=list)

    def sample(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, n: int = 1,
               seed: int = 0) -> list[dict[str, Any]]:
        self.calls.append(n)
        return [_as_dict(self.answer(messages, i)) for i in range(n)]


def _as_dict(a: Any) -> dict[str, Any]:
    return {"content": a} if isinstance(a, str) else dict(a)
