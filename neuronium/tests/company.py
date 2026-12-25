"""A company for tests: an engine with a scripted model, and people and employees over it."""
from __future__ import annotations

from typing import Any, Callable

from neuronium.company import Company
from neuronium.company.access import Person

CONFIG = {"harness": {"engine": "loop", "fast_path": False}, "learn": {"explore": False},
          "model": {"provider": "openai", "name": "main-model"},
          "models": {"small": {"provider": "openai-compatible", "name": "qwen", "base_url": "http://127.0.0.1:1/v1"},
                     "tuned": {"provider": "openai-compatible", "name": "qwen-tuned", "base_url": "http://127.0.0.1:1/v1"}}}
GOOD = {"pass": True, "score": 0.9, "issues": []}


class Clock:
    """A clock a test moves."""

    def __init__(self, at: float = 1_800_000_000.0) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at

    def add(self, seconds: float) -> None:
        self.at += seconds


def merged(base: dict[str, Any], more: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    for k, v in (more or {}).items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build(make_engine: Callable[..., Any], handlers: dict[str, Any] | None = None,
          config: dict[str, Any] | None = None, **kw: Any) -> tuple[Company, Any, Clock]:
    """(the company, its scripted model, its clock)."""
    engine, model = make_engine({"loop": "Hello.", "verify": GOOD, **(handlers or {})}, merged(CONFIG, config), **kw)
    clock = Clock()
    return Company(engine, clock=clock), model, clock


def person(c: Company, name: str = "Anna", role: str = "member", **kw: Any) -> Person:
    return c.add_person(c.me, name=name, role=role, **kw)


def employee(c: Company, name: str = "Suppliers", **kw: Any) -> Any:
    return c.add_employee(c.me, {"name": name, "does": f"works on {name}", **kw})


def last(c: Company) -> dict[str, Any]:
    """The newest line of the record of access."""
    return c.audit(limit=1)[0]
