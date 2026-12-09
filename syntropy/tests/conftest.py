"""Shared fixtures. The suite runs from a checkout, uninstalled, offline and deterministic. Syntropy calls no
model, but live keys in the environment are removed anyway, as in every suite of the family: a configured
machine must never be able to turn a test into a paid API call."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # the suite runs from a checkout, uninstalled

_NAMES = ("PROVIDER", "MODEL", "BASE_URL", "API_KEY", "API_TOKEN")
LIVE_VARS = tuple(f"{p}_{n}" for p in ("NEURONIUM", "NEUROGRAD") for n in _NAMES) + (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in LIVE_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def entry() -> Callable[..., dict[str, Any]]:
    """``entry(action, **fields)`` → a valid ``journal/1`` entry about a run, a minute after the previous one.

    Defaults: a person's (``origin: human``) personal verdict; any field can be overridden, ``None`` included."""
    counter = itertools.count(1)

    def make(action: str, **fields: Any) -> dict[str, Any]:
        n = next(counter)
        run = fields.pop("run_id", f"run_{n:03d}")
        e: dict[str, Any] = {
            "format": "neurograd.journal/1", "id": f"jr_{n:04d}",
            "ts": f"2026-12-01T10:{n // 60:02d}:{n % 60:02d}+00:00",
            "actor": {"kind": "person", "id": "p_1"}, "origin": "human", "scope": {"level": "personal", "id": "p_1"},
            "action": action, "target": {"kind": "run", "id": run, "version": None}, "run_id": run,
            "task": None, "task_type": None, "output": None, "correction": None, "reason": None, "rating": None,
            "checklist": None, "candidates": [], "supersedes": None, "data": {},
        }
        e.update(fields)
        return e

    return make
