"""The family together. Every framework's ``src`` goes on the path, so these tests run from a checkout without
installing anything; live keys in the environment are removed, so nothing here can reach a paid API."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORKS = ("neuronium", "syntropy", "pygmalion")
for _name in FRAMEWORKS:
    sys.path.insert(0, str(ROOT / _name / "src"))

_NAMES = ("PROVIDER", "MODEL", "BASE_URL", "API_KEY_ENV", "EMBED_PROVIDER", "EMBED_MODEL", "EMBED_BASE_URL",
          "PERMISSIONS", "HOME", "API_KEY", "API_TOKEN")
LIVE_VARS = tuple(f"{p}_{n}" for p in ("NEURONIUM", "NEUROGRAD") for n in _NAMES) + (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in LIVE_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
