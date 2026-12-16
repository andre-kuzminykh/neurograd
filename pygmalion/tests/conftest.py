"""Shared fixtures. The suite runs from a checkout, uninstalled, offline and deterministic. Pygmalion calls no
model, but live keys in the environment are removed anyway, as in every suite of the family: a configured
machine must never be able to turn a test into a paid API call.

The persona below is synthetic: no real person's data is used anywhere in these tests."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # the suite runs from a checkout, uninstalled

_NAMES = ("PROVIDER", "MODEL", "BASE_URL", "API_KEY", "API_TOKEN")
LIVE_VARS = tuple(f"{p}_{n}" for p in ("NEURONIUM", "NEUROGRAD") for n in _NAMES) + (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY")

OPS_LEAD: dict[str, Any] = {
    "id": "persona_ops",
    "born": "1990-04-12",
    "traits": "A synthetic operations lead: reads the numbers before the prose, impatient with long forms.",
    "big5": {"O": 0.55, "C": 0.6, "E": 0.45, "A": 0.5, "N": 0.4},
    "events": [
        {"id": "school", "start": "1997-09-01", "end": "2007-06-30", "kind": "education",
         "text": "School in a river town; liked maths olympiads", "salience": 0.4, "valence": 0.3},
        {"id": "first_job", "at": "2012-09-01", "kind": "job",
         "text": "First job in a call centre, reading long scripts on the phone", "salience": 0.7, "valence": -0.5},
        {"id": "spam", "at": "2019-03-10", "kind": "app", "text": "A shopping app sent push notifications every hour",
         "salience": 0.8, "valence": -0.8, "big5": {"N": 0.1}, "half_life_days": 365,
         "preferences": [{"topic": "push notifications", "value": "dislikes"}]},
        {"id": "river_town", "start": "2020-01-01", "end": "2024-06-30", "kind": "home",
         "text": "Lived by the river and cycled to the warehouse", "salience": 0.5, "valence": 0.6},
        {"id": "digest", "at": "2025-02-01", "kind": "work",
         "text": "Moved the team to a weekly email digest and loved it", "salience": 0.6, "valence": 0.7,
         "preferences": [{"topic": "email digest", "value": "likes"}]},
        {"id": "quiet_app", "at": "2026-05-01", "kind": "app",
         "text": "A delivery app with quiet, useful push notifications", "salience": 0.5, "valence": 0.4,
         "preferences": [{"topic": "push notifications", "value": "likes"}]},
    ],
}


# The same synthetic lead with a look, people around them, and records that say who knows them and what they touch.
RICH: dict[str, Any] = {
    **copy.deepcopy(OPS_LEAD),
    "id": "persona_rich",
    "name": "Ops lead (synthetic)",
    "human": [
        {"id": "build", "kind": "appearance", "text": "Tall, short dark hair",
         "assets": [{"uri": "assets/build.png", "media": "image/png"}]},
        {"id": "glasses", "kind": "appearance", "text": "Wears thin-rimmed glasses", "start": "2015-01-01"},
        {"id": "beard_phase", "kind": "appearance", "text": "Kept a short beard", "start": "2016-01-01",
         "end": "2020-01-01"},
        {"id": "voice", "kind": "voice", "text": "Low, calm voice; speaks fast",
         "assets": [{"uri": "assets/voice.wav", "sha256": "a" * 64}]},
        {"id": "lists", "kind": "style", "text": "Writes short messages in lists", "start": "2012-09-01"},
    ],
    "relations": [
        {"id": "sibling_1", "role": "sibling", "closeness": 0.8, "text": "A younger sibling; they call on Sundays"},
        {"id": "colleague_1", "role": "colleague", "start": "2021-03-01", "closeness": 0.6},
        {"id": "manager_1", "role": "manager", "start": "2012-09-01", "end": "2014-12-31", "closeness": 0.3},
        {"id": "mentor_1", "role": "mentor", "start": "2027-01-01", "closeness": 0.9},
    ],
}
RICH["events"] = [
    {**e, **extra} for e, extra in zip(RICH["events"], (
        {"motivations": ["cognitive"]},
        {"source": "self", "people": ["manager_1"], "quote": "I read the same script forty times a day."},
        {"source": "record"},
        {},
        {"source": "self", "people": ["colleague_1"], "motivations": ["self_realization"]},
        {},
    ))
] + [
    {"id": "wedding", "at": "2024-08-10", "kind": "family", "text": "Helped to organise the sibling's wedding",
     "salience": 0.8, "valence": 0.8, "people": ["sibling_1"], "motivations": ["reproductive", "altruistic"]},
]


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in LIVE_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def ops_lead() -> dict[str, Any]:
    """The synthetic persona as a dict (a fresh copy: tests may change it)."""
    return copy.deepcopy(OPS_LEAD)


@pytest.fixture
def rich_data() -> dict[str, Any]:
    """The richer synthetic persona as a dict (a fresh copy)."""
    return copy.deepcopy(RICH)


@pytest.fixture
def rich(rich_data):
    from pygmalion import Persona

    return Persona.from_dict(rich_data)


@pytest.fixture
def persona(ops_lead):
    from pygmalion import Persona

    return Persona.from_dict(ops_lead)
