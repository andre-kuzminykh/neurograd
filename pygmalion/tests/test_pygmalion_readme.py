"""The READMEs' examples run, and what they show is what the code gives: a document never claims more than the code."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from pygmalion import PersonaSimulator, load_personas

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_the_readme_examples_give_what_they_show(name) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    persona, self_, prompt = re.findall(r"```python\n(.*?)```", text, re.S)[:3]
    ns: dict = {}
    exec(compile(persona + self_ + prompt, name, "exec"), ns)  # noqa: S102 — the package's own documentation
    ops, me, out = ns["ops"], ns["me"], ns["out"]
    shown = re.search(r"```\n(# Persona-time prompt.*?)\n```", text, re.S).group(1)
    assert out["text"] == shown
    assert out["used"]["events"] == ["spam", "digest"]
    assert ops.stage("2026-12-01") == "young adulthood" and ops.epoch("2026-12-01")["number"] == "III"
    assert ops.big5("2026-12-01") == {"O": 0.6006, "C": 0.7305, "E": 0.4, "A": 0.6011, "N": 0.3704}
    assert [b["remembered"] for b in me.by_epoch("2026-12-01")] == [0, 0, 3]
    sim = PersonaSimulator({"persona_ops": ops})
    first, second = re.findall(r'\{"id": "digest", "text": "([^"]+)"\},\s*\{"id": "push", "text": "([^"]+)"\}', text)[0]
    preds = sim.predict("persona_ops", "2026-12-01", [{"id": "digest", "text": first}, {"id": "push", "text": second}])
    assert [p["p"] for p in preds] == [0.8498, 0.162]


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_the_readme_file_example_loads(name) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    data = json.loads(re.search(r"```json\n(\{\"format\".*?)```", text, re.S).group(1))
    assert data["format"] == "pygmalion.personas/1"
    persona = load_personas(data)["persona_ops"]
    assert persona.circle("2026-12-01")[0]["id"] == "colleague_1"


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_the_readme_memory_example_gives_what_it_shows(name) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    code = next(block for block in re.findall(r"```python\n(.*?)```", text, re.S) if "Memory()" in block)
    ns: dict = {}
    exec(compile(code, name, "exec"), ns)  # noqa: S102 — the package's own documentation
    ctx = ns["ctx"]
    shown = re.search(r"```\n(## (?:The relationship|Отношения).*?)\n```", text, re.S).group(1)
    assert ctx["text"].endswith("\n" + shown)
    assert "user_42" not in ctx["text"] and "user_42" not in json.dumps(ctx["used"])
    assert ns["mem"].forget("user_42")["events"] == 2


@pytest.mark.parametrize("name", ["README.md", "README.ru.md"])
def test_the_readme_summaries_example_runs(name) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    code = next(block for block in blocks if "Summaries()" in block)
    ns: dict = {}
    exec(compile(blocks[0] + blocks[2] + code, name, "exec"), ns)  # noqa: S102 — the package's own documentation
    store = ns["store"]
    assert len(store) > 0 and any(s.reflection and s.level == "life" for s in store)
    out = ns["persona_time_prompt"](ns["ops"], "2026-12-01", summaries=store)
    assert "[looking back from 2026-12-01]" in out["text"]
