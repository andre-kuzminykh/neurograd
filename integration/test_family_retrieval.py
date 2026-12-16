"""Pygmalion's memory searched by Neuronium: the passages of ``neurograd.retrieval/1`` in the host's store, through
the Retriever protocol only (neither framework imports the other; the test wires them as a host would).

The embedder here stands in for an embedding model: it maps a few words to shared concepts, so a question can find a
record that shares no word with it — something only the host's vectors can do. Every persona is synthetic."""
from __future__ import annotations

import math
from typing import Any

from neuronium import Engine
from neuronium.data.passages import SqlitePassages
from pygmalion import Persona, PersonaSimulator, Store, persona_time_prompt

NOW = "2026-12-20T12:00"


class Concepts:
    offline = False
    min_similarity = 0.5
    CONCEPTS = {"newsletter": 0, "digest": 0, "bulletin": 0, "flat": 1, "apartment": 1}

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0, 0.0, 0.01]
            for word in text.lower().replace(".", " ").split():
                if word in self.CONCEPTS:
                    v[self.CONCEPTS[word]] += 1.0
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


def bearing(prompt: dict[str, Any]) -> str:
    """The section of a persona-time prompt that answers its question."""
    return prompt["text"].split("## Bearing on:", 1)[1].split("\n## ", 1)[0]


def _store(retriever: Any) -> Store:
    st = Store(retriever=retriever)
    st.add(Persona(id="asst", kind="assistant", born="2026-01-15"))
    for uid in ("u_17", "u_42"):
        st.add(Persona(id=uid, born="1990-04-12"))
        st.meet("asst", uid, at="2026-02-01", role_a="user", role_b="assistant")
    st.interact("asst", "u_17", at="2026-02-03T10:00", kind="chat", interaction="digest",
                text_a="Planned a weekly email digest", text_b="Asked for a weekly email digest")
    st.interact("asst", "u_42", at="2026-03-05", kind="chat", interaction="move",
                text_a="Helped compare apartment listings", text_b="Compared apartment listings")
    st.record("u_17", {"id": "flat", "kind": "life", "text": "Moved to a new flat", "at": "2026-05-01"})
    return st


def test_a_record_is_found_by_meaning_through_the_host_and_only_in_its_scope() -> None:
    host = SqlitePassages(":memory:", Concepts())
    st = _store(host)
    assert host.count("pygmalion") == 5  # both sides of each interaction, and the user's own record
    found = st.context("asst", "u_17", NOW, query="newsletter")
    assert "weekly email digest" in bearing(found["listener_prompt"])  # the user's side, found by meaning
    lexical = st.persona("u_17", "self+asst")  # the same scope, searched by its words alone
    assert "Nothing remembered" in bearing(persona_time_prompt(lexical, NOW, query="newsletter", scope="self+asst"))
    apartment = st.context("asst", "u_17", NOW, query="apartment")
    assert "new flat" in bearing(apartment["listener_prompt"])  # the user's own record, by meaning
    assert "listings" not in apartment["text"]  # the other user's, never
    st.forget("u_17")
    assert host.count("pygmalion") == 2  # u_17's own and the assistant's side of their interaction went
    assert host.search("pygmalion", "newsletter", owner="asst") == []
    host.close()


def test_an_engine_hands_pygmalion_its_search(tmp_path) -> None:
    persona = {"id": "persona_buyer", "born": "1985-07-01", "traits": "A synthetic procurement manager.",
               "events": [{"id": "e1", "at": "2021-03-01", "kind": "vendor", "salience": 0.8,
                           "text": "A vendor sent a weekly digest nobody asked for"}]}
    with Engine(tmp_path, config={"plugins": {"pygmalion": {"use": "pygmalion.simulator:PersonaSimulator",
                                                            "options": {"personas": {"persona_buyer": persona}}}}},
                env={}) as engine:
        sim = engine.plugins.loaded["pygmalion"]
        assert isinstance(sim, PersonaSimulator) and sim.index is not None
        assert sim.index.retriever is engine.passages and engine.passages.count("pygmalion") == 1
        assert [h["id"] for h in engine.passages.search("pygmalion", "digest", owner="persona_buyer")] == ["e1"]
        found = sim.selfhood("persona_buyer").search("2026-01-01", "weekly digest")
        assert [m["event"] for m in found] == ["e1"]
