"""The continuity bench's own logic, offline, over a short compressed life."""
from __future__ import annotations

from datetime import datetime

from benchmarks import continuity
from pygmalion._text import first_person


def test_the_life_is_the_same_on_every_run_and_kept_in_the_third_person() -> None:
    start = datetime(2026, 1, 15, 9)
    ops = continuity.life(6.5, start=start)
    assert ops == continuity.life(6.5, start=start) != continuity.life(6.5, start=start, seed=8)
    assert [o["at"] for o in ops] == sorted(o["at"] for o in ops)
    assert {o["highlight"] for o in ops if "highlight" in o} == {"married", "daughter", "doctorate"}
    assert sorted(o["state"] for o in ops if "state" in o) == [("city", "Lisbon"), ("city", "Oslo"),
                                                              ("work", "an analyst at a water utility")]
    texts = [t for o in ops for t in (o.get("text_a"), o.get("text_b"), (o.get("event") or {}).get("text")) if t]
    assert texts and not [t for t in texts if first_person(t)]


def test_the_probes_measure_what_they_say() -> None:
    seen: list[tuple[str, str, object]] = []

    def judge(probe: str, text: str, expected: object) -> float:
        seen.append((probe, text, expected))
        return 1.0

    result = continuity.run(2.5, probes=[1, 2.5, 40], budget=6000, judge=judge)
    assert [p["year"] for p in result["probes"]] == [1.0, 2.5]  # a probe past the life is skipped
    last = result["probes"][-1]
    assert last["identity"] == {"name": True, "traits": True}
    assert last["preferences"] == {"latest_shown": 3, "topics": 3, "stale_shown": 0}
    assert last["current_asked"] == {"city": True, "work": True}
    assert last["highlights"]["n"] == 2 and last["highlights"]["found_asked"] == 2
    fading = last["fading"]
    assert fading["older_than_a_year"] > 100 and fading["older_shown"] / fading["older_than_a_year"] < 0.1
    assert not last["size"]["over_budget"] and last["size"]["chars"] <= 6000
    assert last["judge"] == {"identity": 1.0, "current": 1.0} and {p for p, _, _ in seen} == {"identity", "current"}
    assert result["summaries"] > 0 and result["interactions"] > 300
