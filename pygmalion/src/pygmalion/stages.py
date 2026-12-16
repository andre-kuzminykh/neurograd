"""B. N. Ryzhov's systemic periodization of development: four eras of life, each of two twelve-year epochs, each
epoch with the motivation that leads in it and the crisis that closes it.

The source is B. N. Ryzhov, «Системная периодизация развития», *Системная психология и социология*, 2012,
No. 5 (I), pp. 5–24 (``RYZHOV_2012``). Every name, boundary and crisis below is copied from it: the eras, epochs,
motivations and years from its Table 2 (p. 13), the meaning of each epoch from the epoch headings ("актуальная
мотивация развития индивида", pp. 14–22), the crises from the text of each epoch. The English names are this
package's translations; the Russian ones are the source's words.

The eras follow the phases of a living system's dynamics: intensive development, extensive development,
dissipation, disintegration. The scheme is a mirror: going up, development of the individual, the personality, the
species, society; coming down, preserving the order of society, the species, the personality, the individual.

What the source does not give, and what this module therefore does not claim:

* **It is a population scheme, not a person's.** The data are 1,100 people aged 15 to 91 in four regions of Russia,
  2006–2011, ranked on the author's motivation test (СПМ, 32 needs and values; described in Ryzhov 2010, not read
  here). Epoch I and the start of epoch II lie below the test's ages; the author extends the trends to them.
* **The boundaries move.** In the author's words the onset and length of the epochs "will vary considerably" with
  culture, education, gender, health and social position, and from the crisis of 37 on the crises' boundaries
  "blur more and more". So the starts below are defaults, and a persona can shift them (``Persona.epochs``).
* **Only the leading motivation of each epoch is encoded.** The source gives numbers for three of the eight
  motivations (Table 1) and the rest only in its figures; no motivation curve is encoded, and nothing here measures
  a person's motivations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

RYZHOV_2012 = ("Б. Н. Рыжов, «Системная периодизация развития», Системная психология и социология, 2012, "
               "№ 5 (I), с. 5–24 (табл. 2, с. 13)")


@dataclass(frozen=True)
class Motivation:
    """One of the eight systemic kinds of motivation: what it develops or preserves."""

    key: str
    name: str
    name_ru: str
    group: str  # "development" or "preservation"
    object: str  # what it develops or whose order it preserves: individual, personality, species, society
    sense: str
    sense_ru: str


MOTIVATIONS: dict[str, Motivation] = {m.key: m for m in (
    Motivation("vital", "vital", "витальная", "development", "individual",
               "development of the individual", "развитие индивида"),
    Motivation("cognitive", "cognitive", "познавательная", "development", "personality",
               "development of the personality", "развитие личности"),
    Motivation("reproductive", "reproductive", "репродуктивная", "development", "species",
               "development of the species", "развитие вида"),
    Motivation("self_realization", "self-realization", "самореализации", "development", "society",
               "development of society", "развитие социума"),
    Motivation("moral", "moral", "нравственная", "preservation", "society",
               "preserving the order of society", "сохранение порядка социума"),
    Motivation("altruistic", "altruistic", "альтруистическая", "preservation", "species",
               "preserving the order of the species", "сохранение порядка вида"),
    Motivation("self_defence", "self-defence", "защиты Я", "preservation", "personality",
               "preserving the order of the personality", "сохранение порядка личности"),
    Motivation("self_preservation", "self-preservation", "самосохранения", "preservation", "individual",
               "preserving the order of the individual", "сохранение порядка индивида"),
)}


@dataclass(frozen=True)
class Epoch:
    """One epoch of life: its number (I–VIII), the age it starts at by default, its era and the era's phase of
    system dynamics, the motivation that leads in it, and the crisis that closes it (none for the last)."""

    number: str
    start: float
    name: str
    name_ru: str
    era: str
    era_ru: str
    phase: str
    phase_ru: str
    motivation: str
    crisis: str | None
    crisis_ru: str | None

    @property
    def leading(self) -> Motivation:
        return MOTIVATIONS[self.motivation]

    def to_dict(self) -> dict[str, Any]:
        m = self.leading
        return {"number": self.number, "name": self.name, "name_ru": self.name_ru, "era": self.era,
                "era_ru": self.era_ru, "phase": self.phase, "phase_ru": self.phase_ru, "motivation": m.key,
                "motivation_name": m.name, "motivation_ru": m.name_ru, "sense": m.sense, "sense_ru": m.sense_ru,
                "crisis": self.crisis, "crisis_ru": self.crisis_ru}


_FORMATION = ("formation", "эра становления", "intensive development", "интенсивное развитие")
_FLOURISHING = ("flourishing", "эра расцвета", "extensive development", "экстенсивное развитие")
_PRESERVATION = ("preservation", "эра сохранения", "dissipation", "диссипация")
_RETURN = ("return", "эра возврата", "disintegration", "распад")

RYZHOV_EPOCHS: tuple[Epoch, ...] = (
    Epoch("I", 0.0, "childhood", "детство", *_FORMATION, "vital",
          "the crisis of adolescence", "кризис подросткового возраста"),
    Epoch("II", 13.0, "youth", "юность", *_FORMATION, "cognitive",
          "the crisis of 25", "кризис 25 лет"),
    Epoch("III", 25.0, "young adulthood", "молодость", *_FLOURISHING, "reproductive",
          "the crisis of 37", "кризис 37 лет"),
    Epoch("IV", 37.0, "adulthood", "взрослость", *_FLOURISHING, "self_realization",
          "the midlife crisis (47–48)", "кризис середины жизни (47–48 лет)"),
    Epoch("V", 49.0, "middle age", "средний возраст", *_PRESERVATION, "moral",
          "the crisis of 60 (retirement age)", "кризис 60 лет (пенсионного возраста)"),
    Epoch("VI", 61.0, "mature age", "зрелый возраст", *_PRESERVATION, "altruistic",
          "the crisis of old age (72–73)", "кризис пожилого возраста (72–73 года)"),
    Epoch("VII", 73.0, "old age", "пожилой возраст", *_RETURN, "self_defence",
          "the crisis of advanced age", "кризис преклонного возраста"),
    Epoch("VIII", 85.0, "advanced age", "преклонный возраст", *_RETURN, "self_preservation", None, None),
)
NUMBERS: tuple[str, ...] = tuple(e.number for e in RYZHOV_EPOCHS)
RYZHOV_STAGES: tuple[tuple[float, str], ...] = tuple((e.start, e.name) for e in RYZHOV_EPOCHS)


def epoch_starts(shift: Mapping[str, float] | None = None) -> dict[str, float]:
    """The age each epoch starts at: Ryzhov's defaults with a persona's own starts put in their place.

    Epoch I starts at birth and cannot move; the starts must rise from epoch to epoch."""
    starts = {e.number: e.start for e in RYZHOV_EPOCHS}
    for number, age in (shift or {}).items():
        if number not in starts:
            raise ValueError(f"no epoch {number!r}; the epochs are {', '.join(NUMBERS)}")
        starts[number] = float(age)
    if starts["I"] != 0.0:
        raise ValueError("epoch I starts at birth (0)")
    ages = [starts[n] for n in NUMBERS]
    if any(b <= a for a, b in zip(ages, ages[1:])):
        raise ValueError(f"the epochs' starts must rise: {starts}")
    return starts


def epoch_at(age: float, starts: Mapping[str, float] | None = None) -> Epoch:
    """The epoch a person of ``age`` is in, by ``starts`` (``epoch_starts()`` unless given)."""
    if age < 0:
        raise ValueError(f"no epoch before birth (age {age})")
    starts = dict(starts) if starts is not None else epoch_starts()
    return [e for e in RYZHOV_EPOCHS if age >= starts[e.number]][-1]


def describe(age: float, starts: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The epoch at ``age`` with its ages: from, until (the next epoch's start; none for the last) and the years
    left in it, plus the source."""
    starts = dict(starts) if starts is not None else epoch_starts()
    epoch = epoch_at(age, starts)
    i = NUMBERS.index(epoch.number)
    until = starts[NUMBERS[i + 1]] if i + 1 < len(NUMBERS) else None
    return {**epoch.to_dict(), "from_age": starts[epoch.number], "until_age": until, "age": round(age, 2),
            "years_left": round(until - age, 2) if until is not None else None, "source": RYZHOV_2012}
