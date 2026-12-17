# Pygmalion

**Personas that live in time.** Pygmalion models a persona as of a date: an invariant core; how it looks, sounds
and carries itself (**Human**); what it knows about itself — a dated biography in the third person, cut by the
epochs of B. N. Ryzhov's systemic periodization of development and by the calendar, summarized period by period
and looked back on later (**Self**); and the people around it, linked by id, with roles and closeness that change
(**Social**). The **persona-time prompt** assembles all of it for one moment; another moment gives another prompt.

A **memory** keeps an AI assistant, its users and the relationships between them as personas of this kind, so that
the assistant speaks with each user from what it has lived through with them, and from nothing it lived through
with anyone else. On top of the personas, a simulator predicts how a persona would judge candidate results and how
easy it would find each step of an app.

> **A deterministic reference simulator for wiring and tests, not a validated model of a person.** Its verdicts
> come from a transparent heuristic over stated preferences and remembered events, so every number can be traced
> to its causes. It has not been calibrated against anyone's real choices. Use it to wire a product and its tests,
> to order candidates and to find questions worth asking real people — never as a person's verdict.

Pygmalion is a plug-in ("perk") for [Neuronium](https://github.com/andre-kuzminykh/neurograd/tree/main/neuronium) and also works alone. Pure Python ≥ 3.10, no
dependencies, offline and deterministic. It is a **reference implementation** (see [Not yet](#not-yet)).

*[Русская версия](README.ru.md)*

## Install

```bash
pip install pygmalion-personas  # the import name is `pygmalion`; `pygmalion` on PyPI is a different project
```

From a checkout of the family: `pip install -e './pygmalion[dev]'`, then `cd pygmalion && python -m pytest -q`.

## A persona

```python
from pygmalion import Event, Layer, Persona, Relation

ops = Persona(
    id="persona_ops", name="Ops lead (synthetic)", born="1990-04-12", traits="A synthetic operations lead.",
    baseline={"O": 0.6, "C": 0.7, "E": 0.4, "A": 0.6, "N": 0.4}, baseline_age=30,
    human=[Layer(id="look", kind="appearance", text="Tall, short dark hair, thin-rimmed glasses"),
           Layer(id="voice", kind="voice", text="Low, calm voice; speaks fast")],
    relations=[Relation(id="colleague_1", role="colleague", start="2021-03-01", closeness=0.6)],
    events=[
        Event(id="spam", kind="notifications", at="2019-03-10", salience=0.7, valence=-0.6,
              text="An app flooded the phone with push notifications", big5={"N": 0.1}, half_life_days=365,
              preferences=[{"topic": "push notifications", "value": "dislikes"}]),
        Event(id="river_town", kind="home", start="2020-01-01", end="2024-06-30",
              text="Lived in a small river town"),
        Event(id="digest", kind="email", at="2025-02-01", salience=0.6, valence=0.5,
              text="Switched the team to a weekly email digest and liked it", source="self",
              quote="Finally nobody pings me", people=["colleague_1"], motivations=["self_realization"],
              preferences=[{"topic": "email digest", "value": "likes"}]),
    ])

ops.age("2026-12-01")         # 36.638…
ops.stage("2026-12-01")       # "young adulthood": Ryzhov's epoch III (see Periodization)
ops.epoch("2026-12-01")       # {"number": "III", "motivation": "reproductive", "from_age": 25.0, "until_age": 37.0, …}
ops.big5("2026-12-01")        # {"O": 0.6006, "C": 0.7305, "E": 0.4, "A": 0.6011, "N": 0.3704}
ops.recall("2026-12-01", "notifications on the phone", k=3)   # the "spam" event: relevance, salience, recency
ops.preferences("2026-12-01")  # {"push notifications": {... "dislikes" ...}, "email digest": {... "likes" ...}}
ops.preferences("2025-02-01")  # only "push notifications": the digest was said on that day, not before it
ops.look("2026-12-01")        # {"appearance": [{"layer": "look", "text": "Tall, …"}], "voice": [...], "style": []}
ops.circle("2026-12-01")      # [{"id": "colleague_1", "role": "colleague", "interactions": 1, "last": {...}, …}]
```

### As of a date

* Every question takes `as_of`: an ISO date (the start of that day) or datetime (`Z` or an offset is converted to
  UTC; a time without one is taken as UTC).
* **Nothing that begins at or after `as_of` is visible.** A persona does not know its own future; asked as of a
  bare date, it does not know that day's events either. An interval still going on is recalled as `ongoing`, and
  its end is not revealed.
* A date before birth is refused, not answered.
* Age is exact: a whole number on the birthday. Someone born on 29 February has it on 28 February in common years.
* A record (an event, a layer, a relation) that begins before birth is refused: the persona cannot remember it.

### In the third person

* Every record about a persona is written in the third person, as a biographer would: "Switched the team to a
  weekly digest", "She switched…", never "I switched…". A first-person word in a record's text ("I", "my", "we",
  "я", "мне", "наш" …) is refused. It is a word check: a Roman numeral ("Peter I", "Пётр I", "World War I"), an
  acronym in capitals ("ME Corp") and an initial ("Я. Иванов") pass, and "Peter I founded…" does not.
* Why: one record can be told as "I" (speaking as the persona), "she" (a summary) or "you" (shown to the person to
  check); a third-person record has a natural place for who knows it (`source`: `self`, a relation's id,
  `record`, `model`); and in Russian the past tense does not change with the person ("переехала" is both "I moved"
  and "she moved"), so turning a record into the first person costs little.
* The persona's own words go verbatim, in the first person, into an event's `quote`.
* No pronoun is generated: the persona-time prompt names the persona, and its records say what they say.

### Memory, preferences and the Big Five

* **`recall(as_of, query, k=5)`** returns at most `k` memories — a bounded working memory — ranked by relevance,
  recency and salience multiplied. Relevance is lexical (shared word stems; 1 for an empty query). Recency halves
  every `memory_half_life_days` (five years by default), counted from the event, or from the end of an interval that
  ended. A memory that shares nothing with the query never comes back, however salient. With no question recency
  counts in full: what comes to mind unasked is the recent and the salient. Asked something, it counts half
  (`relevance × salience × (½ + ½ × recency)`): a question about something long ago finds it as readily as a weaker
  match from last week, and of two memories that match alike the later still comes first.
* **`preferences(as_of)`** gives the latest stated value per topic (topics compared case-insensitively), with when
  and in which event it was said. A later statement supersedes an earlier one. Only explicit statements count:
  nothing is inferred from events.
* **`facts(as_of)`** gives how things stand: for each topic a persona stated a fact about (an event's `facts`,
  `[{"topic": "city", "value": "Kazan"}]`), the latest value, with when and in which event. A later fact on a topic
  replaces an earlier one; `None` as the value says it no longer holds, and the topic is left out. A move or a new
  job is kept current this way, not found by searching the records.
* **`big5(as_of)`** = the baseline (describing the persona at `baseline_age`, 30 by default) + the mean age drift
  from that age to the age then + the shifts of the events before the date. An event's shift holds while an
  interval lasts and fades with `half_life_days` after the moment or the end (without a half-life it stays). Each
  trait is kept within [0, 1].
* **The age drift** approximates the mean-level trends of Roberts, Walton & Viechtbauer (2006), "Patterns of
  mean-level change in personality traits across the life course", *Psychological Bulletin* 132(1), 1–25:
  conscientiousness rises and neuroticism falls with age, most between 20 and 40; agreeableness rises in later
  adulthood; openness rises in youth and falls in old age. The meta-analysis splits extraversion into social
  dominance and social vitality, which move differently; they are not combined here, so E has no drift. The
  curves (`AGE_TRENDS`) are small logistic steps whose sizes were chosen, not fitted. They describe how people
  move on average, not how one person will.

### Periodization: Ryzhov's epochs

`epoch(as_of)` places the persona in B. N. Ryzhov's systemic periodization of development: «Системная
периодизация развития», *Системная психология и социология*, 2012, No. 5 (I), pp. 5–24 (`RYZHOV_2012`). Four eras
of life follow the phases of a living system's dynamics; each holds two twelve-year epochs; each epoch has the
motivation that leads in it, and a crisis closes it. All of it is from the source's Table 2 (p. 13) and its text;
the English names are this package's translations, and the Russian ones are kept (`name_ru`, `era_ru` …).

| Era (phase) | Epoch | Years | Leading motivation | What it serves | Closing crisis |
|---|---|---|---|---|---|
| formation (intensive development) | I childhood | 0–12 | vital | development of the individual | of adolescence |
| | II youth | 13–24 | cognitive | development of the personality | of 25 |
| flourishing (extensive development) | III young adulthood | 25–36 | reproductive | development of the species | of 37 |
| | IV adulthood | 37–48 | self-realization | development of society | midlife (47–48) |
| preservation (dissipation) | V middle age | 49–60 | moral | preserving the order of society | of 60 (retirement) |
| | VI mature age | 61–72 | altruistic | preserving the order of the species | of old age (72–73) |
| return (disintegration) | VII old age | 73–84 | self-defence | preserving the order of the personality | of advanced age |
| | VIII advanced age | 85+ | self-preservation | preserving the order of the individual | — |

The scheme is a mirror: up through the individual, the personality, the species and society, then down through
the same in reverse. `epoch(as_of)` gives the number, the names, the era and its phase, the leading motivation and
what it serves, the closing crisis, the ages the epoch spans for this persona and the years left in it.
`stage(as_of)` gives the epoch's name.

What the source does not support, and the code therefore does not claim:

* **A population scheme, not a person's.** The data are 1,100 people aged 15 to 91 in four regions of Russia,
  2006–2011. Epoch I and the start of II lie below the test's ages; the author extends the trends to them.
* **The boundaries move.** In the author's words the epochs' onset and length vary with culture, education,
  gender, health and social position, and from the crisis of 37 on the crises' boundaries blur. A persona can move
  the starts: `"epochs": {"III": 27, "IV": 39}` (epoch I stays at birth; the starts must rise).
* **Only the leading motivation is encoded.** The source gives numbers for three of the eight motivations and the
  rest only in figures. No curve is encoded, and nothing measures a person's motivations: the author's test (СПМ,
  32 needs and values) is described elsewhere (Ryzhov, «Основы системной психологии», 2010) and is not here.

A persona's own `periodization`, `[[from_age, name], …]` starting at 0, replaces the names `stage` gives
(`GENERIC_STAGES` is the first release's coarse textbook division); the epoch stays Ryzhov's.

## Self

The Self is what a persona knows about itself: its events, each with the epoch it began in, who knows it
(`source`), its own words (`quote`), the motivations it touches and the people who took part. `Selfhood` searches
it two ways:

```python
from pygmalion import Selfhood

me = Selfhood(ops)                                # BM25; Selfhood(ops, embedder) adds vectors
me.search("2026-12-01", "notifications", k=3)     # working memory: ["spam"]
me.search("2026-12-01", "", k=5, epochs=["III"])  # only what spans epoch III
me.by_epoch("2026-12-01", k=2)                    # the life so far: I and II empty, III with 3 memories
```

* **`search`** is `recall` with the Self's relevance, which is Neuronium's search, ported: Okapi BM25 over the
  persona's records known as of the date (nothing later counts), with a copy of Neuronium's tokenizer, stemmer and
  constants. A name every record carries tells little and a rare word much; a word said twice is more evidence, not
  twice as much; a long record that mentions everything does not beat a short one about the question. The family's
  integration tests keep the copy equal to Neuronium's and check that the two rank a persona alike. `epochs` keeps
  the memories that span one of the epochs named (an interval can span two). `recall(..., epochs=...)` does the
  same, counting shared words alike. `relevance(as_of, query)` gives the relevance alone.
* **`by_epoch`** lists every epoch from I to the current one, with the ages it spans for this persona, how many
  memories began in it and the `k` most salient. It does not fade with recency: it is the biography, not working
  memory. An epoch with nothing remembered is listed empty.
* **Vectors.** An embedder is any object with `embed(texts) -> list[vector]`. Its cosines, from `min_similarity`
  up (the embedder's own, else 0), rank the records too, and the two rankings are fused by reciprocal rank (RRF,
  k = 60), as Neuronium fuses its own. An embedder marked `offline` (it knows words, not meanings, like Neuronium's
  hashing one) only adds, after BM25's matches, what they missed. A record's relevance is then the BM25 score at
  its place in the fused order over the best, so the scale is the same with or without vectors and does not depend
  on `k`. Unrelated cosines differ between models, so no default floor fits all; with 0 any memory may come back,
  bounded by `k`. Each text is embedded once. Pygmalion imports no other framework: this is a copy of Neuronium's
  search over one persona, not its GraphRAG.
* **The motivation lens** (`motivation_boost`, off by default) multiplies by 1 + the boost the score of a memory
  that touches the motivation leading in the current epoch. It is a hypothesis — that what a person attends to
  follows the motivation leading in their epoch — which the source did not test: measure it before relying on it.

## Human

Dated layers of how a persona looks (`appearance`), sounds (`voice`) and carries itself (`style`: how it speaks,
writes, dresses). A layer is an interval like an event, from `start` (birth when not given) to `end` (still so
when not given). `look(as_of)` gives, per kind, the layers that hold then, oldest first, without revealing the end
of one that lasts: glasses from 2015, a beard from 2016 to 2020.

* A layer's text is in the third person; it is what the persona-time prompt carries.
* **Assets are references, not content:** `{"uri", "sha256", "media"}` (the last two optional). Pygmalion never
  opens, sends or generates the files. Pictures and voices are made by whatever a host plugs in, outside this
  offline, standard-library package.
* **A real person's face and voice are biometric data.** They never belong in a repository. A persona built from
  a real person says so (`"synthetic": false`) and carries that person's consent, `{"by": an opaque id, "at": a
  date, "scope": what it covers}`; without it the persona is refused. A synthetic persona carries none.

## Social

A relation is someone with a role in the persona's life, `{"id", "role", "text", "start", "end", "closeness",
"persona", "history"}`, named by an opaque id: another persona's id or a local one, never a real name. What they
did together are the events that name them in `people`.

* **Linked by persona id.** When the other person is a persona too (an assistant and its user, two users who know
  each other), `persona` holds their id. Then, as of any date, both sides can be read — how each saw the relation
  then — and both persona-time prompts assembled as of that date. A persona links to another at most once, and
  never to itself.
* **A relation changes.** `closeness` and `role` are where it starts; `history` holds the dated changes, oldest
  first: `[{"at": "2026-10-01", "closeness": 0.7, "role": "regular user", "note": "Writes to it daily"}]`.
  `closeness_at(as_of)` and `role_at(as_of)` give what holds then, `changes_before(as_of)` the changes so far; a
  change at or after the date is not revealed. Closeness is on 0–1, read like the Inclusion of Other in the Self
  scale (Aron, Aron & Smollan, 1992) rescaled; it is a recorded judgement, not a measurement.

`circle(as_of)` assembles the circle for that date: the relations that have begun and not ended (`include_ended`
adds the past ones), each with its role and closeness as of the date, its `persona` and the changes so far, and the
interactions before the date — how many, and the last. Closest first, then the most recently met. An ongoing
relation's end is not revealed. Asked about another date, the circle is assembled again.

## The persona-time prompt

PTP(t) = core(t) + Human(t) + Self(t) + Social(t) + how to use it.

```python
from pygmalion import persona_time_prompt

out = persona_time_prompt(ops, "2026-12-01", query="notifications")   # lang="ru", mode="embody", max_chars=6000
out["text"]                                    # below
out["sha256"], out["used"], out["assets"]      # used: {"events": ["spam", "digest"], "summaries": [...], ...}
```

```
# Persona-time prompt: Ops lead (synthetic), as of 2026-12-01
A synthetic persona: made up, not a real person. A summary as of the date, not the person.

## Core
Born 1990-04-12; aged 36.6 as of 2026-12-01.
Epoch III, young adulthood (from 25 to 37), in the era of flourishing (extensive development); leading motivation: reproductive — development of the species. Ryzhov's systemic periodization, 2012.
The epoch closes with the crisis of 37, in 4 months.
Traits: A synthetic operations lead.
Big Five (0–1; a mean age drift and the shifts of events): O 0.60 · C 0.73 · E 0.40 · A 0.60 · N 0.37.

## Human
- appearance: Tall, short dark hair, thin-rimmed glasses
- voice: Low, calm voice; speaks fast

## Stated preferences
- push notifications: dislikes (since 2019-03-10)
- email digest: likes (since 2025-02-01)

## Life so far, from the whole down to yesterday
- Life: 3 record(s) so far. Peak: An app flooded the phone with push notifications (2019-03-10); latest: Switched the team to a weekly email digest and liked it (2025-02-01).
- Epoch I, childhood (0–13): nothing recorded
- Epoch II, youth (13–25): nothing recorded
- 2019: 1 record(s). Peak: An app flooded the phone with push notifications (2019-03-10).
- 2020: 1 record(s). Peak: Lived in a small river town (2020-01-01).
- 2025: 1 record(s). Peak: Switched the team to a weekly email digest and liked it (2025-02-01).

## Bearing on: notifications
- 2019-03-10 · notifications: An app flooded the phone with push notifications

## People around
- colleague_1 — colleague, since 2021-03-01, closeness 0.60; last together 2025-02-01: Switched the team to a weekly email digest and liked it

## How to use
Reason about this person in the third person. Everything above holds as of 2026-12-01; the person knows nothing later. Records are in the third person; quoted words are the person's own.
```

* **The life as a pyramid.** The Self shows the whole life, then each completed epoch, the years of the current
  one, the months of this year, the weeks of this month and the days of this week, each by its summary as of the
  moment, and today's records as they are (see [Remembering](#remembering-the-pyramid-summaries-and-reflection)).
  Without stored summaries (`summaries=`), each period gets the reference summary, made on the spot; the example
  above has none. `history="epochs"` shows the life epoch by epoch instead, with each epoch's most salient
  memories.
* **What holds now, and what defined the life.** `## Current facts` lists the facts in force (`facts`), and
  `## Defining moments` the most salient records of the whole life (salience 0.8 and up, at most `k_defining`, 10:
  the most salient, then the latest), in time order — the memories a person tells their life by (Singer et al.,
  2013). Both stay in every prompt however long ago they were; a defining moment is not repeated under its summary.
  The example above has neither.
* **Nothing from later.** Only what began before the moment is in it. Asked about another moment, it is assembled
  again and never stored: the persona as of 2016 is another prompt.
* **Traceable.** The same persona, date and options give the same text and SHA-256; `used` lists every event,
  layer and relation that went in, `assets` the files of the layers used.
* **One prompt, two uses.** The prompt is about the persona; its last section says how to use it: `observe`
  (reason about the person) or `embody` (speak as the person, in the first person, as of the date, knowing nothing
  later). Only that section differs.
* **Languages:** `en` and `ru` for the prompt's own words; records stay as written.
* **Scope:** `scope` narrows the persona to what may be shown: `all`, `self` (nothing shared with a linked
  persona), `with:<id>` (only what was shared with that persona alone) or `self+<id>` (both). An assistant speaking
  with one user is shown in `self`, so nothing it did with another user is in its prompt.
* **Budget:** `max_chars` (6000). Lines go from the least needed up: years, preferences beyond the first five,
  facts beyond the first eight and further memories of each epoch; then defining moments beyond the fifth, months,
  weeks, epochs, further people and memories, the oldest periods first; then the first five defining moments, the
  days, the life, the Big Five and traits. The core and the use section are never dropped; if they
  alone exceed the budget, `over_budget` says so.
* Its order, budget and wording are chosen, not measured: how well a model reasons about or speaks as a persona
  from it is untested.

## Remembering: the pyramid, summaries and reflection

**The pyramid.** As of a moment, `pyramid(persona, as_of)` cuts the time from birth without gaps or overlaps: the
completed epochs, the years of the current epoch before this year, the months of this year before this month, the
weeks (Monday to Sunday) of this month before this week, the days of this week before today, and today so far. Each
unit is cut at the edges of the larger ones, so the periods nest and each keeps one key (`year:2015-01-01/
2016-01-01`) in the pyramid of every later moment. Yesterday is a day, last week a week, and further back the
resolution keeps falling: before 85, with the default epochs, the past costs at most thirty-nine summaries (after 85
the last epoch, which has no end, adds about one a year). An assistant's eras are its own stages, when it names any.
Days, weeks and months are UTC's. A record belongs to the period it began in.

**Consolidation.** Once a period has closed, it can be summarized: `consolidate(persona, store, until)` writes the
summary of every closed period that has none yet, from the days up, each *as of the period's end*, so it sees
nothing later; a month is summarized from its records and the summaries of its weeks.

**Reflection.** The view of the past changes. `reflect(persona, store, at, period=None)` writes a new summary of a
closed period — of the whole life when no period is given — *as of a later moment*, weighing each record by how
much of what came later bears on it, and saying what it led to. The earlier summary is kept: every summary keeps
when it was `written`, and as of any date the latest one written by then is in force. So the persona as of 2016
sees its 2015 as it saw it then; as of 2020 it sees it in the light of what followed.

```python
from pygmalion import Summaries, consolidate, reflect

store = Summaries()
consolidate(ops, store, "2026-12-01")       # every closed period, from the days up, each as of its end
reflect(ops, store, "2026-12-01")           # the whole life, looked back on from that moment
persona_time_prompt(ops, "2026-12-01", summaries=store)  # the summaries in force then
```

* **What a summary keeps.** The peak and the end of a period, not its average. The reference summarizer,
  `Extractive`, is offline and deterministic: the most salient record, the most intense one if it is another, and
  the last, in the records' own words. Records with salience 0.8 and up (`HIGHLIGHT`) are a summary's
  `highlights`: the prompt shows them as they are under the summary, unless the summary already quotes them.
* **Written by a model, if the host wants.** `ModelSummarizer(complete)` asks a language model through a function
  the host passes, `complete(prompt) -> text`; `prompt(request)` shows what it would send. Pygmalion makes no model
  call of its own, and assembling a prompt never asks a model for anything. A summary in the first person, or
  empty, is refused, whoever wrote it.
* **Traceable.** Every summary lists the records it `covers`; the prompt's `summaries` lists each one it showed,
  with when and by whom it was written.

## The memory of an assistant

`Memory` keeps an assistant, its users and the relationships between them, and the summaries of their lives:

```python
from pygmalion import Memory, Persona

mem = Memory()
mem.add(Persona(id="assistant", name="Aide", kind="assistant", born="2026-01-15",
                traits="Patient and brief; says when it does not know."))
for user, met in (("user_17", "2026-02-01"), ("user_42", "2026-03-01")):
    mem.add(Persona(id=user, born="1990-04-12", synthetic=False,
                    consent={"by": user, "at": met, "scope": "assistant memory"}))
    mem.meet("assistant", user, at=met, role_a="user", role_b="assistant", closeness_a=0.3)
mem.interact("assistant", "user_17", at="2026-02-03T10:00", kind="chat", salience=0.6,
             text_a="Helped user_17 plan a weekly email digest for the team",
             text_b="Asked the assistant to plan a weekly email digest")
mem.interact("assistant", "user_42", at="2026-03-05", kind="chat", salience=0.9,
             text_a="Explained a property settlement to user_42", text_b="Asked about a property settlement")
mem.change("assistant", "user_17", at="2026-10-01", closeness=0.7, role="regular user", note="Writes to it daily")

written = mem.consolidate("2026-12-16")    # each closed period of each persona, in each scope, summarized once
ctx = mem.context("assistant", "user_17", "2026-12-16T12:00")
```

```
## The relationship as of 2026-12-16T12:00
- assistant → user_17: regular user, since 2026-02-01, closeness 0.70
  - 2026-10-01: closeness 0.7, role regular user — Writes to it daily
- user_17 → assistant: assistant, since 2026-02-01, closeness 0.50
- Together 1 time(s) before 2026-12-16T12:00

## What they did together, from the whole down to yesterday
- All: 1 record(s) so far. Peak: Helped user_17 plan a weekly email digest for the team (2026-02-03T10:00).
- 2026-02: 1 record(s). Peak: Helped user_17 plan a weekly email digest for the team (2026-02-03T10:00).
```

* **An assistant is a persona** (`kind="assistant"`): a Self, a look and a voice (an avatar, a voice, a style of
  writing), a circle. It is not a person, and its prompt says so: no Ryzhov epochs and no age drift of the Big Five;
  it counts time in service, and its eras are its own `periodization`, if it names one (`pilot`, `general
  availability`). It must be synthetic.
* **A user is a persona** too: what the assistant knows of them, as of a date. A real person's persona is
  `synthetic: false` and carries their consent.
* **Both sides of everything.** `meet` links the two by persona id on both sides; `change` records how a relation
  moved; `interact` records one interaction on both sides, each in its own words, under one `interaction` id, at
  the same moment, with what each side said of itself then (`facts_b=[{"topic": "city", "value": "Kazan"}]`,
  `preferences_b=`). A memory refuses a link to a persona it does not hold, and an interaction recorded twice on one
  side or at two different moments.
* **`context(speaker, listener, as_of)`** is what the assistant needs to talk with one user then: its own prompt to
  speak from (`embody`), the user's as it knows them (`observe`), and their relationship — both sides as of the
  date, the changes so far, and the pyramid of what they did together, with today's exchanges as they are. Of
  `max_chars` (9000), the speaker's prompt gets up to 40%, the user's up to 35% and the relationship 25%, each part
  passing on what it leaves; over it, the oldest periods go first, then today's earliest exchanges; if what is never dropped (each prompt's core, the two sides
  of the relation) does not fit, `over_budget` says so. `relationship(a, b, as_of)` gives both sides as data;
  `pyramid(id, as_of)` each period with the summary in force.
* **Nothing from another user.** The speaker is shown in its `self` scope, the user in `self+<speaker>`, the
  relationship in `with:<user>`; summaries are written and kept per scope (`scopes(id)`). In the example,
  `"user_42" in ctx["text"]` is false, and `ctx["used"]` names nothing of theirs.
* **Forgetting.** `forget(id)` removes a persona and everything about it held elsewhere: the relations to it, its
  interactions on the other side, every summary that covered them. `forget_events(id, ids)` removes single records,
  with their other side. Both return what they removed. Copies outside the memory (backups, logs, prompts already
  sent) are not Pygmalion's to reach.
* **One file.** `save(path)` and `Memory.load(path)` use Pygmalion's own format, `pygmalion.memory/1`:
  `{"format", "personas": [...as in pygmalion.personas/1...], "summaries": [...]}`. It is not a family contract
  and may change before 1.0.

## At scale: one file, read a scope at a time

`Memory` holds every persona in RAM and copies a timeline on every write: fine for thousands of records, not for an
assistant with a million users. `Store` keeps the same personas, relations, records and summaries in one SQLite file
(the standard library's), with the same methods and the same texts — the pyramid, the relationship and the context
are assembled by the same code from the same records:

```python
from pygmalion import Store

with Store("memory.db") as mem:          # or Store.from_memory(memory, "memory.db")
    mem.add(...); mem.meet(...); mem.interact(...)          # as with Memory
    mem.consolidate("2026-12-16")         # only the periods that have closed since the last time
    ctx = mem.context("assistant", "user_17", "2026-12-16T12:00", query="digest")
    mem.forget("user_42")                 # every row about them, and their passages in the host's search
```

* **A context reads one scope.** Each record keeps who it was shared with, so a scope is a condition on an index:
  a context for one user reads the assistant's own records and its records with that user, the user's own and
  theirs with the assistant — never a row of anyone else's, however many users there are.
* **Consolidation as it falls due.** Each record queues its day in each scope it is summarized in;
  `consolidate(until)` writes the periods that have closed by then and have no summary, reading each scope only
  across those periods. A late record, a forgotten one, a first or second user met: the queue follows each.
* **Forgetting by index.** `forget` and `forget_events` remove what `Memory`'s remove, found through the record's
  links and the time a summary covers, and read only the rows about what goes: forgetting a user takes the same few
  milliseconds among 2,000 users or 50,000. `vacuum()` rewrites the file without the freed pages.
* **Checked against `Memory`.** A differential test runs the same random operations — additions, meetings,
  interactions (late ones, repeated ids), records, changes, consolidations, reflections, forgetting — on both and
  compares every answer, error and state. It found three differences while `Store` was written, each fixed; since
  then 0 in 770 runs of 100 operations and 40 of 500, and, after forgetting was made to read by index, 0 in 600 of
  120 operations, the last 300 on the code as it is and checking that each record's links are exactly its group. A
  short run is in the suite. `to_memory()`, `to_dict()` (`pygmalion.memory/1`) and `load()` move between the two.

Measured on 4 CPUs (`Store` on a local disk, the reference summarizer; one assistant, every user met once):

| | 2,000 users × 20 interactions | 50,000 users × 20 (1,000,000 interactions) |
|---|---|---|
| record an interaction (both sides) | p50 0.32 ms, p99 10 ms; 1,864/s | p50 0.43 ms, p99 15 ms; 1,176/s |
| a context for one user, before consolidation | p50 6 ms | p50 23 ms |
| consolidate 200 users | 21,360 summaries in 3.9 s | 20,862 summaries in 3.5 s |
| consolidate the assistant: every relationship at once | 103,389 summaries in 20 s | 2,582,613 summaries in about 18 min |
| a context for one user, after consolidation | p50 5 ms | p50 22 ms |
| forget a user and everything about them | p50 3 ms, max 17 ms | p50 4 ms, max 25 ms |
| the file | 49 MB after the interactions, 133 MB with every summary | 1.3 GB after the interactions, 3 GB with every summary |

The million was measured before forgetting read by index, except the row on forgetting: it took 1.1 s per user
then, because it read every summary in the file. The change added an index on the summaries, which makes a
consolidation about 4% slower (old against new code at 2,000 users, twice each); writes and contexts did not change.
The assistant's consolidation of the million ran in two parts: the first was stopped at a time limit, and the second
went on from the queue.

One long relationship costs more: a context reads every record of its scope. A record's row never changes once
written, so a `Store` parses each record it reads once and keeps it (the 100,000 read last); after thirty simulated
years of near-daily talk (13,000 records on the two sides) a context takes 0.07 s (`benchmarks/continuity.py`).

## Searched by the host

Pygmalion's own search reads every record a persona knows as of the date. At scale the host searches: with a `retriever` — any object with the family's
Retriever methods (`index`, `search`, `forget`; see [contracts](../contracts/README.md)), Neuronium's among them —
`Store` indexes every record as a `neurograd.retrieval/1` passage under the namespace `pygmalion` when it is
written, removes it when it is forgotten, and a context with a question asks the host for the records of its
scope before the date:

```python
from neuronium.data.passages import SqlitePassages      # the host's; Pygmalion imports nothing of it

mem = Store("memory.db", retriever=SqlitePassages("passages.db", embedder))
ctx = mem.context("assistant", "user_17", "2026-12-16T12:00", query="newsletter")   # finds the "digest"
```

* **The host filters, Pygmalion checks.** A search names the persona, the groups its scope keeps and the moment,
  and the host applies them before it ranks, so the top hits are the scope's own. Pygmalion still takes from the
  answer only the records it may show as of the date, and counts what it dropped (`Selfhood.foreign`): what one
  user shared never reaches another, even through a host that ignores a filter.
* **The host's ranking, taken whole.** It is the host's own fusion of words and vectors, so Pygmalion keeps its
  order and its BM25 only adds, after it, what the host did not return; fused with it as an equal, the words
  counted twice and pushed down what the host found by meaning. A host's scores mean nothing across searches, so a
  hit's place gives its relevance, as above; recency and salience weigh it as before.
* **In Neuronium** a plug-in whose constructor names `retriever` is given the engine's (`engine.passages`):
  `PersonaSimulator` indexes its personas' records there when it is loaded. The passages live apart from the data
  graph, in SQLite by default or in PostgreSQL with pgvector (Neuronium's `passages` config).
* `persona_time_prompt(..., retriever=Index(host))` does the same for one prompt; `reindex()` refills a host that
  lost its index.

### Measured on LoCoMo, offline

[LoCoMo](https://arxiv.org/abs/2402.17753) (ten conversations, 5,882 turns, months of sessions) as two personas who
met, each turn an interaction; whether the turns that answer a question reach the model, over the 1,535 questions of
categories 1–4 (`benchmarks/locomo.py`, results in `benchmarks/RESULTS.md`). No model answers, so these are **not**
comparable with the accuracy or judge scores memory systems report:

| evidence turns found | recall@10 | in a prompt of 8,000 characters | of 16,000 |
|---|---|---|---|
| the most recent turns | 0.010 | — | — |
| the pyramid of summaries alone | — | 0.003 | 0.003 |
| Pygmalion's search, as first measured (words alike, recency in full) | 0.446 | 0.448 | 0.527 |
| Pygmalion's search: Neuronium's BM25, ported (recency counts half when asked) | 0.599 | 0.599 | 0.675 |
| the host's search (Neuronium, BM25) | 0.600 | — | — |
| the host's search with a small embedding model (bge-small, on the CPU) | 0.651 | — | — |
| Pygmalion's search with the host's, with that model | 0.650 | 0.650 | 0.726 |

What it shows: the summaries alone do not carry details a question needs; a question must be searched for. The
first measurement found faults in Pygmalion's own search, all fixed: it counted a word every record carries as much
as a rare one, recency in full let a newer, weaker match push the evidence out of the top five, and fused with the
host's ranking its words counted twice. With Neuronium's search ported whole it finds what the host finds; an
embedding model in the host adds what words miss, most for multi-hop questions.

## Try it with your own model

Pygmalion calls no model itself. `examples/chat.py` puts one around it: an assistant that remembers, on any
OpenAI-compatible server (a local one is enough):

```bash
python examples/chat.py --base-url http://127.0.0.1:8000/v1 --model <model> --user me --name Ada --born 1990 --lang ru
```

Each message is answered from `Store.context` as of that moment, then written down by the same model: two records
in the third person, one on each side, the user's words as the quote, with the facts and preferences the user
stated (`facts_b`, `preferences_b`). What the model writes in the first person, or not as asked, is recorded
plainly instead. `/context` shows what the assistant was given, `/facts` what it holds true of the user now,
`/sleep` writes the summaries of the periods that have closed (by the model; by `Extractive` where the model's
cannot be kept), `/forget` removes the user and everything that names them. The memory is one file (`--db`); the
user is a real person, kept with their consent. A key, if the server wants one, is read from the variable named by
`--key-env`.

`python -m benchmarks.locomo_qa` measures it on LoCoMo: the same questions answered by a model from Pygmalion's
prompt, from Pygmalion's prompt with Neuronium's search, and from the whole conversation, scored as the dataset's
authors score them (see [benchmarks](../benchmarks/README.md)).

## The personas file

`load_personas` reads Pygmalion's own format, `pygmalion.personas/1`, and the first release's `/0`;
`save_personas` writes `/1`. A `/0` persona without a periodization keeps the generic stages it had then, and is
written with them. The format is not a family contract and may change before 1.0. Unknown fields are refused, so a
typo does not pass silently.

```json
{"format": "pygmalion.personas/1",
 "personas": [
  {"id": "persona_ops", "name": "Ops lead (synthetic)", "born": "1990-04-12",
   "traits": "A synthetic operations lead.",
   "big5": {"O": 0.6, "C": 0.7, "E": 0.4, "A": 0.6, "N": 0.4}, "big5_age": 30,
   "human": [{"id": "look", "kind": "appearance", "text": "Tall, short dark hair, thin-rimmed glasses",
              "assets": [{"uri": "assets/look.png", "media": "image/png"}]}],
   "relations": [{"id": "colleague_1", "role": "colleague", "start": "2021-03-01", "closeness": 0.6}],
   "events": [
    {"id": "spam", "kind": "notifications", "at": "2019-03-10", "salience": 0.7, "valence": -0.6,
     "text": "An app flooded the phone with push notifications", "big5": {"N": 0.1}, "half_life_days": 365,
     "preferences": [{"topic": "push notifications", "value": "dislikes"}]},
    {"id": "digest", "kind": "email", "at": "2025-02-01", "salience": 0.6, "valence": 0.5,
     "text": "Switched the team to a weekly email digest and liked it", "source": "self",
     "quote": "Finally nobody pings me", "people": ["colleague_1"],
     "motivations": ["self_realization"]}]}]}
```

| Persona field | Meaning (default) |
|---|---|
| `id`, `born` | unique id; ISO date of birth (for an assistant, the date it started) |
| `name` | a display name (the id); for a synthetic persona, a made-up one |
| `kind` | `human` or `assistant` (`human`); an assistant is synthetic, has no Ryzhov epochs and no age drift |
| `synthetic`, `consent` | true for a made-up persona (true); a real person's says false and carries `{"by", "at", "scope"}` |
| `traits` | free text: the invariant core |
| `big5` | O, C, E, A, N on 0–1, all five (0.5 each); `baseline` in Python |
| `big5_age` | the age the `big5` describes (30); `baseline_age` in Python |
| `memory_half_life_days` | how fast recall fades (1825) |
| `epochs` | the persona's own starts of Ryzhov's epochs, `{"III": 27}` (the source's) |
| `periodization` | `[[from_age, name], …]` starting at 0: the names `stage` gives (Ryzhov's epochs); an assistant's eras |
| `human` | layers: `{"id", "kind", "text", "start", "end", "assets"}`; `kind` is `appearance`, `voice` or `style` |
| `relations` | `{"id", "role", "text", "start", "end", "closeness", "persona", "history"}` (closeness 0.5; start: birth); `persona` links another persona by id; `history` is `[{"at", "closeness", "role", "note"}]`, oldest first |
| `events` | the timeline |

| Event field | Meaning (default) |
|---|---|
| `id`, `kind`, `text` | unique within the persona (`e1`, `e2`, …); a short label (`event`); what happened, in the third person |
| `at` — or `start` and an optional `end` | a moment, or an interval (without `end`, still going on) |
| `salience` | how much it matters to the persona, 0–1 (0.5) |
| `valence` | how it felt, −1…1 (0) |
| `big5` | trait shifts from the event on, −1…1 each |
| `half_life_days` | how fast the shift fades (none: it stays) |
| `preferences` | statements made then: `[{"topic", "value"}]`. A value leans with `true`/`false`, a number in −1…1, or a word such as `likes`, `dislikes`, `avoids`, `нравится` (a leading `not`/`не` turns it round); any other value is kept and shown but cannot move a prediction |
| `source` | who knows it: `self`, a relation's id, `record`, `model` or another short label (none) |
| `quote` | the persona's own words then, verbatim; the first person is allowed here (none) |
| `motivations` | the kinds it touches: `vital`, `cognitive`, `reproductive`, `self_realization`, `moral`, `altruistic`, `self_defence`, `self_preservation` |
| `people` | the relations who took part, by id: an interaction |
| `interaction` | the id one interaction has on both sides, when both are personas (none) |

## The simulator

```python
from pygmalion import PersonaSimulator

sim = PersonaSimulator("personas.json")   # or a dict of personas; k=5 memories, min_relevance=0.1
sim.predict("persona_ops", "2026-12-01", [
    {"id": "digest", "text": "Send a weekly email digest"},
    {"id": "push", "text": "Send push notifications every hour"},
    {"id": "weather", "text": "Show the weather"}])
# [{"id": "digest", "p": 0.8498, "reasons": ["likes email digest (said so on 2025-02-01)",
#                                            "remembers a good experience (email, 2025-02-01): …"]},
#  {"id": "push", "p": 0.162, "reasons": ["dislikes push notifications (said so on 2019-03-10)", …]},
#  {"id": "weather", "abstain": True,
#   "why": "as of 2026-12-01, nothing persona persona_ops has lived through or said bears on it"}]
```

**`predict(persona, as_of, candidates)`** reads each candidate's `title`, `text`, `output` and `description`. It
gives the probability that the persona would take the candidate, with the reasons, or an abstention with why
when nothing the persona has lived through or said by that date bears on it. It abstains rather than guess. The
probability is the logistic of the summed evidence: each stated preference the candidate touches adds ±1.5, and
each relevant memory that felt good or bad adds its valence × salience × recency. A candidate's `run_id` is passed
through.

**`simulate(persona, as_of, app)`** walks an app's steps (`{"name", "steps": [{"id", "text"}]}`). For each step it
returns the memories the step calls up, the preferences it touches, a think-aloud line from a template, and an
ease estimate on the Single Ease Question's 1–7 scale, with the `basis` it rests on. The estimate starts from a
neutral prior of 5. It gains a point when the persona has done something like the step that did not go badly. It
moves with how those experiences felt (two points at most either way) and with the stated preferences the step
touches (one point at most). A step nothing informs keeps the prior, and its basis says `prior only`. The report
gives the age, the stage, the epoch and the Big Five (reported, not used: no validated mapping from traits to
ease is encoded), the mean estimate, the hardest steps and how many steps were informed.

It reads words, not meaning. For the persona above, "Turn off push notifications" touches the dislike of push
notifications and recalls the bad experience, so it is rated 4, like "Open the notification settings", while
"Choose a weekly email digest" gets 7 and "Export the audit log as CSV" keeps the prior, 5. A person would find
turning the notifications off a relief. This is the kind of error the heuristic makes, and why its numbers are
not measurements.

**`persona_prompt(persona, as_of, ...)`** gives the persona-time prompt of one of the simulator's personas, with
the simulator's `embedder` (`PersonaSimulator(..., embedder=...)`) for the Self's search. Predictions stay lexical,
so that every reason can be traced to the words that caused it.

## With Neuronium

Name the plug-in in the workspace's `.neuronium/config.json`:

```json
{"plugins": {"pygmalion": {"use": "pygmalion.simulator:PersonaSimulator", "options": {"personas": "personas.json"}}}}
```

* Neuronium loads it as a Simulator (it has `predict` and `simulate`). A relative `personas` path is read from the
  project folder, which Neuronium passes as `root`.
* **Its search.** The simulator's constructor takes `retriever`, so Neuronium gives it the engine's passages store:
  the personas' records are indexed there (under `pygmalion`, apart from the data graph) when the plug-in is
  loaded, those no longer in the file are removed, and a persona-time prompt with a question searches them through
  the host (see [Searched by the host](#searched-by-the-host)).
* Predictions are reached through Neuronium's Python API, `engine.plugins.predict("pygmalion", persona, as_of,
  candidates)`; its CLI and HTTP API have no `predict` or `simulate` command yet. `simulate` is called on the
  plug-in itself (`engine.plugins.loaded["pygmalion"].simulate(...)`), and its trace is not journaled. So is
  `persona_prompt`, which is not part of the family's Simulator protocol.
* **Every prediction is journaled with `origin: simulated`, and predictions never train anything.** Neuronium
  writes each one as a `rate` entry by the plug-in, with the probability as the rating and the reasons as the
  reason. Syntropy ignores simulated entries by default. Neuronium's gate refuses any artifact compiled from them
  unless the workspace sets `learn.train_on_simulated`, and Neuronium's own learner learns from feedback on runs,
  not from the journal. As the family's contract puts it, a prediction is advice: it can order candidates, and it
  cannot overrule a failed mandatory checklist item.

## Research it rests on

One line each; the numbers are the authors' own. The literature behind the memory — autobiographical memory,
consolidation and reconsolidation, reflection, relationships over time, memory for language-model agents — is in
[LITERATURE.md](LITERATURE.md).

* **Systemic periodization of development** (B. N. Ryzhov, *Системная психология и социология*, 2012, No. 5 (I),
  pp. 5–24) — eight twelve-year epochs in four eras, each epoch with the motivation that leads in it, from a
  population study of motivation (1,100 people aged 15 to 91, Russia, 2006–2011). The epochs of `epoch`, `stage`
  and the Self.
* **ChronoDossier** ([arXiv 2611.25407](https://arxiv.org/abs/2611.25407)) — a long-form persona as an invariant
  identity plus a dated timeline tied to life phases, evaluated offline against known facts; memory acquisition
  from interaction and validation against real users are outside its scope, as they are outside Pygmalion's. The
  shape of a persona here.
* **TimeChara** ([arXiv 2405.18027](https://arxiv.org/abs/2405.18027)) — role-playing models show knowledge their
  character could not yet have at that point in time (point-in-time hallucination); why every question is asked
  *as of* a date and nothing later is visible.
* **Do AI personas grow?** ([arXiv 2608.06485](https://arxiv.org/abs/2608.06485)) — after life events, model
  personas shift their Big Five, usually by less than people do, with dispersion across personas compressed three-
  to four-fold: they simulate the mean of personality change, not its shape. Why the age drift is labelled a mean
  trend.
* **MemoryForge** ([arXiv 2608.00007](https://arxiv.org/abs/2608.00007)) — conditioning on an autobiographical
  memory base gave more human-like behaviour than injecting a static profile; why a persona is a biography to
  recall from.
* **LifeMem** ([arXiv 2608.19621](https://arxiv.org/abs/2608.19621)) — static-profile agents compress people
  within their group (identity essentialism); structured life-event retrieval improved alignment with human data,
  including within-person change across life stages.
* **Bounding knowledge in user simulators** ([arXiv 2608.30033](https://arxiv.org/abs/2608.30033)) — persona
  prompting gave near-perfect, "superhuman" reading performance; modelling a restricted working memory narrowed
  the gap to real pupils. Why recall returns at most `k` memories.
* **Generative Agents** ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)) — agents that store their
  experiences and retrieve them by recency, importance and relevance; their score adds the three, Pygmalion's
  multiplies them, so an unrelated memory never comes back, however important.
* **Character-LLM** ([arXiv 2310.10158](https://arxiv.org/abs/2310.10158)) — trains a model on a character's
  profile and experiences to act as that person; Pygmalion trains nothing, and its personas are synthetic.
* **Implicit preference updates** ([arXiv 2612.06323](https://arxiv.org/abs/2612.06323)) — assistants honoured
  explicitly declared preference revisions almost perfectly but recognised revisions implied by life events only
  2.2–13.3% of the time, against 93.3% for human annotators. Pygmalion honours explicit statements and infers
  nothing from events (see Not yet).
* **Over-determination** ([arXiv 2611.27449](https://arxiv.org/abs/2611.27449)) — persona-prompted synthetic survey
  respondents tracked their profile's average answer (correlations 0.59 and 0.55, against 0.44 for real people)
  far better than the matched individual (0.28 and 0.26); fit for questionnaire pretesting and broad segment
  comparisons, not for individual twins. Why a prediction here is advice.
* **Jev Digital Twin** ([arXiv 2612.03130](https://arxiv.org/abs/2612.03130)) — on held-out purchases, a prompted
  large-model twin reached 85% of people's retest agreement, below the 86% of ignoring the person; a twin learned
  from choices reached 92% and was far better calibrated (1.2 against 9.5 percentage points off purchase shares).
  Why Pygmalion abstains, and why learned calibration is on the Not yet list.
* **Rich self-reports** ([arXiv 2411.10109](https://arxiv.org/abs/2411.10109), v4) — simulations of 1,052 people
  reached 60.4% accuracy on General Social Survey items from demographics and 72.8% from interviews and surveys
  combined, against 79.5% for the people's own two-week retest; self-reports improved the prediction of
  personality traits but not of incentivized economic choices.
* **Silicon samples** ([arXiv 2209.06899](https://arxiv.org/abs/2209.06899)) — conditioned on real people's
  backstories, a language model reproduced the response distributions of many subgroups ("algorithmic
  fidelity"): the promise this line of work rests on.
* **Whose opinions do language models reflect?** ([arXiv 2303.17548](https://arxiv.org/abs/2303.17548)) — models'
  opinions were substantially misaligned with 60 US demographic groups, and the misalignment persisted after
  steering them towards a group.
* **Misportraying and flattening identity groups** ([arXiv 2402.01908](https://arxiv.org/abs/2402.01908)) —
  models that replace human participants misportray and flatten demographic groups; inference-time techniques
  reduce the harm but do not remove it. Why the personas here are synthetic and stand in for nobody.
* **Evaluating user simulators** ([arXiv 2611.24892](https://arxiv.org/abs/2611.24892)) — evaluation methods from
  four prior studies detected at most 6 of 10 deliberate failure categories; adding population-level and
  trace-level fidelity to real users caught all 10. What a validation of Pygmalion would need, and does not have.

## Not yet

* **Ryzhov's motivation test and curves**: the epochs and their leading motivations are encoded; the test (СПМ)
  that measures a person's eight motivations, and the curves of all eight over age, are not.
* **Pictures and voices**: Human is data, descriptions and references to files; nothing makes or checks a face
  or a voice.
* **Influence between personas**: an interaction is recorded on both sides under one id, each in its own words;
  one persona's events do not change another's Big Five or preferences, and what the two sides say happened is
  not reconciled.
* **Measured answers**: on LoCoMo only whether the evidence reaches the prompt is measured (above). The harness
  for the answers is ready (`benchmarks/locomo_qa.py`: the authors' F1, an optional judge, any OpenAI-compatible
  server) and tested with a made-up model; no model's answers have been scored yet. LongMemEval is not wired. The
  reference summarizer's summaries carry almost none of the details questions ask about (0.3% of the evidence): a
  question has to be searched for.
* **Facts from plain records**: a fact stays current only when a record states it (`facts`); nothing reads a
  change of state out of an ordinary record's text. The chat example asks the model to state the facts at intake;
  how reliably a model does so is not measured.
* **Automatic consolidation**: nothing runs on a clock; the host calls `consolidate` and `reflect` when it wants.
* **Reading less at scale**: `Store` reads one scope, but all of it (each record parsed once and kept): a context
  for a relationship of thirty years of near-daily talk takes 0.07 s, and grows with the relationship. Reading only
  what a prompt shows (the summaries in force, today, the salient records and the search's hits) is not done.
* **A measured persona-time prompt**: its order, budget and wording are chosen; how well a model reasons about or
  speaks as a persona from it is untested.
* **Learned calibration**: the weights are chosen, not fitted to anyone's choices, and nothing is measured
  against a person's retest agreement.
* **SUS and think-aloud on real models**: the ease estimate and the think-aloud line come from a heuristic and a
  template. There is no System Usability Scale, and no language model playing the persona through a real
  interface.
* **Implicit preference updates**: preferences change only when stated; nothing is inferred from events.
* **Meaning**: without an embedder Pygmalion's search is BM25 (shared word stems), so negation and paraphrase are
  missed; with an embedding model, its own or the host's, records are found by meaning too. Measured with one small
  English model only (bge-small, on LoCoMo's evidence); not with a multilingual model, and not on Russian.

## License

Apache-2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
