# Changelog

All notable changes to Pygmalion are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the personas file format (`pygmalion.personas/0`) and the simulator's
heuristics, and every such change is listed here.

## Unreleased

A persona is now Human + Self + Social as of a date, and the persona-time prompt assembles it for one moment. A
memory keeps an AI assistant, its users and their relationships as such personas, with every life cut into a pyramid
of periods that are summarized when they close and looked back on later.

### Added

* **Ryzhov's systemic periodization** (`pygmalion.stages`), from the source (B. N. Ryzhov, *Системная психология
  и социология*, 2012, No. 5 (I), pp. 5–24, Table 2): eight epochs in four eras, each with its leading motivation
  and closing crisis; `Persona.epoch(as_of)`; a persona's own epoch starts (`epochs`). Only the leading motivations
  are encoded: not the motivation test, not the curves.
* **Self** (`pygmalion.selfhood.Selfhood`): `search` (recall with a pluggable embedder) and `by_epoch` (the life so
  far, epoch by epoch). `recall(..., epochs=[...])` narrows memories to epochs; every memory carries the epoch it
  began in. `motivation_boost`, a hypothesis that is off by default, lifts memories that touch the leading
  motivation of the current epoch.
* **Records in the third person**, with who knows them: an event's `source`, `quote` (the persona's own words,
  verbatim), `motivations` and `people`.
* **Human** (`pygmalion.human.Layer`): dated layers of appearance, voice and style, with references to files that
  Pygmalion never opens; `Persona.look(as_of)`.
* **Social** (`pygmalion.social.Relation`): relations over time and the interactions with them;
  `Persona.circle(as_of)`.
* **Real people**: `synthetic: false` requires the person's `consent` (`by`, `at`, `scope`).
* **The persona-time prompt** (`pygmalion.prompt.persona_time_prompt`, `PersonaSimulator.persona_prompt`): core,
  Human, Self and Social as of a date, in English or Russian, for `observe` or `embody`, within a character
  budget, with its SHA-256 and every record it used. The time left until the crisis that closes the epoch is in
  years, then months, then days ("in 0.0 years" in an epoch's last days).
* `name` for a persona; `PersonaSimulator(..., embedder=...)`; the simulator's report gives the epoch.
* **`PersonaSimulator(..., root=...)`**: where a relative personas path is found. Neuronium passes its project
  folder, so `"options": {"personas": "personas.json"}` works wherever the process was started.
* **The pyramid of periods** (`pygmalion.periods`): as of a moment, the life is cut without gaps or overlaps into the
  completed epochs, the years of the current one, the months of this year, the weeks of this month and the days of
  this week, and today; units nest and keep one key at every later moment. `pyramid(persona, as_of)`.
* **Summaries, consolidation and reflection** (`pygmalion.summaries`): `consolidate` summarizes every closed period
  from the days up, each as of its end; `reflect` summarizes a closed period, or the whole life, again from a later
  moment, with what followed in view. Every version is kept with when it was written, and the one in force as of a
  date is the latest written by then. `Extractive`, the offline reference summarizer, keeps the peak, the most
  intense moment and the end; `ModelSummarizer` asks a model only through a function the host passes. Records of
  salience 0.8 and up stay visible under any summary. A summary in the first person is refused.
* **An assistant is a persona** (`kind="assistant"`): synthetic, with no Ryzhov epochs and no age drift of the Big
  Five; its eras are its own `periodization`. `Persona.eras()`.
* **Relations link personas and change**: `Relation.persona` names the other persona; `history` holds dated
  changes of closeness and role; `closeness_at`, `role_at`, `changes_before`. An event's `interaction` id ties the
  two sides of one interaction.
* **Scopes**: `Persona.view(scope)` and `scope_key`; `all`, `self`, `with:<id>`, `self+<id>`.
* **`Memory`** (`pygmalion.memory`): an assistant, its users, their relationships and the summaries of their
  lives. `meet`, `change`, `record`, `interact` (both sides, one id; what each side said of itself then as
  `facts_a`/`facts_b` and `preferences_a`/`preferences_b`), `relationship`, `pyramid`, `context` (the assistant's
  prompt, the user's, and their relationship, with nothing from another user; each part gets up to its share of the
  budget and passes on what it leaves, and the whole keeps to the budget, headings included), `consolidate` and
  `reflect` per scope, `forget` and `forget_events` (with everything about them held elsewhere), and the
  `pygmalion.memory/1` file.
* **Current facts**: an event's `facts` (`[{"topic": "city", "value": "Kazan"}]`; `None` when it no longer holds)
  and `Persona.facts(as_of)`, the latest per topic. The persona-time prompt shows them as `## Current facts`, so a
  move or a new job stays in every prompt, not only when asked about (in the thirty-year bench the present city and
  work were in a context without a question at year 10 only; now at years 1, 10 and 30).
* **Defining moments**: `defining_moments(persona, as_of, k=10)`, the most salient records of the life (salience
  0.8 and up), shown above the pyramid as `## Defining moments` (`k_defining`, 10) and no longer repeated under
  their summaries (Singer et al., 2013). In the thirty-year bench all eight highlights are in the context at year 30
  without a question (4 of 8 before).
* **A chat that remembers** (`examples/chat.py`): an assistant on any OpenAI-compatible server (a local one is
  enough), answering from `Store.context` and writing each exchange down through the same model, in the third
  person, with the facts and preferences the user stated; what it writes wrongly is recorded plainly instead.
* [LITERATURE.md](LITERATURE.md): the research behind the memory, each work with its place here.
* **`Store`** (`pygmalion.store`): what a `Memory` holds, in one SQLite file (the standard library's), read one
  scope at a time — a context for one user reads nothing of any other user's. The same methods and the same texts
  as `Memory` (both read through `Reading`); consolidation of the periods that have fallen due since the last
  time; forgetting by index, which reads only the rows about what goes; `vacuum`, `from_memory`, `to_memory`,
  `to_dict`, `load`, `reindex`. Its own file format, `pygmalion.store/1`. A differential test runs the same random
  operations on both and compares every answer, error and state. A record's row never changes once written, so a
  record read is parsed once and kept (100,000 at most): a context after thirty years of near-daily talk takes
  0.07 s (0.18 s before).
* **Search through the host** (`pygmalion.retrieval`): a record as a `neurograd.retrieval/1` passage (`passage`,
  `passages`) in a host's Retriever, bound to a namespace by `Index`. `Store(retriever=...)` keeps the passages in
  step with the records; `Selfhood(..., retriever=, groups=)` takes the host's ranking into its own, keeps only the
  records of its scope as of the date and lists the others it was given in `foreign`;
  `persona_time_prompt(..., retriever=)`; `PersonaSimulator(..., retriever=)`, which Neuronium fills with its own.
  A byte-identical copy of the contract, and a copy of the host's validator, are in `pygmalion.contracts`.
* `Persona.group_of(event)` (who a record was shared with, as one string) and `Persona.groups(scope)` (the groups
  a scope keeps).

### Fixed

* **A meeting links both sides or neither.** When the second side of `Memory.meet` was refused, the first kept its
  new relation.
* **A consolidation that cannot finish writes nothing.** Consolidating up to a date before one persona's birth
  wrote the summaries of the personas added before it, then failed.

### Changed

* **Asked something, recency counts half.** `recall` and `Selfhood.search` rank by `relevance × salience ×
  (½ + ½ × recency)` when there is a question, and by `relevance × recency × salience` as before when there is
  none. With recency in full, a newer and weaker match pushed the evidence a question asked for out of the top
  five: on LoCoMo the search with Neuronium's ranking fell to 0.413 at 5, below Neuronium's alone (0.525). With
  relevance alone first, an old job came before the present one in the thirty-year bench.
* **`Selfhood` searches as Neuronium does.** Okapi BM25 over the persona's records known as of the date, with a
  copy of Neuronium's tokenizer, stemmer and constants (`_text.stems`, `_text.BM25`; the family's integration tests
  keep the copy equal and check that the two rank a persona alike), and an embedder's ranking fused with it by
  reciprocal rank; an embedder marked `offline` only adds what the words missed. With a host, its ranking (its own
  fusion of words and vectors) is taken whole and the words add what it did not return: fused as an equal, they
  counted twice. `Selfhood.relevance(as_of, query)` gives each memory's relevance, the BM25 score at its place in
  the fused order over the best, so it no longer depends on how many memories are asked for (a host's hit counted
  1 − i/n over its n hits, so a larger `k` reordered the top); `Selfhood.index(as_of)`. Words had counted alike,
  then by rarity alone; the embedder's cosine was taken as is, beside the words' score. `Persona.recall` still
  counts shared words alike: the simulator's `min_relevance` is set on that scale. On LoCoMo, offline, Pygmalion's
  own search finds 0.528 of the evidence in the top five (0.385 as first measured; Neuronium's 0.525), 0.517 on the
  five conversations nothing was chosen on (0.369), and the persona-time prompt of 8,000 characters shows 0.599
  (0.448).
* **The persona-time prompt shows the life as a pyramid** of summaries, from the whole life down to yesterday, and
  today's records as they are; `history="epochs"` gives the life epoch by epoch as before. It takes `summaries=`
  (the summaries in force as of the date) and `scope=`, and lists the summaries it used. An assistant's prompt says
  it is an assistant, not a person.
* **`stage` gives Ryzhov's epoch by default** (`"young adulthood"` at 36, was `"early adulthood"`). Pass
  `periodization=GENERIC_STAGES` for the old names.
* **The personas file is `pygmalion.personas/1`.** `/0` files are still read, and a `/0` persona without a
  periodization keeps the generic stages.
* **A record in the first person is refused** ("I", "my", "we", "я", "мне", "наш" …): rewrite it in the third
  person, or put the persona's words in `quote`. Roman numerals ("Пётр I", "World War I"), acronyms in capitals
  and initials ("Я. Иванов") are not taken for pronouns. So is a record that begins before birth, and a persona with a
  `consent` that says it is synthetic.

## 0.1.0 — 2026-12-09

The first release: a deterministic reference simulator for wiring and tests, not a validated model of a person.

### Added

* **`Persona` and `Event`** (`pygmalion.persona`): an invariant core, a Big Five baseline and a timeline of events
  (moments or intervals) with trait shifts, half-lives and stated preferences.
  * Every question is asked as of a date, and nothing that begins at or after it is visible.
  * `age` is exact. `stage` reads a pluggable periodization; Ryzhov's systemic periodization (2012) is the
    intended scheme and is not encoded yet, so the default is a coarse generic division.
  * `big5(as_of)` adds an age drift approximating the mean-level trends of Roberts, Walton & Viechtbauer (2006),
    with sizes chosen, not fitted, and no drift for extraversion.
  * `recall` returns at most `k` memories, ranked by relevance × recency × salience.
  * `preferences` gives the latest statement per topic.
  * `load_personas` and `save_personas` read and write the `pygmalion.personas/0` JSON format.
* **`PersonaSimulator`** (`pygmalion.simulator`), a Simulator for Neuronium.
  * `predict` gives a probability with reasons, or abstains rather than guess.
  * `simulate` gives a trace with a Single Ease Question (1–7) estimate per step, and a report.
  * Both rest on a transparent lexical heuristic, documented with its known errors.
