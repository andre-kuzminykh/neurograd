# Changelog

All notable changes to Pygmalion are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the personas file format (`pygmalion.personas/0`) and the simulator's
heuristics, and every such change is listed here.

## Unreleased

A persona is now Human + Self + Social as of a date, and the persona-time prompt assembles it for one moment.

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
  budget, with its SHA-256 and every record it used.
* `name` for a persona; `PersonaSimulator(..., embedder=...)`; the simulator's report gives the epoch.
* **`PersonaSimulator(..., root=...)`**: where a relative personas path is found. Neuronium passes its project
  folder, so `"options": {"personas": "personas.json"}` works wherever the process was started.

### Changed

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
