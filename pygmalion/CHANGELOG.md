# Changelog

All notable changes to Pygmalion are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the personas file format (`pygmalion.personas/0`) and the simulator's
heuristics, and every such change is listed here.

## Unreleased

### Added

* **`PersonaSimulator(..., root=...)`**: where a relative personas path is found. Neuronium passes its project
  folder, so `"options": {"personas": "personas.json"}` works wherever the process was started.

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
