# Changelog

All notable changes to Syntropy are listed here. The project follows [semantic versioning](https://semver.org/);
until 1.0, minor versions may change the pack's payload and the export files, and every such change is listed here.

## Unreleased

### Changed

* **The pack's journal digest lists the ids of the entries it read** (`ids`, in order), as `artifact/1` now
  allows. Neuronium's gate recomputes the entries' origins from those ids instead of trusting the `origins` the
  manifest states, so a pack that claims only people's verdicts but read simulated ones is refused.

## 0.1.0 — 2026-12-09

The first release: a reference implementation, small on purpose.

### Added

* **`FewShotCompiler`** (`syntropy.fewshot`), an Adapter for Neuronium.
  * `compile` turns the decision journal into a `fewshot-pack` artifact (`neurograd.artifact/1`). The manifest
    carries the journal digest, computed exactly as the host computes it, `applies_to.task_types`, the producer
    and its own metrics. Every example names the journal entry, run and reason it came from. The same slice and
    options give the same artifact id.
  * `apply` adds up to `k` similar examples to the worker's system message. Every other field stays unchanged, and
    requests of the yardstick (verification, judging, evals, checklists, security, the learner's and the planner's
    calls, JSON mode) come back untouched.
* **`syntropy.journal`**: reading and checking a `neurograd.journal/1` journal, the effective entries, filtering by
  origin, and the provenance rule (`allow_simulated`, off by default).
* **`syntropy.datasets`**: SFT, preference-pair and binary (KTO-style) exports, with an `export.json` naming the
  journal slice and the entry behind every record. Syntropy does not train.
* **`syntropy.contracts`**: byte-identical copies of the family's `journal/1` and `artifact/1` schemas and a
  stdlib validator.
