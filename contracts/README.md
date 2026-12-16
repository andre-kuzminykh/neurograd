# Contracts of the Neurograd family

The frameworks of the family never import each other. They agree on the data that passes between them, and on
the methods a plug-in offers. This folder holds the canonical, versioned definitions; every framework that reads
a contract keeps a byte-identical copy inside its own package, and `integration/` fails the build when a copy
drifts. A breaking change gets a new version (`journal/2`) next to the old one; a published version is never
edited.

## `neurograd.journal/1` — the decision journal

[`journal-1.schema.json`](journal-1.schema.json). One entry is one decision about a result:

| Field | Meaning |
|---|---|
| `actor` | who decided: a `person`, an `agent`, the `system` (the gate) or a `plugin`; an opaque id, never a name |
| `origin` | where the judgement came from: `human`, `agent` or `simulated` (a persona's prediction) |
| `scope` | whom the lesson is for: `personal`, `team` or `company` |
| `action` | `accept`, `reject`, `edit`, `rate`, `redo`, `auto`, `approve`, `revoke`, `rollback`, `promote`, `demote`, `admit`, `decide` |
| `target` | what it is about: a `run`, `op`, `skill`, `process`, `proposal`, `record`, `artifact`, `checklist`, `experiment` or `lesson`, with its id and version |
| `output`, `correction` | the result that was judged; for an `edit`, the result as it should have been |
| `reason`, `rating` | why, in words; a rating in [0, 1] |
| `checklist` | the binary checklist the result was judged by: each item with `must`, its verdict `yes`/`no`/`unknown` and who checked it |
| `candidates` | the alternatives that were on the table, and which one was chosen |
| `supersedes` | the earlier entry this one replaces (a changed verdict, a revocation) |

Entries are append-only. The effective verdict on a target is the last entry that nothing supersedes. A company
whose data model has decisions maps an entry onto a DECISION with its OPTIONS (`candidates`), CRITERIA
(`checklist`), ACTOR and source fragments.

**The provenance rule.** A learner (Syntropy) compiles only `origin: human` entries by default. Entries with
`origin: simulated` (Pygmalion's predictions) must not train a model or a prompt: synthetic data does not train
synthetic. The host's gate rejects an artifact compiled from simulated entries unless the workspace switches
that use on (`learn.train_on_simulated`, meant for a closed perimeter with a validated simulator). Synthetic
*tasks* are another matter: Syntropy may train on a task it made up when code computes the task's right result (a
verifier), never a model's opinion; such examples are not journal entries, and Syntropy's own data files mark them
`origin: synthetic`.

## `neurograd.artifact/1` — what a plug-in hands over

[`artifact-1.schema.json`](artifact-1.schema.json). A plug-in never changes the host directly: it hands over an
artifact (`fewshot-pack`, `prompt-pack`, `router`, `lora`, `model`, `persona-ranker`) with the journal slice it
was compiled from (count, first and last entry, a SHA-256 of the slice, the ids of the entries read and the
origins in it), whom it is for, what it applies to, a kind-specific payload, and the producer's own metrics. The
host trusts none of it: it recomputes the origins from the entries the ids name, measures the artifact again,
and admits it, rejects it, or leaves it for a person. An admitted artifact can be rolled back.

## The plug-in protocols

Plug-ins are structural: any object with these methods qualifies; no base class is imported.

**Adapter** (Syntropy):

```python
name: str
def compile(self, entries: list[dict]) -> dict          # journal/1 entries → an artifact/1 manifest
def apply(self, artifact: dict, request: dict) -> dict   # a model request → the same request, adapted
```

A request is `{"purpose", "role", "json", "task_type", "task", "messages": [{"role", "content"}]}`. The host
keeps tools, JSON mode and the purpose as they were, and never passes the yardstick to an adapter: requests of
the critic and the learner (verification, judging, checklists, gradients) are not adapted. By default an artifact
reaches only the worker's prose calls; its manifest may name other purposes in `applies_to.purposes`, never
the critic's or the learner's. An artifact aimed at them, or carrying settings that loosen what counts as done,
is refused at the gate from its manifest alone.

**Simulator** (Pygmalion):

```python
name: str
def predict(self, persona: str, as_of: str, candidates: list[dict]) -> list[dict]
    # per candidate: {"id", "p": 0..1, "reasons": [...]}  or  {"id", "abstain": True, "why": "..."}
def simulate(self, persona: str, as_of: str, app: dict) -> dict
    # {"trace": [...], "report": {...}}: a persona using an app as of a date
```

The host records every prediction in the journal with `origin: simulated`. Predictions are advice: they can
order candidates, never overrule a failed mandatory checklist item, and never train anything.
