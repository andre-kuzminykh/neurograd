# Pygmalion

**Personas that live in time.** Pygmalion models synthetic personas: an invariant core, a Big Five profile that
moves with age and with what happens to them, and a dated biography they remember — always *as of* a date. On top
of the personas, a simulator predicts how a persona would judge candidate results and how easy it would find each
step of an app.

> **A deterministic reference simulator for wiring and tests, not a validated model of a person.** Its verdicts
> come from a transparent heuristic over stated preferences and remembered events, so every number can be traced
> to its causes. It has not been calibrated against anyone's real choices. Use it to wire a product and its tests,
> to order candidates and to find questions worth asking real people — never as a person's verdict.

Pygmalion is a plug-in ("perk") for [Neuronium](../neuronium/) and also works alone. Pure Python ≥ 3.10, no
dependencies, offline and deterministic. Version 0.1.0 is a **reference implementation** (see [Not yet](#not-yet)).

*[Русская версия](README.ru.md)*

## Install

```bash
pip install pygmalion-personas  # the import name is `pygmalion`; `pygmalion` on PyPI is a different project
```

From a checkout of the family: `pip install -e './pygmalion[dev]'`, then `cd pygmalion && python -m pytest -q`.

## A persona

```python
from pygmalion import Event, Persona

ops = Persona(
    id="persona_ops", born="1990-04-12", traits="A synthetic operations lead.",
    baseline={"O": 0.6, "C": 0.7, "E": 0.4, "A": 0.6, "N": 0.4}, baseline_age=30,
    events=[
        Event(id="spam", kind="notifications", at="2019-03-10", salience=0.7, valence=-0.6,
              text="An app flooded the phone with push notifications", big5={"N": 0.1}, half_life_days=365,
              preferences=[{"topic": "push notifications", "value": "dislikes"}]),
        Event(id="river_town", kind="home", start="2020-01-01", end="2024-06-30",
              text="Lived in a small river town"),
        Event(id="digest", kind="email", at="2025-02-01", salience=0.6, valence=0.5,
              text="Switched to a weekly email digest and liked it",
              preferences=[{"topic": "email digest", "value": "likes"}]),
    ])

ops.age("2026-12-01")         # 36.638…
ops.stage("2026-12-01")       # "early adulthood" (the generic stages; see Periodization)
ops.big5("2026-12-01")        # {"O": 0.6006, "C": 0.7305, "E": 0.4, "A": 0.6011, "N": 0.3704}
ops.recall("2026-12-01", "notifications on the phone", k=3)   # the "spam" event: relevance × recency × salience
ops.preferences("2026-12-01")  # {"push notifications": {... "dislikes" ...}, "email digest": {... "likes" ...}}
ops.preferences("2025-02-01")  # only "push notifications": the digest was said on that day, not before it
```

### As of a date

* Every question takes `as_of`: an ISO date (the start of that day) or datetime (`Z` or an offset is converted to
  UTC; a time without one is taken as UTC).
* **Nothing that begins at or after `as_of` is visible.** A persona does not know its own future; asked as of a
  bare date, it does not know that day's events either. An interval still going on is recalled as `ongoing`, and
  its end is not revealed.
* A date before birth is refused, not answered.
* Age is exact: a whole number on the birthday. Someone born on 29 February has it on 28 February in common years.

### Memory, preferences and the Big Five

* **`recall(as_of, query, k=5)`** returns at most `k` memories — a bounded working memory — ranked by relevance ×
  recency × salience. Relevance is lexical (shared word stems; 1 for an empty query). Recency halves every
  `memory_half_life_days` (five years by default), counted from the event, or from the end of an interval that
  ended. The three are multiplied, so a memory that shares nothing with the query never comes back, however
  salient.
* **`preferences(as_of)`** gives the latest stated value per topic (topics compared case-insensitively), with when
  and in which event it was said. A later statement supersedes an earlier one. Only explicit statements count:
  nothing is inferred from events.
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

### Periodization

`stage(as_of)` names the period of life from a pluggable list of `(from_age, name)`. The intended scheme is
B. N. Ryzhov's systemic periodization of development (2012). **It is not encoded:** its stage names and
boundaries are not written into this code, and none are guessed. Until it is, the default is `GENERIC_STAGES`, a
coarse textbook division: infancy from 0, early childhood from 3, middle childhood from 6, adolescence from 12,
early adulthood from 18, middle adulthood from 40, late adulthood from 65. Pass your own list (it must start at
age 0) to use another.

## The personas file

`load_personas` reads Pygmalion's own format, `pygmalion.personas/0`, and `save_personas` writes it. It is not a
family contract and may change before 1.0. Unknown fields are refused, so a typo does not pass silently.

```json
{"format": "pygmalion.personas/0",
 "personas": [
  {"id": "persona_ops", "born": "1990-04-12", "traits": "A synthetic operations lead.",
   "big5": {"O": 0.6, "C": 0.7, "E": 0.4, "A": 0.6, "N": 0.4}, "big5_age": 30,
   "events": [
    {"id": "spam", "kind": "notifications", "at": "2019-03-10", "salience": 0.7, "valence": -0.6,
     "text": "An app flooded the phone with push notifications", "big5": {"N": 0.1}, "half_life_days": 365,
     "preferences": [{"topic": "push notifications", "value": "dislikes"}]},
    {"id": "river_town", "kind": "home", "start": "2020-01-01", "end": "2024-06-30",
     "text": "Lived in a small river town"}]}]}
```

| Persona field | Meaning (default) |
|---|---|
| `id`, `born` | unique id; ISO date of birth |
| `traits` | free text: the invariant core |
| `big5` | O, C, E, A, N on 0–1, all five (0.5 each); `baseline` in Python |
| `big5_age` | the age the `big5` describes (30); `baseline_age` in Python |
| `memory_half_life_days` | how fast recall fades (1825) |
| `periodization` | `[[from_age, name], …]` starting at 0 (`GENERIC_STAGES`) |
| `events` | the timeline |

| Event field | Meaning (default) |
|---|---|
| `id`, `kind`, `text` | unique within the persona (`e1`, `e2`, …); a short label (`event`); what happened |
| `at` — or `start` and an optional `end` | a moment, or an interval (without `end`, still going on) |
| `salience` | how much it matters to the persona, 0–1 (0.5) |
| `valence` | how it felt, −1…1 (0) |
| `big5` | trait shifts from the event on, −1…1 each |
| `half_life_days` | how fast the shift fades (none: it stays) |
| `preferences` | statements made then: `[{"topic", "value"}]`. A value leans with `true`/`false`, a number in −1…1, or a word such as `likes`, `dislikes`, `avoids`, `нравится` (a leading `not`/`не` turns it round); any other value is kept and shown but cannot move a prediction |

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
gives the age, the stage and the Big Five (reported, not used: no validated mapping from traits to ease is
encoded), the mean estimate, the hardest steps and how many steps were informed.

It reads words, not meaning. For the persona above, "Turn off push notifications" touches the dislike of push
notifications and recalls the bad experience, so it is rated 4, like "Open the notification settings", while
"Choose a weekly email digest" gets 7 and "Export the audit log as CSV" keeps the prior, 5. A person would find
turning the notifications off a relief. This is the kind of error the heuristic makes, and why its numbers are
not measurements.

## With Neuronium

Name the plug-in in the workspace's `.neuronium/config.json`:

```json
{"plugins": {"pygmalion": {"use": "pygmalion.simulator:PersonaSimulator", "options": {"personas": "personas.json"}}}}
```

* Neuronium loads it as a Simulator (it has `predict` and `simulate`). A relative `personas` path is read from the
  process's current directory, not from the workspace: run Neuronium from the folder that holds the file, or give
  an absolute path.
* Predictions are reached through Neuronium's Python API, `engine.plugins.predict("pygmalion", persona, as_of,
  candidates)`; its CLI and HTTP API have no `predict` or `simulate` command yet. `simulate` is called on the
  plug-in itself (`engine.plugins.loaded["pygmalion"].simulate(...)`), and its trace is not journaled.
* **Every prediction is journaled with `origin: simulated`, and predictions never train anything.** Neuronium
  writes each one as a `rate` entry by the plug-in, with the probability as the rating and the reasons as the
  reason. Syntropy ignores simulated entries by default. Neuronium's gate refuses any artifact compiled from them
  unless the workspace sets `learn.train_on_simulated`, and Neuronium's own learner learns from feedback on runs,
  not from the journal. As the family's contract puts it, a prediction is advice: it can order candidates, and it
  cannot overrule a failed mandatory checklist item.

## Research it rests on

One line each; the numbers are the authors' own.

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

* **Ryzhov's systemic periodization** (2012), the intended scheme for `stage`: its stage names and boundaries are
  not encoded, and none are guessed.
* **Multimodal appearance**: no face, voice or look; a persona is text and numbers.
* **A social-ties graph**: no family, colleagues or friends, and no influence between personas.
* **Learned calibration**: the weights are chosen, not fitted to anyone's choices, and nothing is measured
  against a person's retest agreement.
* **SUS and think-aloud on real models**: the ease estimate and the think-aloud line come from a heuristic and a
  template. There is no System Usability Scale, and no language model playing the persona through a real
  interface.
* **Implicit preference updates**: preferences change only when stated; nothing is inferred from events.
* **Meaning**: matching is lexical (shared word stems), so negation and paraphrase are missed.

## License

Apache-2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
