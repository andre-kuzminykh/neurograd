# Pygmalion: hypotheses and experiments

Each hypothesis has three parts:
* the experiment that tests it;
* where it runs:
  * **here**: offline, free;
  * **GPU**: the owner's RTX 8000 with local open-weight models, never a paid API;
  * **people**;
* its status: **done**, **ready** (code exists, not run), **proposed** (designed in the conversation, no code) or
  **waits** (on the owner's answer).

The evidence for the done items is in [notes.md](notes.md), sections 4.1 to 4.3.

## A. Memory as the standard benchmarks see it ("not worse than the standard")

**A1.** Searching only what the persona knew as of the date brings a question's evidence into a bounded prompt as
well as the family's host search does.
* Experiment: LoCoMo, evidence recall@k and evidence in a prompt of 4,000, 8,000 and 16,000 characters.
* Where: here.
* Status: **done**.
  * Own search 0.599 at 10; host 0.600.
  * Held out: 0.584 and 0.584.
  * A prompt of 8,000 characters holds 0.599.

**A2.** Meaning adds what words miss, most where the evidence shares the fewest words with the question.
* Experiment: LoCoMo with a small embedding model in the host.
* Where: here (CPU).
* Status: **done**.
  * 0.650 in a prompt of 8,000 characters.
  * Multi-hop 0.310 to 0.402 at 10.
* Open: a multilingual model; Russian data.

**A3.** A model answering from Pygmalion's prompt of 8,000 characters comes close to the same model answering
from the whole conversation, at a fraction of its length.
* Experiment: `benchmarks.locomo_qa` with three contexts: `pygmalion`, `pygmalion+host` and `full`. The answering
  model is the same in all three; scored as LoCoMo's authors score it.
* Where: GPU.
* Status: **ready**, tested with a made-up model only.

**A4.** Where the history does not fit in a context, Pygmalion beats the whole history.
* Experiment: LongMemEval, the long variant.
* Where: GPU for answers; the evidence-recall part could run here.
* Status: **proposed** (not wired; task 29 of the session).

**A5.** Summaries written by a model carry more of the evidence than the reference summarizer's 0.3%.
* Experiment: LoCoMo, the pyramid alone, model summaries against extractive ones.
* Where: GPU.
* Status: **proposed** (the model summarizer exists as a hook: `ModelSummarizer`).

## B. One personality over decades (the owner's target)

**B1.** Identity, the present state, stated preferences and highlights hold over thirty years at a fixed budget,
while old small talk fades.
* Experiment: `benchmarks.continuity`, probes at years 1, 10 and 30.
* Where: here.
* Status: **done**, but on a life written in Pygmalion's own format.

**B2.** B1 holds when the life is told as ordinary conversations and Pygmalion's intake extracts the facts and
events itself.
* Experiment:
  1. A generator that tells the same seeded life as conversations (no model).
  2. Intake by a local model.
  3. The probes of B1, scored against the generator's truth.
* Where: the generator here; the intake on the GPU.
* Status: **waits**: "Start the personality-consistency test with a life told as conversations?" was asked and
  not yet answered.

**B3.** Trait consistency. The Big Five measured through the persona-time prompt:
* agree almost fully for pairs a week apart;
* follow `Persona.big5(as_of)` across decades;
* stay constant for an assistant.

Details:
* Experiment: IPIP items (public domain) put to the persona at chosen moments.
* Report: test–retest correlation or ICC per trait; drift per decade against the recorded drift.
* Reference band: human rank-order stability (Roberts & DelVecchio 2000).
* Where: GPU.
* Status: **proposed**.

**B4.** No contradiction about the past across years: the facts hold, while the appraisal may change.
* Experiment: fixed questions about the past at years 1, 10 and 30.
* Scoring:
  * contradictions found by a judge;
  * a cheaper check first, by natural-language inference (as in Dialogue NLI);
  * where the generator's truth allows, offline.
* Where: here and GPU.
* Status: **proposed**.

**B5.** No knowledge from the future: a context as of t holds nothing dated after t, and an answer from it states
nothing that happened later.
* Experiment:
  * the context, at every step, offline;
  * the answers, on synthetic lives (no prior knowledge to leak).
* Where: here; GPU for answers.
* Status: **proposed**. The context property is already checked by tests in the suite (a recall never returns a
  later event; a relation's change reveals nothing later) and was checked once by a scratch run of random prompts
  and contexts. The bench would report it per probe.

**B6.** "A Turing test over time" (figurative): a blind judge cannot tell Pygmalion's answer from an oracle
witness's who knows the whole life up to that date.
* Pass: about 50%.
* The judge must reliably reject the known-bad controls (no memory; years shuffled).
* Experiment: pairwise, with the order swapped in every pair; the controls in every batch; judges from model
  families other than the answerer's.
* Where: GPU.
* Status: **proposed**.

**B7.** The model judge agrees with people well enough to be used between their checks.
* Experiment: the owner, or a few people, judge a sample of B6's pairs blind. Report Cohen's kappa with the judge.
* Where: people.
* Status: **proposed**.

**B8.** In real use the assistant feels like the same someone over weeks.
* Experiment: the owner's own chat (`pygmalion/examples/chat.py`), with notes kept.
* Where: GPU and the owner.
* Status: **ready**.

## C. At scale

**C1.** Recording, a context and forgetting stay in milliseconds at a million interactions.
* Experiment: a scratch load test (figures in `pygmalion/README.md`).
* Where: here.
* Status: **done**.
  * p50 0.43 ms to record.
  * 22 ms for a context.
  * 4 ms to forget a user.

**C2.** A long relationship's context stays fast.
* Experiment: `benchmarks.continuity`.
* Where: here.
* Status: **done**: 63 ms at year 30.
* Open: a context still reads every record of its scope.

## Order proposed to the owner

1. **B2 without a model:** the generator of a life told as conversations, plus the offline layer (B1 on it, B5,
   the offline part of B4). Everything else depends on it, or it measures itself.
2. **The intake on the GPU:** B2 in full, then B3, B4 and B6 with a judge and the controls.
3. **B7:** people calibrate the judge.
4. **A3:** the owner's answer runs, which are ready now and can go at any time.
5. **A4 and A5.**

Nothing here is built without the owner's go-ahead: B2 waits on their answer.
