# Research: Pygmalion

Material for a scientific paper on Pygmalion: personas that live in time, and an assistant's memory of itself, its
users and their relationships. The owner asked for everything discussed to be kept here, so that the next agent
can pick it up. On 2026-12-17 the owner asked for the article itself; it is in `article.md` and `article.ru.md`.

| File | What it holds |
|---|---|
| [notes.md](notes.md) | the owner's idea and decisions; the design and what grounds each part; every measurement, with its file and commit; what each measurement found and what changed; what other systems report; a critique of the standard benchmarks; the proposed measure of personality consistency and "a Turing test over time"; threats to validity; commands to reproduce; new sources, verified |
| [plan.md](plan.md) | hypotheses and experiments, each marked done, ready, proposed or waiting on the owner, and where it runs (offline, the owner's GPU, people) |
| [summary.ru.md](summary.ru.md) | the same, short, in Russian |
| [article.md](article.md) | the scientific article, written from this material: the formal model (a persona as of a date, the calendar pyramid, bitemporal reflection, scopes) with four propositions proved in an appendix; the offline measurements; the twelve defects; what the standard benchmarks miss; a protocol for personality consistency, to be pre-registered before its first run, and "a Turing test over time". It reports no model's answers |
| [article.ru.md](article.ru.md) | the same article in Russian, with an English abstract |

**Where it stands (2026-12-16).**
* The memory is built and measured offline on LoCoMo and on a thirty-year bench in compressed time.
* The measure the owner wants (personality consistency over time) is designed, not built.
* It waits on the owner's answer to "Start the personality-consistency test with a life told as conversations?"

**Rules for continuing.**
* A figure goes in only from a results file: `benchmarks/results/`, or a file next to the experiment.
* A source goes in only after it is checked on arXiv or Crossref.
* When a figure the article quotes changes, update `article.md` and `article.ru.md` together; Appendix C of the
  article names the file each figure comes from.
* Model runs happen on the owner's GPU, after their go-ahead; there is no paid API.
* Keep this folder current when something is measured. The code's own record stays in
  [pygmalion/CHANGELOG.md](../../pygmalion/CHANGELOG.md) and
  [benchmarks/RESULTS.md](../../benchmarks/RESULTS.md) section 8.
