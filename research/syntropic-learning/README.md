# Syntropic Learning: research notes

Evaluation-guided data synthesis for the two Work Models (cortex, reflex) that Neuronium's Work Graphs run on.
First iteration, December 2026. **No experiment has been run**; every results table is empty until logs fill it.

| File | What it is |
|---|---|
| [summary.ru.md](summary.ru.md) | a short summary in Russian: hypothesis, novelty, closest work, limitations, the lean experiment, questions for the owner |
| [paper.md](paper.md) | the paper draft: formal model, method, related work, protocol, pending results, references, divergences from the brief (Appendix C). The owner writes the paper separately; this file stays as it is, as material, and is not rewritten |
| [article.md](article.md) | the scientific article, written at the owner's ask on 2026-12-16 from the material here and revised the same day after an independent review: formal model, analysis of the allocation rules (when gap-proportional allocation is optimal — if and only if; when marginal allocation is optimal), the pre-registered protocol and the pipeline check. A method paper: it reports no results |
| [article.ru.md](article.ru.md) | the same article in Russian, with an English abstract |
| [article-src/](article-src/README.md) | the article's sources and its build and checks; the two articles are generated from them and never edited by hand |
| [plan.md](plan.md) | the implementation plan for a separate experiment branch: sandbox, data, arms, statistics, the lean first experiment |
| [review.md](review.md) | a critical reviewer's report: what would falsify each claim, what remains without the name, what is missing |
| [smoke-2026-12-16/](smoke-2026-12-16/README.md) | the record of a plumbing check on a 0.8B base on a CPU; not evidence for any hypothesis |

What exists in code is in [`syntropy/`](../../syntropy/) (Syntropy 0.2) and [`neuronium/`](../../neuronium/). The
sandbox, the allocation arms beyond `needs.plan`, and the robot adapter are proposals: they go on a branch of their
own (`research/syntropic-learning-exp`) once the owner agrees, and change no production code.
