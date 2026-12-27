# The Neurograd family — working contract

Neurograd is a family of open frameworks for business work done by models and people together. Each framework
lives in its own folder, with its own package, tests, documentation and release, so that it can be developed,
published and moved out on its own. They work together only through shared **contracts**.

| Folder | Framework | What it is for | State |
|---|---|---|---|
| [`neuronium/`](neuronium/) | **Neuronium** | the operating system: a skill graph of model and code calls searched by agentic GraphRAG, a typed data graph, acceptance checklists, the decision journal, gated self-improvement | implemented |
| [`syntropy/`](syntropy/) | **Syntropy** | learning from people's corrections: few-shot packs for API models; the **Work Models** (cortex, reflex) that Neuronium's Work Graphs run on, trained from metrics, people's data and verified synthetic tasks (SFT, DPO, KTO, GRPO; LoRA, QLoRA; served quantized) | few-shot compiler; the Work Models' loop, its trainer run on a tiny model only |
| [`pygmalion/`](pygmalion/) | **Pygmalion** | personas that live in time (Human, Self, Social as of a date) and their persona-time prompt, to pre-test results on a twin of the user and to remember an assistant's users and relationships | contract, Ryzhov's periodization, the persona-time prompt, the memory (pyramid of summaries, reflection, relationships; in SQLite at scale, searched through the host) and a reference simulator |
| — | six more | planned; each gets its own folder and this table's row when it starts | — |

Read the framework's own `AGENTS.md` before changing it. Neuronium's is
[neuronium/AGENTS.md](neuronium/AGENTS.md).

Picking up the work in progress? Start with [NEXT-AGENT.md](NEXT-AGENT.md) (in Russian, the owner's language): the goal, what
is done, what to build and in which order, each step with what "done" means. [HANDOFF.md](HANDOFF.md) has the details:
branches, commands, facts of the code, history.

## Rules for the whole family

1. **No framework imports another.** Integration goes through [`contracts/`](contracts/): versioned data formats
   (the decision journal, the artifact manifest, the retrieval passage) and duck-typed protocols. Neuronium is the host: it defines the
   plugin protocols and the gate every plugin artifact passes. A framework's tests pass with only that framework
   installed.
2. **Contracts are versioned and copied, not shared by import.** The canonical files are in `contracts/`; a
   framework that reads a contract keeps a byte-identical copy in its package, and
   [`integration/`](integration/) fails the build when a copy drifts. A breaking change gets a new version
   (`journal/2`), never an edit of `journal/1`.
3. **Each framework is publishable alone.** Its folder has its own `pyproject.toml`, `README.md`, `LICENSE`,
   `NOTICE`, tests and changelog, and nothing in it reaches outside the folder except the contract copies.
4. **Offline and deterministic by default; secrets in environment variables only; honest behaviour beats green
   output.** The details are in each framework's `AGENTS.md`; they apply to all of them.
5. **Synthetic judgements never train.** Syntropy learns from real people's decisions, reference data and
   synthetic *tasks* whose right result is computed by code (a verifier), never from a model's opinion of an
   answer: not from Pygmalion's simulated verdicts (the one exception, a validated simulator reward inside a
   closed perimeter, must be switched on explicitly and is labelled in the journal) and not from an LLM judge.
   Verified synthetic examples stay within a minimum share of people's and reference data, and a trained model is
   measured on people's held-out examples only. Everything a plugin produces goes live only through Neuronium's
   gate, which includes the security suite.
6. **No personal data and no model identifiers** in code, docs, commits or pull requests.

## Before you push

Run the suite of every framework you touched, from its folder, and the integration tests when a contract or a
plugin protocol changed:

```bash
cd neuronium && python -m pytest -q && cd ..
cd syntropy && python -m pytest -q && cd ..
cd pygmalion && python -m pytest -q && cd ..
python -m pytest -q integration
```

CI minutes are metered: CI is the gate, not the debugger.
