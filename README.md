# Neurograd

**Neurograd is a family of open frameworks for business work that models and people do together.** Each
framework lives in its own folder and is released on its own; they work together through versioned contracts,
never through imports.

| Framework | Purpose | Folder |
|---|---|---|
| **Neuronium** | An operating system for business work that improves itself: a skill graph of model and code calls found by agentic GraphRAG, a typed data graph, binary acceptance checklists, a decision journal, and learning that passes a gate you control. | [`neuronium/`](neuronium/) |
| **Syntropy** | Learning from people's corrections: few-shot packs for API models, and the Work Models that Neuronium's Work Graphs run on — cortex (thinks) and reflex (carries out: steps, tool calls and the decisions inside a graph) — trained inside a closed perimeter from metrics, people's data and verified synthetic tasks. | [`syntropy/`](syntropy/) |
| **Pygmalion** | Personas that live in time: how they look and sound, a third-person biography cut by Ryzhov's epochs of life, the people around them — all as of a date, assembled into a persona-time prompt for each moment. Used to pre-test results on a twin of the user. | [`pygmalion/`](pygmalion/) |

Six more frameworks are planned; each will get its own folder.

```mermaid
flowchart LR
    subgraph N[Neuronium — the host]
      J[(decision journal<br/>journal/1)]
      G{gate<br/>evals · checklists · security}
    end
    S[Syntropy<br/>Adapter] -- reads --> J
    P[Pygmalion<br/>Simulator] -- reads --> J
    S -- artifact/1 --> G
    P -- artifact/1 --> G
    G -- admitted, with rollback --> N
```

* **Neuronium runs alone.** Syntropy and Pygmalion are optional plug-ins ("perks"): Neuronium never imports
  them, and each of them can be used without Neuronium.
* **One shared format:** the decision journal ([`contracts/`](contracts/)). Every accept, reject, edit, redo,
  approval and rollback is an append-only entry with its reason and the checklist it was judged by.
* **One gate:** whatever a plug-in produces (a few-shot pack, a fine-tuned model, a persona-based ranking) goes
  live only through Neuronium's gate, with a rollback.

[`benchmarks/`](benchmarks/) measures Neuronium's components on public datasets from the literature (multi-hop
retrieval, tool and skill retrieval, injection detection, the learning gate) and pilots the whole loop with a
live model, business work included (Business Bench, τ²-bench); what the numbers show, and what they do not, is in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md).

**Your own agent in Telegram, on your own computer** (Linux or macOS with Python 3.10 or later; any system
with Docker):

```bash
curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
```

It installs Neuronium and asks a few questions: a model (a service by its key, or a free one on your computer),
web search, voice messages and your bot's token from @BotFather. Then you give it tasks from Telegram, by text,
voice or files. The details are in [Your agent in Telegram](neuronium/README.md#your-agent-in-telegram).

**AI employees for your company, in Telegram and Slack.** Create employees, each with a job, a model, tools and a memory
of its own; let colleagues in by a code, with roles, limits and approvals; plug in your own open model, such as Qwen,
and tune it with Syntropy on the work people accepted; every person gets answers in the form they like. Five minutes to
the first one: [AI employees for your company](neuronium/README.md#ai-employees-for-your-company-in-telegram-and-slack).

Start with [neuronium/README.md](neuronium/README.md). The working contract for the whole family is
[AGENTS.md](AGENTS.md). Licensed under Apache-2.0.
