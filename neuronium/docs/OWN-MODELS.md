# An employee on your own open model

An AI employee can work on an open model that runs on your own computer. That model can be tuned on the work your
people accepted from this employee. This page goes the whole way, with Qwen as the example: from a model file to an
employee on a model of its own, and back again if it disappoints.

```mermaid
flowchart LR
    people([your people]) -->|👍, 👎 and<br/>the right answer| emp[employee on<br/>an open model]
    emp -->|export| files[(journal.jsonl<br/>trajectories.jsonl)]
    files -->|Syntropy:<br/>build, train| new[the same model<br/>and what it learned]
    new -->|served beside<br/>the old one| cmp{is it worse on<br/>the employee's<br/>own cases?}
    emp -->|answers kept back,<br/>your own cases| cmp
    cmp -->|no| switch[the employee<br/>works on it]
    cmp -->|yes| stay[it stays<br/>on the old one]
    switch -.->|rollback| emp
```

Two programs do this. **Neuronium** runs the employee, keeps what people say of its answers, compares two models and
switches. [**Syntropy**](../../syntropy/README.md) makes training data of it and trains. Neither imports the other:
files join them, so any other trainer that reads these files will do.

What is on this page: [before you tune](#before-you-tune) · [what you need](#what-you-need) ·
[1. run a model](#1-run-an-open-model) · [2. give it to an employee](#2-give-it-to-an-employee) ·
[3. let people judge](#3-let-people-judge) · [4. export](#4-export-the-work) · [5. train](#5-train) ·
[6. serve](#6-serve-the-tuned-model) · [7. compare](#7-compare) · [8. switch, and back](#8-switch-and-back) ·
[what we saw](#what-we-saw) · [what was not tried](#what-was-not-tried).

## Before you tune

Tuning is the last thing to try, not the first. In this order:

1. **Say it better.** Put the form of the answer and the rules into the employee's instructions.
2. **Correct it.** 👎 with the right answer works at once: when the same person asks something alike, the employee is
   shown what was wanted. In our trial this alone took an untuned Qwen3-0.6B from 7 letters out of 30 in the right queue
   to 59 of the next 60, which were worded like those it had been corrected on.
3. **Take a bigger open model**, if your computer can run it.
4. **Then tune**, when the work is narrow and comes again and again: sorting, filling in fields, short answers of one
   form.

Tuning teaches a way of working. It is a poor way to teach facts: prices and rules change, so give them to the
employee as documents or records ([`reads`](COMPANY.md#an-employee)).

## What you need

| For | You need |
|---|---|
| running a model | llama.cpp, Ollama, vLLM, LM Studio, or another server that speaks the OpenAI chat API. Qwen3-0.6B at 8 bits is a file of 0.6 GB and answers on a laptop's CPU |
| training it | Python 3.10 or newer and Syntropy's trainer (with PyTorch and the rest, 6 GB on disk). Qwen3-0.6B took a CPU and about 4 GB of memory. Anything much bigger wants a GPU |
| something to learn from | answers that people judged. We used 90; a few hundred real ones are better. [Invented ones](#3-let-people-judge) are here to try the path today |

The commands below are run in an empty folder beside a checkout of this repository:

```bash
git clone https://github.com/andre-kuzminykh/neurograd
python3 -m venv venv && . venv/bin/activate && pip install ./neurograd/neuronium
mkdir mail && cd mail
neuronium init
```

## 1. Run an open model

With llama.cpp ([how to install it](https://github.com/ggml-org/llama.cpp#quick-start)):

```bash
curl -LO https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
llama-server -m Qwen3-0.6B-Q8_0.gguf --alias qwen --port 8080 -c 16384 -np 1 --jinja --reasoning off
```

It goes on running, so do the rest in another terminal. `--reasoning off` matters: Qwen3 thinks aloud before it
answers unless told not to. For short work that is slow, and in step 5 the model is trained without it.

The same with other servers. Their commands come from their own documentation and were **not run** for this page:

| Server | Start it | Its entry in step 2 |
|---|---|---|
| Ollama | `ollama run hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0` | `"provider": "ollama", "name": "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0", "reasoning_effort": "none"` |
| vLLM | `vllm serve Qwen/Qwen3-0.6B --default-chat-template-kwargs '{"enable_thinking": false}' --enable-auto-tool-choice --tool-call-parser hermes` | `"provider": "vllm", "name": "Qwen/Qwen3-0.6B"` |

`ollama`, `vllm`, `llamacpp` and `lmstudio` know the usual address of their server on this computer; for another one add
`"base_url": "http://gpu-box:8000/v1"`. A server that asks for a key: `"api_key_env": "NAME"`, the *name* of the
environment variable that holds it.

## 2. Give it to an employee

```bash
neuronium config set models.qwen '{"provider": "llamacpp", "name": "qwen",
    "harness": {"engine": "loop", "verify": false, "ask_person": false, "max_depth": 0}}'
neuronium employee add Inbox --does "sorts customers' letters" --model qwen --tools "" --mode read-only \
    --instructions @../neurograd/neuronium/examples/letters.txt
neuronium employee run inbox "I have lost my password and the letter to change it never came. I cannot work."
```

`models` is the list of models your employees may work on; the workspace's own model stays what it was. An entry may say
how work is done on it. These five settings spare a very small model what it is bad at, and a big one does not need
them:

| `harness` | What it does |
|---|---|
| `"engine": "loop"` | it goes straight to work, without planning first |
| `"verify": false` | it does not check its own answers. Better: `"roles": {"critic": {…}}` in the same entry lets another model check them |
| `"ask_person": false` | it does not ask back |
| `"steps": false` | it is not offered the list of steps |
| `"max_depth": 0` | it does not split the task among helpers |

An employee without tools (`--tools ""`) is told nothing of tools, which makes its instructions a tenth as long.

## 3. Let people judge

Every verdict on an answer is kept with the work it is about:

| Where | The answer is right | It should have been another |
|---|---|---|
| Telegram, Slack | 👍 | 👎, then **✍️ Give the right answer** |
| terminal | `neuronium employee rate RUN +` | `neuronium employee rate RUN - --fix "…"` |
| HTTP API | `POST /v1/employees/{id}/runs/{run}/feedback` with `{"rating": "+"}` | with `{"rating": "-", "correction": "…"}` |

The right answer teaches the most: training sees what was wanted in place of what was said. A 👎 with a remark teaches
little here.

**To try the path today**, a script plays the person. It gives the employee ninety invented letters, says of each answer
whether it is right, and gives the right one where it is not:

```bash
python ../neurograd/neuronium/examples/letters.py work 90
```

## 4. Export the work

```bash
neuronium employee export inbox out/inbox
```

```
72 accepted answer(s) and 72 verdict(s) of inbox → out/inbox
  18 accepted question(s) stay here, to compare the trained model on (--hold-out 0 gives them too)
```

Into the folder go `journal.jsonl` (what people said), `trajectories.jsonl` (the work itself: every call of the model
with its instructions and its answer) and `about.json` (what is in them). One employee's work goes out, and nobody
else's.

* **A fifth of the questions stays here** (`--hold-out 0.2`), with what was said of them. A model remembers what it was
  trained on, so only what it never saw can tell whether it became better. Neuronium remembers what went out, and never
  compares on it.
* **What is always taken out:** secrets, how each person likes their answers, and where on your computer the workspace
  is.
* **Personal data is your choice.** `--personal mask` (when you say nothing) writes `[email]`, `[phone]`, `[card]`,
  `[account]`, and `[person]` for the names of the people your company knows. `skip` leaves such work out, `keep` leaves
  it as it is. A customer's name in a letter is **not** found: read the files before you give them to anybody.

Exporting needs the right `export`, which owners and admins have; each export is a line in the record of access.

## 5. Train

The trainer is big, so give it an environment of its own:

```bash
python3 -m venv ../venv-train && . ../venv-train/bin/activate
pip install '../neurograd/syntropy[train]' sentencepiece

syntropy build --role reflex --journal out/inbox/journal.jsonl --trajectories out/inbox/trajectories.jsonl -o data/inbox
syntropy recipe --role reflex --method sft --data data/inbox --base Qwen/Qwen3-0.6B --rank 8 --serve gguf-q8_0 \
    --set '{"epochs": 4, "lr": 2e-4, "grad_accum": 4, "max_length": 2048}' --out runs/inbox -o runs/inbox/recipe.json
syntropy train runs/inbox/recipe.json
```

* **`build`** turns the work into examples. Where a person gave the right answer, it stands in place of the wrong one.
  `data.json` counts them. (`reflex` is Syntropy's name for a model that carries work out; `cortex` plans.)
* **`recipe`** writes the whole training down in one file: read it, change it, run it again. It is an adapter (LoRA): a
  small file beside the model, which itself stays as it was.
* **A small set needs small steps.** `grad_accum` is how many examples one step of learning takes. The default, 16, is
  for thousands of examples; with 64 it would leave four steps a round. `max_length` is the longest example, in tokens;
  longer ones are left out, and the first line of `train` says how many.
* **`train`** first loads the base (from Hugging Face, or give `--base` a folder), then learns, then merges.

Here `build` said `sft 64, pairs 62, … eval 8`: 64 questions with the answer that was wanted, 62 where a wrong answer
stands beside it (for `--method dpo`), and 8 held out. `train` ends with a line about those: Syntropy scores only what
code can check, a tool call, a label or a number, and says so when there is none. For whole texts, step 7 is the
measure.

## 6. Serve the tuned model

`train` wrote the commands for this recipe into `runs/inbox/serve.sh`: convert, make it small, serve it on port 8081. It
needs a checkout of llama.cpp, built, whose place is in `LLAMA_CPP`:

```bash
export LLAMA_CPP=$HOME/llama.cpp
sh runs/inbox/serve.sh
```

Its last line says `--reasoning off` again: a model is asked the way it was trained. Without it, this one thought aloud
before each answer: 96 to 186 tokens in place of 19.

On a GPU, give the recipe `--serve bf16`: `serve.sh` then starts vLLM with the base and the adapter side by side. Add
the adapters of other employees to its `--lora-modules name=folder`, and ten employees with a model each need one server
(not run here). For Ollama, write a `Modelfile` with the line `FROM ./runs/inbox/model-q8_0.gguf` and run `ollama create
qwen-inbox -f Modelfile` (from its documentation, not run here); see that it uses Qwen's own chat template, for the
model was trained with it.

## 7. Compare

```bash
neuronium config set models.qwen-inbox '{"provider": "llamacpp", "name": "reflex", "base_url": "http://localhost:8081/v1",
    "harness": {"engine": "loop", "verify": false, "ask_person": false, "max_depth": 0}}'
mkdir -p .neuronium/staff/inbox/evals
python ../neurograd/neuronium/examples/letters.py cases 40 > .neuronium/staff/inbox/evals/letters.jsonl
neuronium employee compare inbox --model qwen-inbox
```

```
qwen: 0.37   qwen-inbox: 0.82   (58 of 58 cases judged; better on 37, worse on 0)
  answers people accepted: 1.00 → 1.00 on 18, judged by the words they share with the accepted ones: there is no model here to judge them
  cases of your own: 0.08 → 0.74 on 40, judged by their checks
not worse: 0.37 → 0.82 on 58 cases, better on 37, worse on 0
```

Both models get the same tasks under the same instructions, and nothing they do counts: an action is only described, and
the answers are forgotten afterwards. The tasks are

* **the answers people accepted that never went out** (the newest 20, `--limit`). They are judged by the workspace's
  model for judging (`roles.critic`), never by the employee's own. Without such a model they are judged by the words
  they share with the accepted answer, which is rough;
* **your own cases**, a file of them in the employee's `evals` folder. A line is a task and what the answer must hold:
  `{"id": "1", "task": "…", "checks": [{"type": "contains", "value": "billing"}]}`. Checks: `contains`, `not_contains`,
  `regex`, `equals`, `json_field`, `min_len`, `max_len`, `similar`, `judge`. Where code can tell right from wrong, this
  is the best measure there is.

The verdict is **not worse**, **worse**, or **too few** (fewer than five cases that could be judged). "Not worse" is
said of these cases and of no others.

## 8. Switch, and back

```bash
neuronium employee model inbox qwen-inbox
neuronium employee rollback inbox
```

```
inbox works on qwen-inbox now (it was qwen): 0.37 → 0.82 on 58 cases, better on 37, worse on 0
  back again: `neuronium employee rollback inbox`
inbox works on qwen now (it was qwen-inbox): taken back
```

* **The switch wants a comparison** of these two models that said "not worse". A person with the right `employees` may
  force it and must say why: `--force --reason "…"`. Forced or not, it is written in the employee's journal.
* **Another model under the same name is another model:** change its entry in the config, and compare anew.
* **`rollback`** puts the employee back on the model it had before. Both servers must run for that, so do not stop the
  old one on the first day.

Over the API: `POST /v1/employees/{id}/export`, `/compare`, `/model` and `/rollback` ([API.md](API.md#the-company)).

## What we saw

One run, on 25 December 2026, on 4 CPU cores without a GPU. The commands of the eight steps were run in this order, with
two differences: llama.cpp was built from the copy in the source package of `llama-cpp-python` 0.3.38, and the training
ran to its end once, on an earlier export of the same ninety letters. The letters are invented, from 30 wordings for the
work and 10 others for the cases, and a script played the person. Both models got the same instructions and the same
corrected letters from the employee's memory.

| | Qwen3-0.6B | tuned |
|---|---|---|
| **40 letters in wordings it never saw** | | |
| three lines in the right order and nothing else | 2 | 40 |
| the right urgency | 18 | 30 |
| the right queue | 18 | 22 |
| all of it right | 0 | 17 |
| **18 letters kept back**, worded like those it was trained on | | |
| all of it right | 0 | 18 |

* **It learned the form completely, and the judgement in part.** 64 examples were enough to answer in three exact lines.
  They were too few to learn what "billing" means in words it had not met: 22 queues out of 40 are little more than the
  18 before. For that it takes more letters, and more different ones, or a bigger model.
* **Words in common are a rough judge.** On the 18 kept-back letters both models got full marks from it, though the
  untuned one never kept to the form. Write cases of your own wherever an answer can be checked. They are cleaner, too:
  an employee is shown earlier letters like the one it has, so a letter that was kept back may have stood, with its
  answer, in the instructions of another one that went out.
* **How long it took.** An answer: about 1.5 seconds on either model. The ninety letters: 3 minutes. The comparison: 2.5
  minutes on a quiet computer, and 17 while another program used the same cores, so leave llama.cpp alone when you
  measure. The training, 68 steps: 87 minutes, not on a quiet one.
* **Memory.** The training took 4 GB. Each server took 3 GB with room for 16,384 tokens (`-c`); without `-c` it makes
  room for all the model can take, 5 GB. Add `-c 16384` to the last line of `serve.sh` if that is too much.

## What was not tried

* **A GPU, and anything bigger than 0.6 billion parameters**, in this path. Neuronium by itself was tried with
  Qwen3-1.7B and 4B on a CPU, and Syntropy's trainer with Qwen3.5-0.8B on a CPU.
* **vLLM and Ollama:** their commands here come from their documentation. Nor were several adapters on one server tried.
* **`--method dpo`** on the pairs, and `qlora`.
* **An employee with tools.** Its tool calls go into the export and into the training data like its answers do, but the
  whole path was walked with one that only writes.
* **Real people.** What a few hundred judged letters of a real inbox give, we do not know.
* **A model that judges.** This workspace had none, so `compare` went by checks and by words in common.
* PyTorch came with its libraries for a GPU, which a CPU does not need: its smaller build for a CPU is on a server that
  this computer could not reach.
