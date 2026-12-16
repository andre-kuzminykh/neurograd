"""Syntropy — learning from people's corrections.

Syntropy reads the decision journal (``neurograd.journal/1``: every accept, reject and edit a person made about
a result) and turns it into something a model can use:

* with a model behind an API, a few-shot pack (``FewShotCompiler``): corrections and well-rated answers become
  worked examples, added to the requests they resemble;
* in a closed perimeter, training data (``syntropy.datasets``): supervised examples, preference pairs and
  binary good/bad examples, for your own fine-tuning stack. Syntropy does not train models itself.

It also trains the **Work Models** that serve the calls of Neuronium's Work Graphs: cortex (thinks: plans,
re-plans, repairs) and reflex (carries out: steps, tool calls, and the decisions inside a graph, which are steps
without an action). The host's critic, which checks the work, stays the host's own. From metrics
(``syntropy.needs``) it plans where each model falls short; it makes synthetic tasks there and keeps only answers a
deterministic verifier passes (``syntropy.synth``, ``syntropy.verify``); it mixes them with people's data under a
minimum real share (``syntropy.real``, ``syntropy.build``); it writes and runs training recipes — SFT, DPO, KTO,
GRPO on LoRA or QLoRA, served quantized (``syntropy.recipes``, ``syntropy.train``, the ``train`` extra) — and
measures the result on people's held-out examples (``syntropy.evaluate``).

It is a plug-in for Neuronium (an Adapter: ``compile`` → an ``artifact/1`` manifest, ``apply`` → an adapted
request) and works without it. It imports no other framework; the contracts it reads are copied into
``syntropy/contracts``. By default it learns only from people's own decisions, never from simulated ones; a
synthetic task may train a model, a synthetic judgement may not.
"""
from ._version import __version__
from .contracts import ARTIFACT, JOURNAL, validate
from .datasets import binary_feedback, export, preference_pairs, sft_examples, write_jsonl
from .fewshot import FewShotCompiler, is_worker, render, select
from .journal import check, digest, effective, learnable, load, origins_allowed, wanted_answer, with_origin
from .roles import ROLES, WORK_MODELS, work_model
from .synth import Family, OpenAICompatTeacher, ScriptedTeacher, synthesize

__all__ = [
    "__version__", "ARTIFACT", "JOURNAL", "validate",
    "FewShotCompiler", "is_worker", "select", "render",
    "load", "check", "effective", "with_origin", "origins_allowed", "learnable", "wanted_answer", "digest",
    "sft_examples", "preference_pairs", "binary_feedback", "write_jsonl", "export",
    "ROLES", "WORK_MODELS", "work_model", "Family", "OpenAICompatTeacher", "ScriptedTeacher", "synthesize",
]
