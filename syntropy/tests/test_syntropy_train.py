"""The trainer end to end, on a tiny random model on a CPU: every method, the adapter, the merge, the report.

Skipped when the ``train`` extra is not installed (CI installs only ``dev``). It proves the plumbing — rendering
with a chat template, the four TRL trainers, the verifier as GRPO's reward, the held-out comparison, the merge —
not that a model learns anything: a random two-layer model with a byte-level vocabulary trained for two steps
learns nothing, and the test asks nothing of its answers. Nothing is downloaded: the model and its tokenizer are
built in the test's folder."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("datasets")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from business_families import FAMILIES  # noqa: E402
from syntropy import build, needs, recipes, synth, train  # noqa: E402
from syntropy.artifacts import manifest  # noqa: E402
from syntropy.contracts import ARTIFACT, validate  # noqa: E402

# A ChatML template shaped like the Qwen family's: tools in the system turn, reasoning in a think block that the
# last assistant turn always carries, tool calls as JSON in tool_call blocks, and a reasoning switch.
TEMPLATE = (
    "{%- if tools %}<|im_start|>system\n{% if messages[0].role == 'system' %}{{ messages[0].content }}\n{% endif %}"
    "# Tools\n<tools>{% for t in tools %}\n{{ t | tojson }}{% endfor %}\n</tools><|im_end|>\n"
    "{%- elif messages[0].role == 'system' %}<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n{%- endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'assistant' %}<|im_start|>assistant\n"
    "{%- if loop.last or m.reasoning_content %}<think>\n{{ m.reasoning_content or '' }}\n</think>\n\n{%- endif %}"
    "{{ m.content }}{% for c in (m.tool_calls or []) %}<tool_call>\n"
    "{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments | tojson }}}\n</tool_call>"
    "{% endfor %}<|im_end|>\n"
    "{%- elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
    "{%- elif m.role != 'system' %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}"
    "{%- endif %}")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A two-layer random model with a byte-level tokenizer and the template above, saved like a hub model."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config

    folder = tmp_path_factory.mktemp("tiny")
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["refund order allow hold delivered days price reason damaged", "{\"name\": \"refund\"}"] * 5
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=320, special_tokens=specials,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   bos_token=None, unk_token=None)
    fast.chat_template = TEMPLATE
    fast.save_pretrained(folder)
    config = Qwen2Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id, tie_word_embeddings=True)
    import torch

    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Each Work Model's files from the example families, with a teacher that is right half the time."""
    root = tmp_path_factory.mktemp("data")
    plan = needs.plan([needs.metric("reflex", "refunds.decide", 2, 20), needs.metric("reflex", "refunds.execute", 2, 20),
                       needs.metric("cortex", "refunds.compute", 2, 20)], budget=24)

    def answer(messages: list[dict], i: int) -> object:
        task = messages[-1]["content"]
        if "Allow or hold?" in task:
            return "allow\nwithin the policy" if i % 2 else "hold\nnot within the policy"
        if "How much" in task:
            return {"content": "The refund is 19.99", "reasoning_content": "the price, less nothing"}
        order = task.split(":")[0].split()[-1]
        return {"content": "", "tool_calls": [{"name": "hold" if i % 2 else "refund",
                                               "arguments": {"order": order, "amount": 19.99, "reason": "policy"}}]}

    s = synth.synthesize(plan, FAMILIES, teacher=synth.ScriptedTeacher(answer), samples=2, seed=1)
    people = [{"role": "reflex", "messages": [{"role": "user", "content": f"Order Z{i}: allow or hold?"},
                                                {"role": "assistant", "content": ("allow\ndelivered last week" if i % 3
                                                                                  else "hold\nnot delivered")}],
               "source": {"entry": f"jr_{i}"}} for i in range(12)]
    out = {}
    for role in ("reflex", "cortex"):
        build.build(role, root / role, real=people, synthesis=s, min_real=0.0, eval_share=0.5)
        out[role] = root / role
    return out


def _recipe(tiny: Path, data: Path, out: Path, role: str, method: str, **kw: object) -> dict:
    return recipes.recipe(role, method, data=data, out=out, base=str(tiny),
                          adapter={"kind": "lora", "r": 4, "alpha": 8, "target_modules": "all-linear"},
                          batch=2, grad_accum=1, max_steps=2, max_length=2048, max_completion=8, eval_limit=4,
                          bf16=False, **kw)


def test_sft_trains_an_adapter_merges_it_and_reports(tiny: Path, data: dict[str, Path], tmp_path: Path) -> None:
    r = _recipe(tiny, data["reflex"], tmp_path / "reflex-sft-gguf", "reflex", "sft",
                serve={"engine": "llama.cpp", "quantization": "gguf-q4_k_m", "merge": True})  # a small reflex
    report = train.run(r, log=lambda _: None)
    out = Path(r["out"])
    assert (out / "adapter" / "adapter_config.json").exists() and (out / "merged" / "config.json").exists()
    assert report["steps"] == 2 and report["examples"] > 0 and report["skipped_by_template"] == 0
    assert report["loss"]["first"] is not None
    assert report["eval"]["pairs"] > 0 and report["eval"]["verdict"]  # base and trained, pair by pair
    assert json.loads((out / "train.json").read_text())["data"]["train"]["sha256"]
    assert "llama-quantize" in (out / "serve.sh").read_text()
    m = manifest(report, data=json.loads((data["reflex"] / "data.json").read_text()))
    assert validate(m, ARTIFACT) == [] and m["kind"] == "model"
    assert "answer" in m["applies_to"]["purposes"] and "guard" not in m["applies_to"]["purposes"]


def test_reflex_sft_learns_tool_calls_rendered_by_the_template(tiny: Path, data: dict[str, Path],
                                                                tmp_path: Path) -> None:
    r = _recipe(tiny, data["reflex"], tmp_path / "reflex-sft", "reflex", "sft", evaluate=False)
    report = train.run(r, log=lambda _: None)
    assert report["examples"] > 0 and report["merged"] is None  # reflex is served as an adapter beside its base
    assert "--enable-lora" in (Path(r["out"]) / "serve.sh").read_text()


@pytest.mark.parametrize("method", ["dpo", "kto"])
def test_preferences_and_binary_feedback(tiny: Path, data: dict[str, Path], tmp_path: Path, method: str) -> None:
    r = _recipe(tiny, data["reflex"], tmp_path / f"reflex-{method}", "reflex", method, evaluate=False)
    report = train.run(r, log=lambda _: None)
    assert report["steps"] == 2 and report["examples"] > 0
    if method == "kto":
        w = report["method_options"]
        assert w["desirable_weight"] >= 1.0 and w["undesirable_weight"] >= 1.0


def test_grpo_rewards_with_the_verifier(tiny: Path, data: dict[str, Path], tmp_path: Path) -> None:
    r = _recipe(tiny, data["cortex"], tmp_path / "cortex-grpo", "cortex", "grpo", generations=2, evaluate=False)
    report = train.run(r, log=lambda _: None)
    assert report["steps"] >= 1 and report["reward"]["first"] is not None  # a random model earns 0, but is scored


def test_continuing_from_an_adapter(tiny: Path, data: dict[str, Path], tmp_path: Path) -> None:
    first = train.run(_recipe(tiny, data["reflex"], tmp_path / "a", "reflex", "sft", evaluate=False),
                      log=lambda _: None)
    then = _recipe(tiny, data["reflex"], tmp_path / "b", "reflex", "kto", evaluate=False, start=None)
    then["start"] = first["adapter"]
    assert train.run(then, log=lambda _: None)["steps"] == 2
