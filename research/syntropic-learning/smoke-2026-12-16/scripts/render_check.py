"""Render records of both roles (decisions and actions for reflex) with the real Qwen3.5 tokenizer; show the split and count failures."""
from pathlib import Path
SYNTROPY = Path(__file__).resolve().parents[4] / "syntropy"  # the repository's syntropy/ folder
import random, sys
sys.path.insert(0, str(SYNTROPY / "src")); sys.path.insert(0, str(SYNTROPY / "examples"))
from transformers import AutoTokenizer
from syntropy import train, recipes
from business_families import FAMILIES, amount, allowed

tok = AutoTokenizer.from_pretrained(sys.argv[1])  # the model folder, e.g. models/qwen3.5-0.8b
rng = random.Random(0)
fam = {f.id: f for f in FAMILIES}
recs = []
for _ in range(20):
    s = fam["refund_decision"].draw(rng); inst = fam["refund_decision"].instance(s)
    recs.append(("reflex", "sft", {"messages": inst["messages"] + [{"role": "assistant", "content": "allow\nok"}]}))
    s = fam["refund_call"].draw(rng); inst = fam["refund_call"].instance(s)
    call = {"name": "refund", "arguments": {"order": s["order"], "amount": amount(s)}} if allowed(s) else \
           {"name": "hold", "arguments": {"order": s["order"], "reason": "policy"}}
    recs.append(("reflex", "sft", {"messages": inst["messages"] + [{"role": "assistant", "content": "", "tool_calls": [call]}],
                                   "tools": inst.get("tools")}))
    recs.append(("reflex", "dpo", {"prompt": inst["messages"], "tools": inst.get("tools"),
                                   "chosen": [{"role": "assistant", "content": "", "tool_calls": [call]}],
                                   "rejected": [{"role": "assistant", "content": "I will refund it."}]}))
    recs.append(("reflex", "kto", {"prompt": inst["messages"], "tools": inst.get("tools"), "label": False,
                                   "completion": [{"role": "assistant", "content": "Refunded."}]}))
    recs.append(("reflex", "grpo", {"prompt": inst["messages"], "tools": inst.get("tools"), "verify": inst["verify"]}))
    s = fam["refund_amount"].draw(rng); inst = fam["refund_amount"].instance(s)
    recs.append(("cortex", "sft", {"messages": inst["messages"] + [{"role": "assistant", "content": f"Refund: {amount(s)}",
                                   "reasoning_content": "Delivered within 30 days; compute the fee."}]}))
    recs.append(("cortex", "sft", {"messages": inst["messages"] + [{"role": "assistant", "content": f"Refund: {amount(s)}"}]}))
bad, shown = {}, set()
for role, method, rec in recs:
    tpl = recipes.DEFAULTS[role]["template"]
    out = train.render(tok, rec, method, tpl)
    key = (role, method, "reasoning_content" in str(rec))
    if out is None:
        bad[key] = bad.get(key, 0) + 1
        continue
    if key not in shown:
        shown.add(key)
        print(f"==== {key} template={tpl}")
        print("PROMPT tail:", repr(out["prompt"][-160:]))
        for k in ("completion", "chosen", "rejected", "verify"):
            if k in out: print(k.upper() + ":", repr(out[k][:400]))
print("records:", len(recs), "failed splits:", bad or "none")
