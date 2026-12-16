"""Held-out probe sets for each role, drawn from the example families with their own seed, as eval rows
({messages: prompt + the reference/expected answer, verify, tools}). The probe draws are written out so training
draws can be checked against them. Rule-labelled synthetic cases, not people's data."""
from pathlib import Path
SYNTROPY = Path(__file__).resolve().parents[4] / "syntropy"  # the repository's syntropy/ folder
import json, random, sys
sys.path.insert(0, str(SYNTROPY / "src")); sys.path.insert(0, str(SYNTROPY / "examples"))
from business_families import FAMILIES

n = {"refund_decision": 60, "refund_call": 30, "refund_amount": 20}
for f in FAMILIES:
    rng, seen, rows = random.Random(f"heldout:{f.id}"), set(), []
    while len(rows) < n[f.id]:
        s = f.draw(rng)
        inst = f.instance(s)
        if inst["id"] in seen:
            continue
        seen.add(inst["id"])
        rows.append({"id": inst["id"], "messages": inst["messages"] + [{"role": "assistant", "content": ""}],
                     "verify": inst["verify"], **({"tools": inst["tools"]} if inst.get("tools") else {})})
    with open(f"heldout_{f.id}.jsonl", "w") as fh:  # by family: two families now share the role reflex
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    exp = [r["verify"].get("expect") for r in rows]
    print(f.id, f.role, len(rows), "e.g. expect", exp[0])
