"""The shipped example families, with a right tool call by construction added to refund_call (for this test)."""
from pathlib import Path
SYNTROPY = Path(__file__).resolve().parents[4] / "syntropy"  # the repository's syntropy/ folder
import dataclasses, sys
sys.path.insert(0, str(SYNTROPY / "examples"))
from business_families import FAMILIES as SHIPPED, allowed, amount


def call(s):
    c = ({"name": "refund", "arguments": {"order": s["order"], "amount": amount(s)}} if allowed(s) else
         {"name": "hold", "arguments": {"order": s["order"],
                                        "reason": "not delivered" if s["status"] != "delivered" else "past 30 days"}})
    return {"content": "", "tool_calls": [c]}


FAMILIES = [dataclasses.replace(f, reference=call) if f.id == "refund_call" else f for f in SHIPPED]
