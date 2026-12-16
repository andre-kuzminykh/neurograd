"""Three task families on one business process, refunds for a shop's orders: two for reflex, one for cortex.

They show the shape a family takes, and the suite uses them. The policy is a toy, written once as code: a
refund is allowed within 30 days of delivery for a delivered order; a damaged item is refunded in full, any
other reason less a 10% restocking fee, rounded half up to cents. Every task drawn from a family knows its right
result from that code; no model decides it.

* ``refund_decision`` (reflex, a decision) — allow or hold a refund: a label from a closed set, by the rule; a
  step without an action, like the branch a graph takes.
* ``refund_call`` (reflex, an action) — the refund tool called with the order and the amount the rule gives.
* ``refund_amount`` (cortex) — the amount worked out step by step; the verifier reads the last figure.

Use them as a template for your own processes:

    python -m syntropy synth --plan plan.json --families examples/business_families.py:FAMILIES -o synth.json
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from syntropy.synth import Family

POLICY = ("Refund policy: a refund is allowed only for a delivered order, within 30 days of delivery. "
          "A damaged item is refunded in full; any other reason is refunded less a 10% restocking fee, "
          "rounded half up to cents.")
REASONS = ("damaged", "changed my mind", "wrong size", "arrived late")
DAYS = (1, 5, 12, 29, 30, 31, 45, 90)
PRICES = (19.99, 49.5, 129.0, 249.99, 1130.85)
STATUSES = ("delivered", "delivered", "delivered", "in transit", "cancelled")


def allowed(s: dict) -> bool:
    return s["status"] == "delivered" and s["days"] <= 30


def amount(s: dict) -> float:
    """Rounded half up, as people round money: 1130.85 less 10% is 1017.77 (a float's round() says 1017.76)."""
    price = Decimal(str(s["price"]))
    due = price if s["reason"] == "damaged" else price * Decimal("0.9")
    return float(due.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


REFUND_TOOL = {"type": "function", "function": {
    "name": "refund", "description": "Refund an order to its original payment method.",
    "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "amount": {"type": "number"}},
                   "required": ["order", "amount"]}}}
HOLD_TOOL = {"type": "function", "function": {
    "name": "hold", "description": "Hold the request for a person, with the reason.",
    "parameters": {"type": "object", "properties": {"order": {"type": "string"}, "reason": {"type": "string"}},
                   "required": ["order", "reason"]}}}

CASE = ("Order {order}: {status}, delivered {days} day(s) ago, price {price}. "
        "The customer asks for a refund, reason: {reason}.")

FAMILIES = [
    Family(
        id="refund_decision", role="reflex", task_type="refunds.decide",
        system=POLICY + " Answer with one word on the first line, allow or hold, then one line why.",
        template=CASE + " Allow or hold?",
        slots={"order": ("A17", "B204", "C9", "D311"), "status": STATUSES, "days": DAYS, "price": PRICES,
               "reason": REASONS},
        verify=lambda s: {"kind": "choice", "options": ["allow", "hold"],
                          "expect": "allow" if allowed(s) else "hold"},
        reference=lambda s: ("allow\nDelivered within 30 days." if allowed(s) else
                             "hold\n" + ("Not delivered." if s["status"] != "delivered" else "Past 30 days."))),
    Family(
        id="refund_call", role="reflex", task_type="refunds.execute",
        system=POLICY + " Act with the tools: refund what the policy allows, hold anything else.",
        template=CASE, tools=[REFUND_TOOL, HOLD_TOOL],
        slots={"order": ("A17", "B204", "C9", "D311"), "status": STATUSES, "days": DAYS, "price": PRICES,
               "reason": REASONS},
        verify=lambda s: {"kind": "tool_calls", "expect": (
            [{"name": "refund", "arguments": {"order": s["order"], "amount": amount(s)}}] if allowed(s) else
            [{"name": "hold", "arguments": {"order": s["order"]}}])}),
    Family(
        id="refund_amount", role="cortex", task_type="refunds.compute",
        system=POLICY + " Work it out step by step, then give the refund as the last number.",
        template="A delivered order cost {price}, delivered {days} day(s) ago; reason: {reason}. "
                 "How much is refunded?",
        slots={"price": PRICES, "days": (1, 5, 12, 29, 30), "reason": REASONS},
        verify=lambda s: {"kind": "numeric", "expect": amount(s), "tol": 0.005}),
]
