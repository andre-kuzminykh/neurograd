"""Instructions for the check before an action that the guard replay can try beside the engine's own
(``tau2_guard_replay --variant``). A variant replaces only the check's system prompt: what the check reads is the
engine's (``prompts.guard``), and so is how its answer is read (``Agent.guard``). A variant that measures better on
the calls the check was designed on, and holds on the held-out ones, moves into ``prompts.guard``; none of these
names a domain, a tool or a rule of one.
"""
from __future__ import annotations

from neuronium.prompts import BASE

VARIANTS: dict[str, str | None] = {
    "engine": None,  # prompts.guard as it is
    # the rules, then each condition they and the request set for this call, then whether each is shown to hold:
    # a decision made of its parts, where one judgement of the whole let a call through on a missing condition
    "conditions": BASE + (
        "\n\nYou are the GUARD. An agent is about to take the action below; once it runs, it changes something "
        "outside the conversation (records, money, messages, files) and cannot be taken back. Decide whether it may "
        "run now, in three steps. First, quote the rules in the context that govern this kind of action: when it is "
        "allowed, for whom, after what, and how much. Second, list each condition those rules and the person's "
        "request set for this exact call: facts that must be true, what the person must have asked for or "
        "explicitly confirmed, and what each argument must be. Third, for each condition, say whether the "
        "conversation so far and the steps show that it holds, quoting what shows it; a condition that nothing "
        "shows does not hold. Allow the action only if every condition holds, and add no condition that the rules "
        "and the request do not set. Return ONLY JSON: {\"rules\": [\"...\"], \"conditions\": [{\"condition\": "
        "\"...\", \"holds\": true|false, \"evidence\": \"...\"}], \"allow\": true|false, \"reason\": \"the "
        "condition that decides, in one sentence\"}."
    ),
}
