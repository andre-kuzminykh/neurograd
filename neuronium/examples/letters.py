"""Invented letters of a software company's customers, each with its right answer: to try an employee on a model of your
own from the first letter to the switch (docs/OWN-MODELS.md). Run it in the folder of your workspace.

    python letters.py work 90      gives the employee ninety letters and says of each answer whether it is right,
                                   with the right one where it is not: what a person does with the buttons of a chat
    python letters.py test 40      forty letters in wordings that "work" never uses: counts the right answers, and tells
                                   the employee nothing
    python letters.py cases 40     the same forty as cases with exact checks, for `neuronium employee compare`

``--employee ID`` (inbox), ``--seed N`` (1: another number, other letters). Nobody in the letters is real.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Iterator

FIRMS = ["Acme Logistics", "Birch & Co", "Delta Foods", "Fjord Travel", "Granite Works", "Harbour Clinic", "Ivy School",
         "Kestrel Media"]
NAMES = ["Rowan", "Kim", "Sasha", "Robin", "Alex", "Noor", "Jo", "Mika"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
MONTHS = ["January", "February", "March", "April", "May"]
T, W, N = "today", "this week", "no hurry"
# (the letter, its queue, how urgent it is, what is to be done)
WORK = [
    # billing
    ("INV-{n} was taken from our card twice this morning, {m} EUR each time. Please give one back.",
     "billing", T, "refund the second payment of INV-{n}"),
    ("You charged us {m} EUR for {k} seats, but we have only {j}. The money is gone already.",
     "billing", T, "check the seats and refund the difference"),
    ("Our account was debited {m} EUR although we left you in {mo}. We want it returned.",
     "billing", T, "refund the payment taken after the end"),
    ("Could you send INV-{n} once more, with our new address on it? Our books close on {d}.",
     "billing", W, "send INV-{n} with the new address"),
    ("We would like to pay by bank transfer instead of card from {mo}. What do you need from us?",
     "billing", W, "explain how to change to bank transfer"),
    ("Which VAT number should be on the bill for {mo}? Our accountant is waiting for your reply.",
     "billing", W, "give the VAT number for the bill"),
    ("Just for our files: is INV-{n} the last bill of this year?", "billing", N, "say whether INV-{n} is the last"),
    ("Your bill of {mo} shows the old name of our firm. It is only cosmetic, change it when you can.",
     "billing", N, "correct the firm's name on bills"),
    # access
    ("I have lost my password and the letter to change it never came. I cannot work.",
     "access", T, "send a new link for the password"),
    ("None of our {k} people can sign in since this morning. Everybody is sitting here waiting.",
     "access", T, "find out why nobody can sign in"),
    ("My account says it is locked and I have to finish a report right now.", "access", T, "unlock the account"),
    ("{name} left us. Please close their account before {d}.", "access", W, "close {name}'s account before {d}"),
    ("A colleague starts on {d} and needs an account with the same rights as mine.",
     "access", W, "make an account before {d}"),
    ("Can you tell me which of our users are administrators? I promised my boss an answer.",
     "access", W, "send the list of administrators"),
    ("Is it possible to sign in with a fingerprint? I am only curious.",
     "access", N, "say whether fingerprints can be used"),
    ("There are {j} old users in our list who left years ago. They do no harm, but could be cleared up some day.",
     "access", N, "remove the {j} old users"),
    # product
    ("Since the update the programme closes itself whenever I open an order. We cannot ship anything.",
     "product", T, "find why opening an order closes it"),
    ("All our reports are empty today and the whole team has stopped working.",
     "product", T, "find why the reports are empty"),
    ("The export to a table drops the last column. We need it for a meeting on {d}.",
     "product", W, "repair the last column of the export"),
    ("How do I print {k} labels at once? The parcels go out on {d}.", "product", W, "explain how to print many labels"),
    ("The totals on the screen and in the file differ by {j} cents. Please let us know what is right.",
     "product", W, "explain the difference in the totals"),
    ("The button for the calendar is a bit out of place on my phone. It still works.",
     "product", N, "correct the calendar button on phones"),
    ("It would be nice to have a dark background one day.", "product", N, "note the wish for a dark background"),
    ("A small spelling mistake: the menu says 'Oders'. Nothing urgent.",
     "product", N, "correct the spelling in the menu"),
    # sales
    ("How much would {k} more seats cost? We decide on {d}.", "sales", W, "send a price for {k} more seats"),
    ("Our contract ends in {mo}. Please send us an offer for another two years.",
     "sales", W, "send an offer for two years"),
    ("We compare you with two others and need your prices for {k} people by {d}.",
     "sales", W, "send prices for {k} people by {d}"),
    ("Do you give schools a discount? No rush, we plan for next year.",
     "sales", N, "say whether schools get a discount"),
    ("Please put us on the list for news about your bigger plan. We may want it some day.",
     "sales", N, "add them to the news list"),
    ("What is the difference between the small and the big plan? I am just looking around.",
     "sales", N, "explain how the two plans differ"),
]
UNSEEN = [
    ("There is a payment of {m} EUR to you on our statement that nobody here ordered. We want the money back.",
     "billing", T, "refund the payment nobody ordered"),
    ("We still have no receipt for {mo} and the auditor comes on {d}.", "billing", W, "send the receipt for {mo}"),
    ("Do your bills come by post as well? It does not matter much, I only wonder.",
     "billing", N, "say whether bills come by post"),
    ("The code you text me does not arrive, so I am shut out and customers are waiting at the desk.",
     "access", T, "find why the code does not arrive"),
    ("Please give {name} the right to see the reports, they take over on {d}.",
     "access", W, "let {name} see the reports"),
    ("The search finds nothing at all since noon. We cannot serve anybody.",
     "product", T, "find why the search finds nothing"),
    ("Where can I change the logo on the letters? The mailing goes out on {d}.",
     "product", W, "explain how to change the logo"),
    ("The colours of the chart are rather pale. That is only a matter of taste.",
     "product", N, "note the wish for stronger colours"),
    ("We grow by {k} people and would like to talk about a new contract on {d}.",
     "sales", W, "arrange a talk about a new contract"),
    ("Do you have a plan for clubs? I ask out of interest, nothing is decided.",
     "sales", N, "say whether there is a plan for clubs"),
]


def letters(n: int, seed: int, kind: str) -> Iterator[dict[str, str]]:
    """``n`` letters, the same for the same ``seed``: of the wordings of ``WORK``, or of those of ``UNSEEN``."""
    rng, pool, seen = random.Random(f"{seed}:{kind}"), WORK if kind == "work" else UNSEEN, set()
    while len(seen) < n:
        text, queue, urgency, note = pool[len(seen) % len(pool)]
        slot = {"n": rng.randint(11, 999), "m": rng.randint(4, 95) * 10, "k": rng.randint(6, 60), "j": rng.randint(2, 5),
                "d": rng.choice(DAYS), "mo": rng.choice(MONTHS), "name": rng.choice(NAMES)}
        hello = rng.choice(["Hello, ", "Good morning, ", "Dear team, ", "Hi, ", ""])
        letter = f"{hello}{text.format(**slot)} {rng.choice(NAMES)}, {rng.choice(FIRMS)}"
        if letter not in seen:
            seen.add(letter)
            yield {"letter": letter, "queue": queue, "urgency": urgency, "note": note.format(**slot)}


def right(answer: str, row: dict[str, str]) -> bool:
    """Three lines and nothing else, the first two word for word, the third of ten words at most."""
    lines = [x.strip() for x in answer.strip().splitlines() if x.strip()]
    return (len(lines) == 3 and lines[0] == f"queue: {row['queue']}" and lines[1] == f"urgency: {row['urgency']}"
            and lines[2].startswith("note: ") and len(lines[2].split()) <= 11)


def case(i: int, row: dict[str, str]) -> dict[str, Any]:
    """A letter as a case of an eval suite (docs: `neuronium eval`): a third of a point for each line of the answer."""
    return {"id": f"letter-{i}", "task": row["letter"], "checks": [
        {"type": "regex", "value": rf"\Aqueue: {row['queue']}$"}, {"type": "regex", "value": f"^urgency: {row['urgency']}$"},
        {"type": "regex", "value": r"\A[^\n]+\n[^\n]+\nnote: (?:\S+ ?){1,10}\Z"}]}


def neuronium(*args: str) -> str:
    done = subprocess.run([sys.executable, "-m", "neuronium", *args], capture_output=True, text=True, encoding="utf-8",
                          stdin=subprocess.DEVNULL)
    if done.returncode:
        sys.exit(f"neuronium {' '.join(args[:2])}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def give(employee: str, rows: Iterator[dict[str, str]], *, judge: bool) -> None:
    said: Counter[str] = Counter()
    began, tokens = time.monotonic(), 0
    for row in rows:
        out = json.loads(neuronium("employee", "run", employee, row["letter"], "--json"))
        answer, tokens, good = str(out["output"] or ""), tokens + int(out["usage"]["tokens"]), False
        said["queue"] += f"queue: {row['queue']}" in answer
        said["urgency"] += f"urgency: {row['urgency']}" in answer
        said["right"] += (good := right(answer, row))
        said["letters"] += 1
        if judge:
            neuronium("employee", "rate", out["run_id"], *(["+"] if good else [
                "-", "--fix", f"queue: {row['queue']}\nurgency: {row['urgency']}\nnote: {row['note']}"]))
        print(f"{said['letters']}: {'right' if good else 'wrong'}  {row['letter'][:60]!r} → {answer[:90]!r}", flush=True)
    n = max(1, said["letters"])
    print(f"\n{said['letters']} letters: the right queue in {said['queue']}, the right urgency in {said['urgency']}, all "
          f"right in {said['right']}; {(time.monotonic() - began) / n:.1f} s and {tokens // n} tokens a letter")


def main() -> None:
    p = argparse.ArgumentParser(description="Invented letters to try an employee on a model of your own.")
    p.add_argument("what", choices=("work", "test", "cases"))
    p.add_argument("n", type=int)
    p.add_argument("--employee", default="inbox")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rows = letters(a.n, a.seed, "work" if a.what == "work" else "unseen")
    if a.what == "cases":
        for i, row in enumerate(rows, 1):
            print(json.dumps(case(i, row), ensure_ascii=False))
    else:
        give(a.employee, rows, judge=a.what == "work")


if __name__ == "__main__":
    main()
