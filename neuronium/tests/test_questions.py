"""A question to a person in the tool loop, with a wait and a late answer (DeepSeek Harness backlog NG-803): an
answer within the wait returns at once, a later one reaches the loop's next request, a question still open when the
loop ends is withdrawn, a shadow run asks nobody, and a plan's ``human`` step asks the same way."""
from __future__ import annotations

import threading
import time
from typing import Any

from neuronium.cli import Prompter
from neuronium.skills.ir import SkillGraph
from neuronium.tools.base import Tool, schema

from scripts import NO_EXPLORE  # noqa: E402

PASS = {"pass": True, "score": 1.0, "issues": []}


class Person:
    """An approver that answers a run's questions in the background (it can take one back): it says ``answer``
    once ``go`` is set, and nothing once a question is withdrawn."""

    def __init__(self, answer: str | None = "blue", *, go: bool = True) -> None:
        self.answer = answer
        self.go = threading.Event()
        if go:
            self.go.set()
        self.asked: list[dict[str, Any]] = []
        self.withdrawn: list[str] = []

    def __call__(self, req: dict[str, Any]) -> Any:
        if req["kind"] != "question":
            return True
        self.asked.append(req)
        while not self.go.wait(0.01):
            if req["question_id"] in self.withdrawn:
                return None
        return self.answer

    def withdraw(self, question_id: str) -> None:
        self.withdrawn.append(question_id)


def _ask(question: str = "Which colour?", **more: Any) -> dict:
    return {"tool_calls": [{"name": "ask_person", "arguments": {"question": question, **more}}]}


def _loop(model) -> list:
    return [c for c in model.calls if c.purpose == "loop"]


def _seen(e, kind: str) -> threading.Event:
    """Set when the engine records an event of ``kind``."""
    got = threading.Event()
    e.events.subscribe(lambda ev: got.set() if ev["type"] == kind else None)
    return got


def _types(e, run_id: str) -> list[str]:
    return [ev["type"] for ev in e.events.of_run(run_id) if ev["type"].startswith(("question.", "human."))]


def test_an_answer_within_the_wait_returns_at_once(make_engine) -> None:
    e, model = make_engine({"loop": [_ask(options=["red", "blue"], wait_seconds=30), "Blue it is."],
                            "verify": PASS}, NO_EXPLORE)
    e.approver = person = Person("blue")
    started = time.monotonic()
    r = e.run("Paint the fence", mode="loop")
    assert r.ok and r.output == "Blue it is." and time.monotonic() - started < 10  # not the 30 seconds
    told = _loop(model)[1].messages[-1]
    assert told.role == "tool" and told.content == "The person answered: blue"
    [req] = person.asked
    assert req["prompt"] == "Which colour?\nOptions: red · blue" and req["options"] == ["red", "blue"]
    assert req["run_id"] == r.run_id and req["question_id"].startswith("q_")
    assert _types(e, r.run_id) == ["question.asked", "question.answered"] and person.withdrawn == []
    assert "ask_person" in [s.name for s in _loop(model)[0].tools]


def test_a_late_answer_reaches_the_next_request_as_the_persons_message(make_engine) -> None:
    e, model = make_engine({"loop": [_ask(wait_seconds=0), {"tool_calls": [{"name": "pause", "arguments": {}}]},
                                     "Blue, as the person said."], "verify": PASS}, NO_EXPLORE)
    e.approver = person = Person("blue", go=False)
    answered = _seen(e, "question.answered")

    def pause(args: dict, t: Any) -> str:  # the person answers while the run does other work
        person.go.set()
        assert answered.wait(5)
        return "paused"
    e.tools.add(Tool("pause", "Wait a moment.", schema({}), pause))
    r = e.run("Paint the fence", mode="loop")
    assert r.ok and r.output == "Blue, as the person said."
    calls = _loop(model)
    qid = person.asked[0]["question_id"]
    went_on = calls[1].messages[-1].content
    assert went_on.startswith(f"No answer yet (question {qid}, waited 0s). Go on with the most reasonable assumption")
    late = calls[2].messages[-1]
    assert late.role == "user" and late.content.startswith(
        f"The person has now answered your earlier question {qid} (\"Which colour?\"): blue")
    assert sum("has now answered" in m.content for m in calls[2].messages) == 1
    assert _types(e, r.run_id) == ["question.asked", "question.waiting", "question.answered", "question.delivered"]
    [ev] = [ev["data"] for ev in e.events.of_run(r.run_id, ("question.answered",))]
    assert ev["late"] is True and ev["answer"] == "blue" and person.withdrawn == []


def test_an_answer_that_comes_as_the_model_finishes_sends_the_loop_on_once(make_engine) -> None:
    """The model answered on an assumption just as the person's answer came: the loop asks once more, with it."""
    holder: dict[str, Any] = {}

    def finish(req: Any) -> str:
        holder["person"].go.set()
        assert holder["answered"].wait(5)
        return "Red, on an assumption."
    e, model = make_engine({"loop": [_ask(wait_seconds=0), finish, "Blue, as the person said."], "verify": PASS},
                           NO_EXPLORE)
    e.approver = holder["person"] = Person("blue", go=False)
    holder["answered"] = _seen(e, "question.answered")
    r = e.run("Paint the fence", mode="loop")
    assert r.ok and r.output == "Blue, as the person said."
    last = _loop(model)[2].messages
    assert last[-2].role == "assistant" and last[-2].content == "Red, on an assumption."
    assert last[-1].content.startswith("The person has now answered your earlier question")


def test_a_question_still_open_when_the_loop_ends_is_withdrawn(make_engine) -> None:
    e, model = make_engine({"loop": [_ask(wait_seconds=0), "Red, on an assumption I name."], "verify": PASS},
                           NO_EXPLORE)
    e.approver = person = Person("too late", go=False)
    r = e.run("Paint the fence", mode="loop")
    assert r.ok and r.output == "Red, on an assumption I name."
    assert person.withdrawn == [person.asked[0]["question_id"]]
    assert _types(e, r.run_id) == ["question.asked", "question.waiting", "question.withdrawn"]
    [ev] = [ev["data"] for ev in e.events.of_run(r.run_id, ("question.withdrawn",))]
    assert ev["reason"] == "the run ended"
    person.go.set()  # an answer after the run ended reaches no one
    time.sleep(0.05)
    assert "question.answered" not in _types(e, r.run_id)


def test_a_shadow_run_asks_nobody(make_engine) -> None:
    e, model = make_engine({"loop": [_ask(), "Done."], "verify": PASS}, NO_EXPLORE)
    e.approver = person = Person("blue")
    r = e.run("Paint the fence", mode="loop", harness={"_shadow": True})
    assert r.ok and person.asked == []
    told = _loop(model)[1].messages[-1].content
    assert told == "(shadow run: no person was asked: Which colour?)"
    assert _types(e, r.run_id) == ["human.dry_run"]


def test_ask_person_is_offered_only_where_someone_can_answer(make_engine) -> None:
    def offered(approver: Any, **harness: Any) -> bool:
        e, model = make_engine({"loop": "Done.", "verify": PASS}, NO_EXPLORE)
        e.approver = approver
        assert e.run("Paint the fence", mode="loop", harness=harness or None).ok
        return "ask_person" in [s.name for s in _loop(model)[0].tools]
    assert offered(Person())
    assert offered(lambda req: True)  # an approver that answers as it is asked
    assert not offered(None)  # nobody to ask
    assert not offered(Prompter(interactive=False))  # a terminal's prompt with no terminal
    assert not offered(Person(), ask_person=False)
    assert not offered(Person(), _tools=["calc"])  # a caller's exact grant names it or it is not there
    assert offered(Person(), _tools=["calc", "ask_person"])


def test_a_terminal_and_a_plain_function_are_asked_and_waited_for(make_engine) -> None:
    """An approver that cannot take a question back is asked as before: the run waits for its answer."""
    e, model = make_engine({"loop": [_ask(wait_seconds=0), "Green."], "verify": PASS}, NO_EXPLORE)
    e.approver = lambda req: (time.sleep(0.2) or "green") if req["kind"] == "question" else True
    r = e.run("Paint the fence", mode="loop")
    assert r.ok and _loop(model)[1].messages[-1].content == "The person answered: green"
    lines = iter(["green\n"])
    prompter = Prompter(interactive=True, reader=lambda: next(lines), stream=open("/dev/null", "w"))
    assert prompter.answers_questions and prompter({"kind": "question", "prompt": "Which colour?"}) == "green"


def test_a_plans_human_step_asks_the_same_way_and_fails_without_an_answer(make_engine) -> None:
    graph = SkillGraph.from_plan({"steps": [{"id": "q", "kind": "human", "prompt": "Which region?"}], "output": "q"})
    e, _ = make_engine({"repair": "not json"}, NO_EXPLORE)
    e.approver = person = Person("eu-west")
    r = e.run("the deploy", graph=graph, harness={"verify": False})
    assert r.ok and r.output == "eu-west" and person.asked[0]["prompt"] == "Which region?"
    e.approver = silent = Person(go=False)
    r = e.run("the deploy", graph=graph, harness={"verify": False, "ask_wait": 0.1})
    assert r.status == "failed" and "nobody answered the question within 0s" in (r.error or "")
    assert silent.withdrawn == [silent.asked[0]["question_id"]]  # the person is not left with it
    e.approver = None
    r = e.run("the deploy", graph=graph, harness={"verify": False})
    assert r.status == "failed" and "nobody can be asked in this run" in (r.error or "")


def test_a_cancelled_run_stops_waiting_and_withdraws_the_question(make_engine) -> None:
    e, _ = make_engine({"loop": [_ask(wait_seconds=60), "Done."], "verify": PASS}, NO_EXPLORE)
    e.approver = person = Person(go=False)
    asked = _seen(e, "question.asked")
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.setdefault("r", e.run("Paint the fence", mode="loop",
                                                                   run_id="run_paint")))
    t.start()
    assert asked.wait(5)
    started = time.monotonic()
    e.cancel("run_paint", "stopped by a person")
    t.join(10)
    assert not t.is_alive() and time.monotonic() - started < 5
    assert out["r"].status != "ok" and person.withdrawn == [person.asked[0]["question_id"]]


def test_the_wait_never_takes_the_runs_last_seconds(make_engine) -> None:
    """A wait the model asks for is cut to leave the run time for its work after it."""
    from neuronium.agent.questions import TIME_RESERVE, wait_for
    e, _ = make_engine({}, NO_EXPLORE)
    ctx = e.open_run("budget", harness={"max_seconds": TIME_RESERVE + 5})
    assert wait_for(ctx, 600) <= 5.5 and wait_for(ctx, None) <= 5.5 and wait_for(ctx, -3) == 0.0
