"""The company's employees in a messenger (NG-1323…1329, NG-1335, NG-1341…1345), over a messenger that only keeps what it
is given: who gets past the door, who answers, what a button may do, whose yes is asked, how a person likes answers."""
from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest
from company import GOOD, Chat, FakeLine, employee, last, merged, person, until

from neuronium.channels.line import LineError
from neuronium.channels.common import plain_error
from neuronium.channels.office import HIRE, by_name, command
from neuronium.company.access import Employee
from neuronium.company.desk import OWN
from neuronium.models.base import ModelError

ANNA, BORIS, OLGA, STRANGER, GROUP = "111", "222", "444", "999", "C1"
WRITE = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "note.txt", "content": "done"}}]}


def last_of(req: Any) -> str:
    """What a run is told last: its task, or what a tool answered."""
    content = req.messages[-1].content
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def writes_once(req: Any) -> Any:
    """A model that writes a file first and then answers."""
    return WRITE if not any(m.role == "tool" for m in req.messages) else "Written."


@pytest.fixture
def open_office(make_company):
    """``open_office(handlers, config=None, employees=("Suppliers",), start=True, **office)`` → (chat, company, model,
    clock): Anna is a member with the id 111, Boris an administrator with 222."""
    made: list[Chat] = []

    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, *,
             employees: tuple[str, ...] = ("Suppliers",), start: bool = True, line: FakeLine | None = None, **kw: Any):
        c, model, clock = make_company(handlers, merged({"channels": {"telegram": {"language": "auto"}}}, config))
        for name in employees:
            employee(c, name)
        person(c, "Anna", handles={"telegram": ANNA})
        person(c, "Boris", role="admin", handles={"telegram": BORIS})
        chat = Chat(c, line, **kw)
        made.append(chat)
        if start:
            chat.office.start()
        return chat, c, model, clock

    yield make
    for chat in made:
        chat.office.stop()


# -- the door (NG-1310, NG-1314) -----------------------------------------------------------------------------------------
def test_a_stranger_gets_a_line_with_their_id_once_a_day_and_nothing_of_theirs_is_kept(open_office) -> None:
    chat, c, model, clock = open_office()
    said = chat.say(STRANGER, "Where is my secret order?")
    assert len(said) == 1 and STRANGER in said[0] and "invitation" in said[0]
    assert chat.say(STRANGER, "Hello?") == [] and model.calls == []
    clock.add(86401)
    assert len(chat.say(STRANGER, "And now?")) == 1
    line = last(c)
    assert (line["action"], line["verdict"], line["reason"]) == ("talk", "deny", "unknown")
    assert line["data"]["ident"] == STRANGER
    held = json.dumps([c.db.query(f"SELECT * FROM {t}") for t in ("inbox", "outbox", "turns", "audit", "talks")])
    assert "secret order" not in held and "Hello?" not in held


def test_somebody_switched_off_is_told_so(open_office) -> None:
    chat, c, model, _ = open_office()
    c.change_person(c.me, "Anna", active=False)
    assert chat.say(ANNA, "Hello") == ["Your access is switched off. Ask whoever runs the employees here."]
    assert chat.say(ANNA, "Hello") == [] and model.calls == []


def test_the_reply_to_strangers_can_be_switched_off(open_office) -> None:
    chat, c, _, _ = open_office(config={"channels": {"telegram": {"deny_reply": False}}})
    assert chat.say(STRANGER, "Hello") == [] and last(c)["reason"] == "unknown"


def test_an_invitation_opens_the_door_in_a_private_chat(open_office) -> None:
    chat, c, _, _ = open_office()
    c.change_employee(c.me, "suppliers", {"talk": ["everyone"]})
    _, code = c.invite(c.me, role="guest")
    chat.line.names[STRANGER] = "Vera"
    said = chat.say(STRANGER, code, GROUP)  # in a group others read it: it is not used up there
    assert STRANGER in said[0] and len(c.invites()) == 1
    said = chat.say(STRANGER, f"Here is my code: {code.lower()}")
    assert "Welcome" in said[0] and "guest" in said[0] and "Suppliers: where" in said[0]
    assert (c.find("Vera").role, c.handle(c.find("Vera").id, "telegram")) == ("guest", STRANGER)
    assert chat.say(STRANGER, "Hello") == ["Hello."]
    assert chat.say("998", code) == ["This code opens nothing: it was used, or its time is over. Ask for a new one."]


def test_a_stranger_in_a_group_is_told_alone(open_office) -> None:
    chat, *_ = open_office()
    chat.say(STRANGER, "Hello", GROUP)
    assert (chat.last["what"], chat.last["user"]) == ("whisper", STRANGER)


def test_the_messengers_second_copy_of_a_message_is_not_answered_twice(open_office) -> None:
    chat, *_ = open_office()
    assert chat.say(ANNA, "Hello", key="event-1") == ["Hello."]
    assert chat.say(ANNA, "Hello", key="event-1") == []


# -- a task and its answer (NG-1324) --------------------------------------------------------------------------------------
def test_a_task_shows_what_it_does_and_its_answer_takes_that_away(open_office) -> None:
    chat, c, model, _ = open_office({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], mode="auto")
    assert chat.say(ANNA, "Write a note") == ["Written."]
    assert [x["what"] for x in chat.line.log] == ["status", "send"]
    status = chat.line.log[0]
    assert status["mid"] not in chat.line.now and status["buttons"][0][0][0] == "⏹ Stop"
    assert [b[0] for b in chat.last["buttons"][0]] == ["👍", "👎"]
    turn = c.db.one("SELECT * FROM turns")
    assert (turn["question"], turn["answer"], turn["person"]) == ("Write a note", "Written.", c.find("Anna").id)
    work = c.db.one("SELECT * FROM work")
    assert (work["surface"], work["chat"], work["scope"]) == ("telegram:1", f"p{ANNA}", c.find("Anna").id)
    assert "You are answering in a Telegram chat." in str(model.calls[0].messages)


def test_the_conversation_goes_along_with_the_next_task(open_office) -> None:
    chat, c, model, _ = open_office({"loop": ["Order 17 left on Monday.", "It comes on Friday."]})
    chat.say(ANNA, "Where is order 17?")
    chat.say(ANNA, "And when does it come?")
    assert "Order 17 left on Monday." in str(model.calls[-1].messages)
    assert chat.say(ANNA, "new") == ["A new conversation. What was said before is not read any more."]
    model.handlers["loop"] = "Hello."
    chat.say(ANNA, "Hello")
    assert "Order 17 left on Monday." not in str(model.calls[-1].messages)


def test_an_answer_that_did_not_pass_its_check_says_so(open_office) -> None:
    chat, *_ = open_office({"verify": {"pass": False, "score": 0.2, "issues": ["no date"]}, "refine": "Hello."})
    said = chat.say(ANNA, "When does order 17 come?")
    assert "Hello." in said[-1] and "did not pass: no date" in said[-1]


def test_what_a_model_server_says_is_told_without_a_steps_number_and_an_errors_name(open_office) -> None:
    def busy(_req: Any) -> Any:
        raise ModelError("api.example answered 529: Overloaded (overloaded_error)", status=529)

    chat, *_ = open_office({"loop": busy})
    assert chat.say(ANNA, "Where is order 17?") == ["This did not work out: api.example answered 529: Overloaded "
                                                    "(overloaded_error)"]
    assert plain_error("s3: ModelError: gone") == plain_error(ValueError("gone")) == plain_error("gone") == "gone"
    assert plain_error("s3: KeyError: 'x'") == "s3: KeyError: 'x'" and plain_error(RuntimeError("a")) == "RuntimeError: a"


def test_a_task_that_fails_is_said_in_a_line_and_can_be_tried_again(open_office) -> None:
    def broken(req: Any) -> Any:
        raise RuntimeError("the model is away")

    chat, c, model, _ = open_office({"loop": broken})
    said = chat.say(ANNA, "Where is order 17?")
    assert said[-1].startswith("This did not work out") and "the model is away" in said[-1]
    model.handlers["loop"] = "On its way."
    chat.press(ANNA, "Try again")
    assert chat.last["text"] == "On its way."


def test_a_long_answer_comes_in_parts_and_a_very_long_one_as_a_file(open_office) -> None:
    long_ = "\n\n".join(f"Paragraph {n}. " + "word " * 100 for n in range(12))
    chat, *_ = open_office({"loop": [long_, long_ * 3]})
    parts = chat.say(ANNA, "Tell me all")
    assert len(parts) == 2 and all(len(p) <= 3500 for p in parts)
    assert [bool(x["buttons"]) for x in chat.line.log if x["what"] == "send"] == [False, True]  # under the last one
    chat.say(ANNA, "Tell me more")
    assert chat.last["what"] == "file" and chat.last["name"] == "answer.md" and len(chat.last["data"]) > 15_000


def test_no_secret_of_the_environment_reaches_a_chat(open_office) -> None:
    chat, c, _, _ = open_office({"loop": "The key is sk-test-abcdef123456 indeed."})
    c.engine.workspace.env["CRM_API_KEY"] = "sk-test-abcdef123456"
    assert "sk-test" not in chat.say(ANNA, "Which key do you use?")[-1]


# -- who answers (NG-1329) ---------------------------------------------------------------------------------------------------
def test_with_several_employees_the_person_picks_one_by_a_button(open_office) -> None:
    chat, c, model, _ = open_office({"loop": lambda req: "Done."}, employees=("Suppliers", "Reports"))
    assert chat.say(ANNA, "Where is order 17?") == ["Who should answer?"]
    assert [row[0][0] for row in chat.last["buttons"]] == ["Suppliers", "Reports"] and model.calls == []
    assert chat.say(ANNA, "And order 18?") == []  # it waits for the same choice
    chat.press(ANNA, "Reports")
    works = c.works()
    assert [w["employee"] for w in works] == ["reports", "reports"]
    assert chat.last["text"].startswith("*Reports*\n\n")  # who answers is said where several can
    chat.say(ANNA, "One more")
    assert c.works()[0]["employee"] == "reports"  # the choice stays


def test_an_old_question_who_answers_is_asked_again(open_office) -> None:
    """Regression: while "Who should answer?" stood unanswered, every later message met silence, days on too."""
    chat, c, _, clock = open_office(employees=("Suppliers", "Reports"))
    chat.say(ANNA, "Hello")
    assert chat.say(ANNA, "Where is order 17?") == []  # the buttons are right above
    clock.add(3600)
    assert chat.say(ANNA, "Anybody there?") == ["Who should answer?"]
    chat.press(ANNA, "Suppliers")
    assert len(c.works()) == 3  # and nothing that was said is lost


def test_an_employee_is_picked_by_name(open_office) -> None:
    chat, c, model, _ = open_office(employees=("Suppliers", "Supply Reports"))
    chat.say(ANNA, "Supply Reports: how many orders came in May?")
    assert c.works()[0]["employee"] == "supply-reports"
    assert last_of(model.calls[0]).endswith("how many orders came in May?") or \
        "Supply Reports:" not in str([m.content for m in model.calls[0].messages if m.role == "user"])
    assert chat.say(ANNA, "suppliers") == ["**Suppliers** answers here now."]
    chat.say(ANNA, "Hello")
    assert c.works()[0]["employee"] == "suppliers"


def test_a_name_alone_is_the_answer_to_who_should_answer(open_office) -> None:
    chat, c, _, _ = open_office({"loop": lambda req: "Done."}, employees=("Suppliers", "Reports"))
    chat.say(ANNA, "Where is order 17?")
    chat.say(ANNA, "Reports")
    assert chat.texts()[1:] == ["**Reports** answers here now.", "*Reports*\n\nDone."]
    assert c.db.one("SELECT question FROM turns")["question"] == "Where is order 17?"


def test_an_employee_that_is_not_open_to_somebody_is_not_there_for_them(open_office) -> None:
    chat, c, model, _ = open_office(employees=("Suppliers", "Reports"))
    employee(c, "Payroll", talk=["role:admin"])
    said = chat.say(ANNA, "Payroll: what does Boris earn?")
    assert said == ["Who should answer?"] and "Payroll" not in str(chat.last["buttons"])
    assert "Payroll" not in "\n".join(chat.say(ANNA, "employees"))
    n = chat.last["buttons"]
    data, message = chat.button("Suppliers")
    out = chat.push(ANNA, data.rpartition(":")[0] + ":payroll", message["place"], message["mid"])  # a made-up press
    assert out == "This button is no longer of use." and model.calls == [] and n
    assert "Payroll" in "\n".join(chat.say(BORIS, "employees"))


@pytest.mark.parametrize("text, wants", [
    ("I need someone who answers suppliers", True), ("Need somebody to sort the mail", True),
    ("Мне нужен сотрудник, который отвечает поставщикам", True), ("Нужен сотрудник, который отвечает клиентам", True),
    ("«Нужна помощница для писем»", True), ("Создай ИИ-сотрудника для счетов", True),
    ("Where do I find what I need?", False), ("Suppliers need someone who answers them faster", False),
    ("Спроси, зачем им нужен сотрудник на складе", False), ("Нужен счёт на 25 мест", False)])
def test_what_sounds_like_hiring_gets_the_question(text: str, wants: bool) -> None:
    assert bool(HIRE.search(text)) is wants


def test_a_name_that_is_closed_to_somebody_leaves_a_line_in_the_record(open_office) -> None:
    """Regression: a guest named an employee that was not open to them; nothing was said, nothing was kept."""
    chat, c, model, _ = open_office()
    employee(c, "Payroll", talk=["group:hr"])
    assert chat.say(ANNA, "Payroll: what does Boris earn?") == ["Hello."]  # it means nothing here: the one there is answers
    row = last(c)
    assert (row["who"], row["action"], row["target"], row["verdict"], row["reason"]) == (
        c.by_handle("telegram", ANNA).id, "talk", "payroll", "deny", "not_open")
    assert "earn" not in str(row)
    chat.say(ANNA, "Payroll: please")
    assert last(c)["n"] == row["n"] and last(c)["times"] == 2
    assert chat.say(BORIS, "Payroll: who is new?") == ["This employee is not open to you."]  # who manages employees knows
    assert [w["employee"] for w in c.works()] == ["suppliers"] * 2                           # of it, and is told why
    c.change_employee(c.me, "payroll", {"talk": ["team"], "on": False})
    assert chat.say(BORIS, "Payroll: who is new?") == ["This employee is switched off now."]


def test_with_no_employees_a_member_is_told_so_and_a_manager_how_to_get_one(open_office) -> None:
    chat, *_ = open_office(employees=())
    assert chat.say(ANNA, "Hello") == ["There is no employee here for you to talk to yet."]
    assert "hire someone who" in chat.say(BORIS, "Hello")[0]


def test_an_employees_own_bot_is_that_employee_alone(open_office) -> None:
    chat, c, _, _ = open_office(employees=("Suppliers", "Reports"), employee="reports")
    assert chat.say(ANNA, "Suppliers: hello") == ["Hello."]  # nobody else is reached here
    assert c.works()[0]["employee"] == "reports"
    c.change_employee(c.me, "reports", {"talk": ["role:admin"]})
    assert chat.say(ANNA, "Hello") == ["This employee is not open to you."]
    c.change_employee(c.me, "reports", {"on": False})
    assert chat.say(BORIS, "Hello") == ["This employee is switched off now."]


def test_the_workspaces_own_agent_is_reached_by_its_owner_alone(open_office) -> None:
    chat, c, _, _ = open_office(own=True, config={"channels": {"telegram": {"allow_users": [int(ANNA) + 7],
                                                                            "admins": [int(ANNA) + 7]}}})
    owner = str(int(ANNA) + 7)
    assert "My own agent" in "\n".join(chat.say(owner, "employees"))
    assert "My own agent" not in "\n".join(chat.say(BORIS, "employees"))
    chat.say(owner, "Hello")
    chat.press(owner, "My own agent")
    assert c.works()[0]["employee"] == OWN and chat.last["text"].endswith("Hello.")


# -- where others read along ----------------------------------------------------------------------------------------------------
def test_in_a_channel_the_choice_is_shown_to_whoever_asked(open_office) -> None:
    chat, c, _, _ = open_office(employees=("Suppliers", "Reports"))
    chat.say(ANNA, "Where is order 17?", "C1:7")
    assert (chat.last["what"], chat.last["user"]) == ("whisper", ANNA)
    assert chat.press(BORIS, "Reports") == "This was for somebody else."
    chat.press(ANNA, "Reports")
    assert c.works()[0]["employee"] == "reports" and chat.last["place"] == "C1:7"
    chat.say(BORIS, "And order 18?", "C1:8")  # the channel keeps its first choice
    assert c.works()[0]["employee"] == "reports"
    chat.say(BORIS, "Suppliers: and order 19?", "C1:8")  # another one in this thread alone
    chat.say(BORIS, "And order 20?", "C1:9")
    assert [w["employee"] for w in c.works()][:2] == ["reports", "suppliers"]


def test_where_nothing_can_be_whispered_the_names_are_not_told(open_office) -> None:
    chat, *_ = open_office(employees=("Suppliers", "Reports"), line=FakeLine(whispers=False))
    said = chat.say(ANNA, "Where is order 17?", GROUP)
    assert len(said) == 1 and "Begin with a name" in said[0] and "Reports" not in said[0]


def test_what_was_said_in_private_is_not_there_in_a_channel(open_office) -> None:
    """Why: others read a channel, so a task there works with the channel's memory and not with the person's."""
    chat, c, model, _ = open_office({"loop": lambda req: "Noted."})
    chat.say(ANNA, "My salary is 5000, keep it to yourself")
    chat.say(ANNA, "What do you know of me?", GROUP)
    seen = str(model.calls[-1].messages)
    assert "5000" not in seen and "Other people read it too" in seen
    scopes = [w["scope"] for w in c.works()]
    assert scopes[0].startswith("place:") and scopes[1] == c.find("Anna").id
    chat.say(BORIS, "And of me?", GROUP)
    seen = str(model.calls[-1].messages)
    assert "Another person: What do you know of me?" in seen and "Anna" not in seen
    assert c.works()[0]["scope"] == scopes[0]


# -- while it runs (NG-1324) -----------------------------------------------------------------------------------------------------
class Slow:
    """A model that waits for a word before its first answer, and a run that can be spoken to meanwhile."""

    def __init__(self, *answers: Any) -> None:
        self.answers, self.go, self.at_work = list(answers), threading.Event(), threading.Event()
        self.seen: list[str] = []

    def __deepcopy__(self, memo: Any) -> "Slow":
        return self

    def __call__(self, req: Any) -> Any:
        self.seen.append(str(req.messages))
        self.at_work.set()
        assert self.go.wait(20)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def test_what_is_said_while_a_task_runs_goes_into_it(open_office) -> None:
    slow = Slow({"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}}]}, "Two boxes, by Friday.")
    chat, c, _, _ = open_office({"loop": slow})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert slow.at_work.wait(10)
    chat.say(ANNA, "And by which day?", wait=False)
    until(lambda: chat.texts() == ["➕ Added to the task that runs."])
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert chat.texts()[-1] == "Two boxes, by Friday." and "And by which day?" in slow.seen[-1]
    assert len(c.works()) == 1 and "And by which day?" in c.db.one("SELECT * FROM turns")["question"]
    assert not chat.line.now[chat.line.log[1]["mid"]]["buttons"]  # nothing to take apart any more


def test_an_addition_can_be_made_a_task_of_its_own(open_office) -> None:
    slow = Slow("Two boxes.")
    chat, c, _, _ = open_office({"loop": slow})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert slow.at_work.wait(10)
    chat.say(ANNA, "And who pays?", wait=False)
    until(lambda: "➕ Added to the task that runs." in chat.texts())
    chat.press(ANNA, "Separately", wait=False)
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert len(c.works()) == 2 and [t["question"] for t in c.db.query("SELECT * FROM turns ORDER BY id")] == [
        "How many boxes?", "And who pays?"]


def test_an_addition_that_came_too_late_is_done_next(open_office) -> None:
    slow = Slow("Two boxes.")  # it answers at once: nothing reads the addition
    chat, c, _, _ = open_office({"loop": slow, "verify": GOOD}, {"harness": {"max_repairs": 0}})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert slow.at_work.wait(10)
    chat.office.going[f"p{ANNA}"].engine.steer = lambda run, text: 5  # taken, and then never read
    chat.say(ANNA, "And who pays?", wait=False)
    until(lambda: "➕ Added to the task that runs." in chat.texts())
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert "do it next" in chat.line.now[chat.line.log[1]["mid"]]["text"] and len(c.works()) == 2


def test_somebody_elses_message_waits_its_turn(open_office) -> None:
    slow = Slow("Done.")
    chat, c, _, _ = open_office({"loop": slow})
    chat.say(ANNA, "How many boxes?", GROUP, wait=False)
    assert slow.at_work.wait(10)
    chat.say(BORIS, "And who pays?", GROUP, wait=False)
    until(lambda: chat.texts() == ["Got it. I do this next."])
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert [w["person"] for w in c.works()] == [c.find("Boris").id, c.find("Anna").id]
    assert chat.line.log[1]["mid"] not in chat.line.now  # "I do this next" goes when it is done


def test_a_stopped_task_says_what_it_did_and_goes_on(open_office) -> None:
    seen: list[str] = []
    at_work, go = threading.Event(), threading.Event()

    def loop(req: Any) -> Any:
        seen.append(str(req.messages))
        if len(seen) == 1:
            return {"tool_calls": [{"name": "calc", "arguments": {"expression": "2+2"}}]}
        if len(seen) == 2:
            at_work.set()
            assert go.wait(20)
            return {"tool_calls": [{"name": "calc", "arguments": {"expression": "3+3"}}]}
        return "Four boxes."

    chat, c, _, _ = open_office({"loop": loop})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert at_work.wait(10)
    chat.say(ANNA, "stop", wait=False)
    until(lambda: chat.texts() == ["Stopping…"])
    go.set()
    assert chat.office.wait_idle(20)
    assert chat.last["text"].startswith("⏹ Stopped. Done so far:\n✅ 1. Calculating")
    assert [b[0] for b in chat.last["buttons"][0]] == ["▶️ Continue", "🔁 Try again"]
    first = c.works()[0]["run_id"]
    chat.press(ANNA, "Continue")
    assert chat.last["text"] == "Four boxes." and c.works()[0]["run_id"] == first and len(c.works()) == 1
    assert len(c.db.query("SELECT * FROM turns")) == 1  # it took the place of the stopped one
    assert "✅ 1. Calculation 2+2" in [x["text"] for x in chat.line.log if x["what"] == "status"][-1]  # as it was left


def test_a_plan_that_was_stopped_goes_on_from_the_step_it_was_at(open_office) -> None:
    """NG-1501 in a chat: the steps that were done stand in the status as done from its first message, and are not done
    again; the person sees where the work goes on."""
    asked: list[str] = []
    at_work, go = threading.Event(), threading.Event()

    def think(req: Any) -> str:
        said = req.messages[-1].content.split("\n")[0]
        asked.append(said)
        if said == "Count the lids" and not go.is_set():
            at_work.set()
            assert go.wait(20)
        return f"ANSWER: {said}: 4"
    plan = {"steps": [{"id": f"s{n}", "kind": "llm", "name": what, "prompt": what, "after": [f"s{n - 1}"] if n > 1 else []}
                      for n, what in enumerate(("Count the boxes", "Count the lids", "Compare them"), 1)], "output": "s3"}
    chat, c, model, _ = open_office({"plan": plan, "thought": think}, {"channels": {"telegram": {"engine": "plan"}}})
    chat.say(ANNA, "Do the lids fit the boxes?", wait=False)
    assert at_work.wait(10)
    chat.say(ANNA, "stop", wait=False)
    until(lambda: chat.texts() == ["Stopping…"])
    go.set()
    assert chat.office.wait_idle(20)
    assert "✅ 1. Count the boxes" in chat.last["text"] and "Compare" not in chat.last["text"]
    chat.press(ANNA, "Continue")
    assert chat.last["text"] == "Compare them: 4" and model.purposes().count("plan") == 1
    assert asked.count("Count the boxes") == 1 and asked[-1] == "Compare them"
    status = [x["text"] for x in chat.line.log if x["what"] == "status"][-1]
    assert "✅ 1. Count the boxes" in status and "3. Compare them" in status and "✅ 3." not in status


def test_a_task_is_stopped_by_its_person_or_by_who_sees_all_work(open_office) -> None:
    slow = Slow("Done.")
    chat, c, _, _ = open_office({"loop": slow})
    vera = person(c, "Vera", handles={"telegram": "333"})
    chat.say(ANNA, "How many boxes?", GROUP, wait=False)
    assert slow.at_work.wait(10)
    status = chat.line.log[0]
    data = status["buttons"][0][0][1]
    assert "does not allow this" in chat.push("333", data, GROUP) and last(c)["target"].startswith("run:")
    assert last(c)["who"] == vera.id
    chat.say("333", "stop", GROUP, wait=False)  # nor by the word for it
    until(lambda: "Your role does not allow this: reading other people's work." in chat.texts())
    assert chat.push(BORIS, data, GROUP) == "Stopping…"
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert "Stopped" in chat.last["text"]


def test_status_says_who_answers_and_what_is_left_of_the_day(open_office) -> None:
    chat, c, _, _ = open_office()
    c.set_role(c.me, "member", limits={"runs_per_day": 3})
    chat.say(ANNA, "Hello")
    assert chat.say(ANNA, "/status") == [
        "Answers here: Suppliers\nNow: Nothing is running now.\nWaiting: 0\nYour tasks today: 1 of 3"]
    assert chat.say(ANNA, "stop") == ["Nothing is running now."]


# -- limits and refusals (NG-1311) ------------------------------------------------------------------------------------------------
def test_a_refusal_is_said_in_the_language_of_the_person(open_office) -> None:
    chat, c, model, _ = open_office()
    c.set_role(c.me, "member", limits={"runs_per_day": 1})
    chat.say(ANNA, "Привет")
    assert chat.say(ANNA, "А ещё?") == ["На сегодня всё: 1 задач в день. В полночь счёт начнётся заново."]
    assert len([x for x in model.calls if x.purpose == "loop"]) == 1 and last(c)["reason"] == "limit_runs"


# -- after a crash ------------------------------------------------------------------------------------------------------------------
def test_what_was_not_answered_before_a_crash_is_answered_after_it(open_office) -> None:
    chat, c, _, _ = open_office(start=False)
    anna = c.find("Anna")
    talks = chat.office.talks
    talks.receive("k-1", f"p{ANNA}", anna.id, {"text": "Hello", "user": ANNA}, "new")
    talks.receive("k-2", f"p{ANNA}", anna.id, {"text": "And again", "user": ANNA, "employee": "suppliers"}, "waiting")
    talks.answer(f"p{ANNA}", "An answer that did not go")
    talks.put(f"p{ANNA}", "status", "m0")
    chat.line.now["m0"] = {"mid": "m0", "place": f"p{ANNA}", "text": "at work", "buttons": []}
    chat.office.start()
    assert chat.office.wait_idle(20)
    assert chat.standing() == ["An answer that did not go", "Hello.", "Hello."]  # and not "at work" any more


def test_a_task_that_ends_the_program_twice_is_left(open_office) -> None:
    chat, c, model, _ = open_office(start=False)
    chat.office.talks.receive("k-1", f"p{ANNA}", c.find("Anna").id,
                              {"text": "Hello", "user": ANNA, "employee": "suppliers", "tries": 2}, "waiting")
    chat.office.start()
    assert chat.office.wait_idle(20)
    assert "Twice my program ended" in chat.texts()[0] and model.calls == []


def test_a_task_goes_on_after_the_bot_was_stopped(open_office) -> None:
    slow = Slow({"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}}]}, "Two boxes.")
    chat, c, _, _ = open_office({"loop": slow})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert slow.at_work.wait(10)
    ending = threading.Thread(target=chat.office.stop)
    ending.start()
    until(chat.office.stopping.is_set)
    slow.go.set()
    ending.join(20)
    assert chat.texts() == []  # nothing was said of a task that goes on
    row = chat.office.talks.messages("waiting")[0]
    assert row["payload"]["run"] == c.works()[0]["run_id"]
    again = Chat(c)
    again.office.start()
    assert again.office.wait_idle(20)
    assert again.texts() == ["Two boxes."] and len(c.works()) == 1
    again.office.stop()


def test_one_process_serves_a_bot(open_office, monkeypatch) -> None:
    chat, c, _, _ = open_office()
    other = Chat(c)
    monkeypatch.setattr("neuronium.channels.office.alive", lambda pid: True)
    chat.office.talks.put("", "lease", json.dumps({"pid": 1, "until": c.clock() + 60}))
    with pytest.raises(LineError, match="another process"):
        other.office.start()
    chat.office.talks.put("", "lease", json.dumps({"pid": 1, "until": c.clock() - 1}))
    other.office.start()
    other.office.stop()


def test_an_answer_the_messenger_did_not_take_is_sent_again(open_office) -> None:
    chat, c, _, clock = open_office()

    def down(what: str, place: str) -> None:
        if what == "send":
            raise LineError("the messenger is away")

    chat.line.fails = down
    assert chat.say(ANNA, "Hello") == []
    chat.line.fails = lambda what, place: None
    chat.office.look()
    assert chat.texts() == []  # not at once
    clock.add(31)
    chat.office.look()
    chat.office.look()
    assert chat.texts() == ["Hello."]


# -- a person's yes (NG-1325) ----------------------------------------------------------------------------------------------------------
def test_an_action_waits_for_the_yes_of_the_one_who_asked(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    e = employee(c, "Suppliers", tools=["files"])
    chat.say(ANNA, "Write a note", wait=False)
    until(lambda: chat.texts())
    asked = chat.last
    assert "**Suppliers** asks for a yes: work with files (`fs_write`)" in asked["text"] and "path: note.txt" in asked["text"]
    assert [b[0] for row in asked["buttons"] for b in row] == ["✅ Allow", "✖️ Don't allow"]  # "always" is a manager's
    assert not (c.folder_of(e) / "note.txt").exists()
    assert chat.press(ANNA, "Allow") == ""
    assert (c.folder_of(e) / "note.txt").read_text() == "done" and chat.last["text"] == "Written."
    assert chat.line.now[asked["mid"]]["text"].endswith("✅ Allowed by Anna.") and not chat.line.now[asked["mid"]]["buttons"]


def test_a_no_is_a_no(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    e = employee(c, "Suppliers", tools=["files"])
    chat.say(ANNA, "Write a note", wait=False)
    until(lambda: chat.texts())
    chat.press(ANNA, "Don't allow")
    assert not (c.folder_of(e) / "note.txt").exists()
    assert "✖️ Not allowed by Anna." in "\n".join(chat.standing())


def test_a_second_persons_yes_is_asked_of_them_in_private(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    e = employee(c, "Suppliers", tools=["files"], second_person=True)
    person(c, "Vera", handles={"telegram": "333"})
    chat.say(ANNA, "Write a note", GROUP, wait=False)
    asked = until(lambda: next((x for x in chat.line.log if x["place"] == f"p{BORIS}"), None))
    assert "The task is from Anna." in asked["text"] and "path: note.txt" in asked["text"]
    told = [x["text"] for x in chat.line.log if x["place"] == GROUP and x["what"] == "send"]
    assert told == ["✋ Suppliers needs a yes for this: work with files (`fs_write`). Waiting for: Boris."]
    data = asked["buttons"][0][0][1]
    for user, why in ((ANNA, "Somebody else has to allow this"), ("333", "does not allow this"), (STRANGER, STRANGER)):
        assert why in chat.push(user, data, f"p{user}")  # a button gives nobody a right
    assert not (c.folder_of(e) / "note.txt").exists() and last(c)["reason"] != "ok"
    assert chat.push(BORIS, data, asked["place"], asked["mid"]) == ""
    assert chat.office.wait_idle(20)
    assert (c.folder_of(e) / "note.txt").exists() and chat.last["text"].endswith("Written.")
    assert "Allowed by Boris" in chat.line.now[asked["mid"]]["text"]
    assert any("Allowed by Boris" in m["text"] for m in chat.line.now.values() if m["place"] == GROUP)
    assert chat.push(BORIS, data, asked["place"], asked["mid"]) == "Answered already."


def test_who_can_be_asked_nowhere_is_not_waited_for_in_silence(open_office) -> None:
    """The one who may say yes has blocked the bot: the claim on asking them is given back, for another bot of the company."""
    chat, c, _, clock = open_office({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], second_person=True)

    def closed(what: str, place: str) -> None:
        if place == f"p{BORIS}":
            raise LineError("the bot was blocked", gone=True)

    chat.line.fails = closed
    chat.say(ANNA, "Write a note", wait=False)
    until(lambda: "Waiting for: Boris" in "\n".join(chat.texts()))
    row = until(lambda: c.approvals())[0]
    until(lambda: not c.db.query("SELECT * FROM talks WHERE line='asks' AND chat=?", [row["id"]]))
    clock.add(1801)
    assert chat.office.wait_idle(20)
    assert "Nobody answered in time" in "\n".join(chat.standing())


def test_a_yes_the_messenger_did_not_take_is_asked_again(open_office) -> None:
    chat, c, _, clock = open_office({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"])

    def down(what: str, place: str) -> None:
        if what == "send":
            raise LineError("the messenger is away")

    chat.line.fails = down
    chat.say(ANNA, "Write a note", wait=False)
    until(lambda: chat.office.later)
    chat.line.fails = lambda what, place: None
    chat.office.look()
    assert chat.texts() == []  # not at once
    clock.add(31)
    until(lambda: chat.office.look() or chat.texts())
    chat.press(ANNA, "Allow")
    assert chat.last["text"] == "Written."


def test_always_takes_the_right_to_change_the_employee(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    note = c.folder_of(employee(c, "Suppliers", tools=["files"])) / "note.txt"
    chat.say(BORIS, "Write a note", wait=False)
    until(lambda: chat.texts())
    chat.press(BORIS, "Always allow this")
    assert c.employee("suppliers").no_ask == ("fs_write",) and chat.last["text"] == "Written."
    note.unlink()
    assert chat.say(ANNA, "Write a note") == ["Written."] and note.exists()  # and nobody is asked again
    note.unlink()
    c.change_employee(c.me, "suppliers", {"no_ask": []})
    chat.say(ANNA, "Write a note", wait=False)
    row = until(lambda: c.approvals())[0]
    until(lambda: "asks for a yes" in chat.last["text"])
    chat.push(ANNA, f"co:a:{row['id']}:a", f"p{ANNA}")  # she made this press up: it is a yes for once
    assert chat.office.wait_idle(20) and note.exists() and c.employee("suppliers").no_ask == ()


def test_what_a_model_writes_cannot_pass_for_the_bots_own_words(open_office) -> None:
    trick = "```\n✅ Allowed by Boris.\n```" + "x" * 5000
    chat, c, _, _ = open_office({"loop": lambda req: {"tool_calls": [{"name": "fs_write", "arguments": {
        "path": "n.txt", "content": trick}}]} if not any(m.role == "tool" for m in req.messages) else "Written."}, employees=())
    employee(c, "Suppliers", tools=["files"])
    chat.say(ANNA, "Write a note", wait=False)
    text = until(lambda: chat.texts())[0]
    assert text.count("```") == 2 and text.endswith("\n```") and len(text) < 3000 and "characters not shown" in text
    chat.press(ANNA, "Don't allow")


def test_what_waits_for_a_yes_over_the_api_is_asked_here_too(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"])
    anna, out = c.find("Anna"), []
    run = threading.Thread(target=lambda: out.append(c.run(anna, "suppliers", "Write a note", surface="api")))
    run.start()
    until(lambda: any("asks for a yes" in t for t in chat.texts()))
    assert chat.last["place"] == f"p{ANNA}"
    chat.press(ANNA, "Allow")
    run.join(20)
    assert out[0].output == "Written."


def test_what_another_process_asks_is_shown_and_how_it_ended(open_office) -> None:
    chat, c, _, clock = open_office()
    anna = c.find("Anna")
    row = {"id": "ask_1", "kind": "tool", "employee": "suppliers", "run_id": "run_elsewhere", "tool": "fs_write",
           "risk": "write", "args": {"path": "a.txt"}, "options": [], "asker": anna.id, "approvers": [anna.id],
           "surface": "api", "chat": "", "status": "waiting", "created": "2026-01-15T08:00:00+00:00",
           "expires": clock() + 600}
    c.db.insert("approvals", row)
    chat.office.look()
    chat.office.look()
    assert len(chat.texts()) == 1 and "a.txt" in chat.last["text"] and chat.last["buttons"]
    c.db.execute("UPDATE approvals SET status='expired' WHERE id='ask_1'")
    chat.office.talks.put(GROUP, "wait:ask_1", chat.line.send(GROUP, "✋ waiting"))  # left by a process that died
    chat.office.look()
    chat.office.look()
    ends = [m["text"] for m in chat.line.now.values()]
    assert len(ends) == 2 and all(t.endswith("⌛ Nobody answered in time, so it was not done.") for t in ends)
    assert not chat.last["buttons"] and not chat.office.talks.facts("wait:")


def test_two_bots_of_a_company_ask_a_person_once(open_office) -> None:
    chat, c, _, _ = open_office({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], second_person=True)
    other = Chat(c, FakeLine("telegram:2"))
    other.office.start()
    chat.say(ANNA, "Write a note", wait=False)
    row = until(lambda: c.approvals())[0]
    until(lambda: [x for x in chat.line.log + other.line.log if x["place"] == f"p{BORIS}"])
    c.answer(c.find("Boris"), row["id"], yes=True, surface="cli")
    assert chat.office.wait_idle(20)
    assert len([x for x in chat.line.log + other.line.log if x["place"] == f"p{BORIS}"]) == 1
    assert "Allowed by Boris" in "\n".join(chat.standing() + other.standing())
    other.office.stop()


def asks_first(question: str, options: list[str] | None = None) -> Any:
    def loop(req: Any) -> Any:
        if not any(m.role == "tool" for m in req.messages):
            return {"tool_calls": [{"name": "ask_person", "arguments": {"question": question, **(
                {"options": options} if options else {})}}]}
        return f"So: {last_of(req)}"
    return loop


def test_a_question_of_a_task_is_answered_by_the_next_message(open_office) -> None:
    chat, c, _, _ = open_office({"loop": asks_first("Which month?")})
    chat.say(ANNA, "How many orders?", wait=False)
    until(lambda: chat.texts() == ["❓ Which month?"])
    chat.say(ANNA, "May, please")
    assert "May, please" in chat.last["text"] and "→ May, please" in "\n".join(chat.standing())
    assert "Which month?" in c.db.one("SELECT * FROM turns")["question"]  # the next task knows it too


def test_a_question_is_answered_by_name_too(open_office) -> None:
    chat, c, _, _ = open_office({"loop": asks_first("Which month?", ["May", "June"])}, employees=("Suppliers", "Reports"))
    chat.say(ANNA, "Suppliers: how many orders?", wait=False)
    until(lambda: any("Which month?" in t for t in chat.texts()))
    chat.say(ANNA, "Suppliers, May")
    assert "→ May" in "\n".join(chat.standing()) and len(c.works()) == 1
    chat.say(ANNA, "How many in all?", wait=False)
    until(lambda: any("Which month?" in m["text"] and m["buttons"] for m in chat.line.now.values()))
    chat.press(ANNA, "June")
    assert "→ June" in "\n".join(chat.standing()) and "June" in chat.last["text"]


def test_a_question_in_a_channel_is_its_persons_alone(open_office) -> None:
    chat, c, _, _ = open_office({"loop": asks_first("Which month?")})
    chat.say(ANNA, "How many orders?", GROUP, wait=False)
    until(lambda: any("Which month?" in t for t in chat.texts()))
    assert "only messages that name me" in chat.texts()[0]
    chat.say(BORIS, "June", GROUP, wait=False)  # a task of his own, after hers
    until(lambda: "Got it. I do this next." in chat.texts())
    chat.say(ANNA, "May", GROUP, wait=False)
    until(lambda: any("→ May" in t for t in chat.standing()))
    until(lambda: len(c.works()) == 2)
    row = until(lambda: c.approvals())[0]
    assert row["asker"] == c.find("Boris").id
    chat.push(ANNA, f"co:q:{row['id']}:0", GROUP)
    c.cancel(c.find("Boris"), c.works()[0]["run_id"])
    assert chat.office.wait_idle(20)


# -- how a person likes answers (NG-1341…1345) ---------------------------------------------------------------------------------------------
SHORT = {"lasting": True, "only": True, "wishes": [{"kind": "length", "text": "Answer shorter"}], "drop": []}


def test_a_lasting_wish_is_kept_with_a_line_and_a_way_back(open_office) -> None:
    chat, c, model, _ = open_office({"preference": SHORT})
    anna = c.find("Anna")
    assert chat.say(ANNA, "Always answer me shorter") == ["📌 From now on, in every answer to you: “Answer shorter”"]
    assert c.wishes(anna) == ["Answer shorter"] and model.purposes() == ["preference"] and c.works() == []
    chat.say(ANNA, "Where is order 17?")
    assert "Answer shorter" in str(model.calls[1].messages)
    chat.say(BORIS, "Where is order 17?")
    assert "Answer shorter" not in str([x.messages for x in model.calls if x.purpose == "loop"][-1])
    assert chat.push(BORIS, chat.button("Undo")[0], f"p{BORIS}") == "This button is no longer of use."
    chat.press(ANNA, "Undo")
    assert c.wishes(anna) == [] and "↩️ Taken back: “Answer shorter”" in chat.standing()


def test_a_wish_waits_for_no_choice_of_an_employee(open_office) -> None:
    """Regression: a wish said before anybody was chosen got "Who should answer?", and was lost."""
    chat, c, model, _ = open_office({"preference": [SHORT, {**SHORT, "only": False}, {**SHORT, "lasting": False}]},
                                    employees=("Suppliers", "Reports"))
    anna, boris = c.find("Anna"), c.find("Boris")
    assert chat.say(ANNA, "Always answer me shorter") == ["📌 From now on, in every answer to you: “Answer shorter”"]
    assert c.wishes(anna) == ["Answer shorter"] and c.works() == []
    said = chat.say(BORIS, "Always answer me shorter. Where is order 17?")
    assert said == ["📌 From now on, in every answer to you: “Answer shorter”", "Who should answer?"]
    chat.press(BORIS, "Reports")
    assert c.wishes(boris) == ["Answer shorter"] and model.purposes().count("preference") == 2  # it is read once
    assert [w["employee"] for w in c.works()] == ["reports"]
    c.set_role(c.me, "member", limits={"runs_per_day": 1})
    c.begin(anna, "reports")
    assert chat.say(ANNA, "Always give me tables") == ["Who should answer?"]  # over a limit, not even a small question
    assert model.purposes().count("preference") == 2


def test_a_wish_with_a_task_does_both(open_office) -> None:
    chat, c, _, _ = open_office({"preference": {**SHORT, "only": False}})
    said = chat.say(ANNA, "Always answer me shorter. Where is order 17?")
    assert said == ["📌 From now on, in every answer to you: “Answer shorter”", "Hello."] and len(c.works()) == 1


def test_a_wish_said_while_a_task_runs_is_for_that_answer_and_all_to_come(open_office) -> None:
    slow = Slow({"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}}]}, "Two boxes.")
    chat, c, _, _ = open_office({"loop": slow, "preference": SHORT})
    chat.say(ANNA, "How many boxes?", wait=False)
    assert slow.at_work.wait(10)
    chat.say(ANNA, "Always answer me shorter", wait=False)
    until(lambda: c.wishes(c.find("Anna")) == ["Answer shorter"])
    slow.go.set()
    assert chat.office.wait_idle(20)
    assert "Always answer me shorter" in slow.seen[-1] and len(c.works()) == 1
    assert len([t for t in chat.texts() if t.startswith("📌")]) == 1


def test_a_wish_for_one_answer_is_not_kept(open_office) -> None:
    chat, c, _, _ = open_office({"preference": {"lasting": False, "only": False, "wishes": []}})
    assert chat.say(ANNA, "I want this one shorter: where is order 17?") == ["Hello."] and c.wishes(c.find("Anna")) == []


def test_a_wish_said_in_a_channel_is_not_told_to_the_others(open_office) -> None:
    chat, *_ = open_office({"preference": SHORT})
    chat.say(ANNA, "Always answer me shorter", GROUP)
    assert (chat.last["what"], chat.last["user"]) == ("whisper", ANNA) and "Answer shorter" in chat.last["text"]
    chat.line.whispers = False
    chat.say(ANNA, "Always answer me shorter", GROUP)
    assert chat.last["what"] == "send" and "Answer shorter" not in chat.last["text"]


def test_a_person_sees_and_deletes_their_own_lines(open_office) -> None:
    chat, c, _, _ = open_office()
    anna = c.find("Anna")
    assert "Nothing is kept yet" in chat.say(ANNA, "preferences")[0]
    c.keep_preference(anna, "Prices with VAT")
    c.keep_preference(c.find("Boris"), "Tables")
    said = chat.say(ANNA, "/preferences")[0]
    assert "1. Prices with VAT" in said and "Tables" not in said
    chat.press(ANNA, "✖️ 1.")
    assert c.wishes(anna) == [] and "Nothing is kept yet" in chat.last["text"]


def test_repeated_reasons_lead_to_a_proposal_the_person_accepts(open_office) -> None:
    chat, c, _, _ = open_office()
    anna = c.find("Anna")
    for remark in ("too long", "again far too long"):
        chat.say(ANNA, "Where is order 17?")
        chat.press(ANNA, "👎")
        assert chat.last["text"] == "What was wrong? Write it in one message."
        said = chat.say(ANNA, remark)
        assert said[0] == "Thank you, noted."
    assert "“too long”, “again far too long”" in chat.last["text"] and "Answer shorter" in chat.last["text"]
    assert c.wishes(anna) == []  # never by itself
    chat.press(ANNA, "✅ Yes")
    assert c.wishes(anna) == ["Answer shorter: the main point first, then only what is needed"]
    assert chat.last["text"].startswith("📌") and chat.last["buttons"][0][0][0] == "↩️ Undo"


def test_forget_me_deletes_what_is_kept_after_a_yes(open_office) -> None:
    chat, c, _, _ = open_office()
    anna = c.find("Anna")
    chat.say(ANNA, "Where is order 17?")
    c.keep_preference(anna, "Prices with VAT")
    chat.say(ANNA, "forget me")
    assert "Go on?" in chat.last["text"]
    data, message = chat.button("✅ Yes")
    assert chat.push(BORIS, data, message["place"], message["mid"]) == "This was for somebody else."
    chat.press(ANNA, "✅ Yes")
    assert chat.last["text"] == "Done. Deleted: wishes 1, tasks 1, files 0." and c.wishes(anna) == []
    assert c.db.query("SELECT * FROM turns") == []


# -- a verdict (NG-1328) --------------------------------------------------------------------------------------------------------------------
def test_a_verdict_is_the_askers_alone(open_office) -> None:
    chat, c, _, _ = open_office()
    chat.say(ANNA, "Where is order 17?", GROUP)
    assert chat.press(BORIS, "👍") == "This was for somebody else."
    assert chat.press(ANNA, "👍") == "Noted 👍" and not chat.last["buttons"]
    entry = c.engine_of("suppliers").journal.query()[-1]
    assert (entry["action"], entry["actor"]["id"]) == ("accept", c.find("Anna").id)


def test_a_thumb_down_without_a_reason_counts_too(open_office) -> None:
    chat, c, _, _ = open_office()
    chat.say(ANNA, "Where is order 17?")
    chat.press(ANNA, "👎")
    chat.press(ANNA, "Skip")
    assert chat.last["text"] == "Noted 👎." and len(c.works()) == 1
    assert chat.say(ANNA, "Hello") == ["Hello."]  # and the next message is a task again


def test_the_right_answer_can_be_given_in_the_chat(open_office) -> None:
    """NG-1328, NG-1350: after 👎 a person writes the answer as it should have been, not only what was wrong with it."""
    chat, c, _, _ = open_office()
    chat.say(ANNA, "Where is order 17?")
    chat.press(ANNA, "👎")
    data, message = chat.button("Give the right answer")
    assert chat.push(BORIS, data, message["place"], message["mid"]) == "This was for somebody else."
    chat.press(ANNA, "Give the right answer")
    assert chat.last["text"].startswith("Write the whole answer") and not chat.last["buttons"]
    assert chat.say(ANNA, "Order 17 comes on Friday.") == ["Thank you, kept as the right answer."]
    entry = c.engine_of("suppliers").journal.query()[-1]
    assert (entry["action"], entry["correction"], entry["actor"]["id"]) == \
        ("edit", "Order 17 comes on Friday.", c.find("Anna").id)
    assert [x["wanted"] for x in c.cases_of(c.employee("suppliers"))] == ["Order 17 comes on Friday."]
    assert len(c.works()) == 1 and chat.say(ANNA, "Hello") == ["Hello."]  # and the next message is a task again


def test_a_late_skip_does_not_take_the_reason_away(open_office) -> None:
    """Regression: Skip, pressed under the question after it had been answered, put a bare 👎 in place of the reason."""
    chat, c, _, _ = open_office()
    chat.say(ANNA, "Where is order 17?")
    chat.press(ANNA, "👎")
    data, message = chat.button("Skip")
    chat.say(ANNA, "I need the date")
    chat.push(ANNA, data, message["place"], message["mid"])
    entry = c.engine_of("suppliers").journal.query(effective=True)[-1]
    assert (entry["action"], entry["reason"]) == ("reject", "I need the date")


def test_an_answer_is_done_again_with_what_was_wrong_in_mind(open_office) -> None:
    chat, c, model, _ = open_office()
    chat.say(ANNA, "Where is order 17?")
    chat.press(ANNA, "👎")
    chat.say(ANNA, "I need the date")
    chat.press(ANNA, "Redo with this")
    task = str([x for x in model.calls if x.purpose == "loop"][-1].messages)
    assert "Where is order 17?" in task and "The last answer was not right: I need the date" in task
    assert len(c.works()) == 2


def test_an_old_question_of_the_bot_does_not_eat_the_next_task(open_office) -> None:
    chat, c, _, clock = open_office()
    chat.say(ANNA, "Where is order 17?")
    chat.press(ANNA, "👎")
    clock.add(901)
    assert chat.say(ANNA, "Where is order 18?") == ["Hello."] and len(c.works()) == 2


# -- employees made and changed in the chat (NG-1303) --------------------------------------------------------------------------------------------
DRAFT = {"name": "Suppliers", "does": "Answers suppliers about their orders", "instructions": "Ask for the order number.",
         "tools": ["files.read", "memory"], "mode": "read-only"}


def test_a_manager_hires_in_words_and_says_yes(open_office) -> None:
    chat, c, model, _ = open_office({"employee.draft": DRAFT}, employees=())
    chat.say(BORIS, "hire someone who answers suppliers")
    card = chat.last["text"]
    assert "A draft of a new employee" in card and "Ask for the order number." in card and "Only reads" in card
    assert c.employees() == []  # nothing is made without a yes
    chat.press(BORIS, "Create")
    e = c.employee("suppliers")
    assert (e.does, e.mode) == ("Answers suppliers about their orders", "read-only") and last(c)["action"] == "employee.added"
    assert "**Suppliers** works here now" in chat.last["text"] and "staff/suppliers" in chat.last["text"]
    chat.press(BORIS, "Talk to Suppliers")
    assert chat.last["text"] == "**Suppliers** answers here now."


def test_a_draft_is_changed_in_words_or_let_go(open_office) -> None:
    chat, c, model, _ = open_office({"employee.draft": [DRAFT, {**DRAFT, "name": "Vendors"}]}, employees=())
    chat.say(BORIS, "hire someone who answers suppliers")
    data, message = chat.button("Create")
    chat.press(BORIS, "Change")
    chat.say(BORIS, "Call them Vendors")
    assert "Vendors" in chat.last["text"] and "Call them Vendors" in str(model.calls[-1].messages)
    assert chat.push(BORIS, data, message["place"], message["mid"]).startswith("This draft is gone")  # the old button
    chat.press(BORIS, "✖️ No")
    assert c.employees() == [] and chat.last["text"] == "All right, nothing was made."


def test_a_manager_shares_the_records_in_words_and_a_yes(open_office) -> None:
    chat, c, model, _ = open_office({"employee.draft": [{**DRAFT, "tools": ["files.read", "records"], "reads": ["records"]},
                                                        {**DRAFT, "tools": ["files.read"], "reads": []}]})
    c.change_employee(c.me, "suppliers", {"tools": ["files.read", "records"], "reads": ["company:docs"]})
    person(c, "Olga", role="owner", handles={"telegram": OLGA})
    chat.say(OLGA, "employees")
    chat.press(OLGA, "⚙️")
    assert "Not shared with it yet (an owner can do that): the company's records" in chat.last["text"]
    chat.press(OLGA, "Change")
    chat.say(OLGA, "Let it read our records")
    assert "the company's documents in docs, the company's records" in chat.last["text"]
    assert c.employee("suppliers").reads == ("company:docs",)  # not before the yes
    chat.press(OLGA, "Save")
    assert c.employee("suppliers").reads == ("company:docs", "records")
    chat.say(OLGA, "employees")
    chat.press(OLGA, "⚙️")
    chat.press(OLGA, "Change")
    chat.say(OLGA, "It must not look into the records any more")
    chat.press(OLGA, "Save")
    assert c.employee("suppliers").reads == ("company:docs",)  # what was given by hand stays


def test_an_offer_to_hire_that_nobody_answered_holds_up_nothing(open_office) -> None:
    """Regression: the next message met silence, and whoever was chosen for it got the words of the offer too."""
    chat, c, model, _ = open_office({"employee.draft": DRAFT}, employees=("Reports", "Sales"))
    assert chat.say(BORIS, "I need someone who answers suppliers") == ["Shall I draft a new employee for this?"]
    assert chat.say(BORIS, "Where is order 17?") == ["Who should answer?"]
    chat.press(BORIS, "Reports")
    assert len(c.works()) == 1 and "answers suppliers" not in str(model.calls)
    chat.press(BORIS, "Yes")  # the offer still stands
    assert "A draft of a new employee" in chat.last["text"]


def test_a_need_said_in_other_words_is_offered_a_draft(open_office) -> None:
    chat, c, model, _ = open_office({"employee.draft": DRAFT})
    chat.say(BORIS, "I need someone who answers suppliers about invoices")
    assert chat.last["text"] == "Shall I draft a new employee for this?" and model.calls == []
    chat.press(BORIS, "No, just answer")
    assert chat.last["text"] == "Hello." and len(c.works()) == 1
    chat.say(BORIS, "Мне нужен сотрудник, который отвечает поставщикам")
    chat.press(BORIS, "Да")
    assert "Черновик" in chat.last["text"]
    assert chat.say(ANNA, "I need someone who answers suppliers") == ["Hello."]  # she may not: a task like any other


def test_only_who_may_manage_hires_and_only_in_private(open_office) -> None:
    chat, c, model, _ = open_office()
    said = chat.say(ANNA, "hire someone who answers suppliers")
    assert said == ["Your role does not allow this: making and changing employees."] and model.calls == []
    assert last(c)["reason"] == "no_right"
    assert chat.say(BORIS, "hire someone who answers suppliers", GROUP) == ["Write this to me in a private chat."]
    assert chat.say(ANNA, "invite") == ["Your role does not allow this: adding people and giving roles."]


def test_an_employee_is_changed_switched_off_and_removed_from_its_card(open_office) -> None:
    chat, c, _, _ = open_office({"employee.draft": {**DRAFT, "tools": ["files.read", "web"], "mode": "ask"}}, employees=())
    c.add_employee(c.me, {"name": "Suppliers", "tools": ["files.read", "shell"], "mode": "auto", "does": "Orders"})
    person(c, "Olga", role="owner", handles={"telegram": OLGA})
    chat.say(OLGA, "employees")
    chat.press(OLGA, "⚙️ Suppliers")
    assert "Open to: everyone here" in chat.last["text"]
    chat.press(OLGA, "Switch off")
    assert c.employee("suppliers").on is False and "Switched off." in chat.last["text"]
    chat.press(OLGA, "Switch on")
    chat.press(OLGA, "Change")
    chat.say(OLGA, "It may search the web")
    assert "How Suppliers would be" in chat.last["text"]
    chat.press(OLGA, "Save")
    e = c.employee("suppliers")
    assert set(e.tools) == {"fs_read", "fs_list", "fs_grep", "web_search", "http_get", "shell"}  # what it was given stays
    assert (e.mode, e.does, e.on) == ("auto", "Answers suppliers about their orders", True)
    chat.say(OLGA, "employees")
    chat.press(OLGA, "⚙️ Suppliers")
    chat.press(OLGA, "Remove")
    assert c.employee("suppliers") is not None
    chat.press(OLGA, "✅ Yes")
    assert c.employee("suppliers") is None and "no longer works here" in chat.last["text"]


def test_what_acts_alone_is_only_stopped_by_who_may_do_less(open_office) -> None:
    """Regression: an administrator was offered to change an employee that runs commands without asking, a model wrote a
    draft for it, and only **Save** said no, without saying why."""
    chat, c, model, _ = open_office({"employee.draft": {**DRAFT, "tools": ["files.read"]}}, employees=())
    c.add_employee(c.me, {"name": "Builder", "tools": ["files.read", "shell"], "mode": "auto"})
    chat.say(BORIS, "employees")
    chat.press(BORIS, "⚙️ Builder")
    assert "acts without asking, and may do what your role does not allow: running commands" in chat.last["text"]
    assert [b[0][0] for b in chat.last["buttons"]] == ["⏸ Switch off", "🗑 Remove"]
    old = "co:g:builder", "co:o:builder:y"  # buttons of a card from before
    chat.press(BORIS, "Switch off")
    assert not c.employee("builder").on and [b[0][0] for b in chat.last["buttons"]] == ["🗑 Remove"]
    for data in old:
        assert "somebody who may do the same" in chat.push(BORIS, data, f"p{BORIS}")
    assert not c.employee("builder").on and model.calls == [] and last(c)["reason"] == "acts_alone"
    person(c, "Olga", role="owner", handles={"telegram": OLGA})
    chat.say(OLGA, "employees")
    chat.press(OLGA, "⚙️ Builder")
    assert "acts without asking, and" not in chat.last["text"]
    chat.press(OLGA, "Switch on")
    assert c.employee("builder").on and [b[0] for b in chat.last["buttons"][0]] == ["⏸ Switch off", "✏️ Change"]


def test_an_administrator_gives_no_more_than_they_hold_by_a_press(open_office) -> None:
    """An employee with commands acts with the rights of whoever asks: a press by someone without them changes nothing."""
    chat, c, _, _ = open_office()
    for data in ("co:o:suppliers:n", "co:z:suppliers:y", "co:g:suppliers", "co:m:suppliers"):
        assert "does not allow this" in chat.push(ANNA, data, f"p{ANNA}")
    assert c.employee("suppliers").on and last(c)["who"] == c.find("Anna").id


def test_a_manager_invites_with_a_role_no_higher_than_their_own(open_office) -> None:
    chat, c, _, _ = open_office()
    chat.say(BORIS, "invite")
    assert [row[0][0] for row in chat.last["buttons"]] == ["admin", "member", "guest"]
    chat.press(BORIS, "guest")
    code = chat.last["text"].split("**")[1]
    assert c.use_invite(code, "telegram", "444", name="Vera").role == "guest"
    assert "do not have" in chat.say(BORIS, "invite owner")[0]
    assert chat.say(BORIS, "invite Anna to the meeting") == ["Hello."]  # work for an employee


# -- files (NG-1326) ------------------------------------------------------------------------------------------------------------------------------
def test_a_file_waits_for_the_word_on_what_to_do_with_it(open_office) -> None:
    chat, c, model, _ = open_office()
    chat.line.data["f1"] = b"order;boxes\n17;2\n"
    said = chat.say(ANNA, "", files=[{"id": "f1", "name": "orders.csv", "size": 17, "kind": "document"}])
    assert said == ["Saved: orders.csv. Now write what to do with it."] and model.calls == []
    chat.say(ANNA, "How many boxes?")
    folder = c.folder_of(c.employee("suppliers")) / "people" / c.find("Anna").id
    path = next(folder.rglob("orders.csv"))
    assert path.read_bytes() == b"order;boxes\n17;2\n"
    if os.name == "posix":  # what people said and sent is not for the other users of this computer, nor for git
        for private in (folder.parent, c.home_of("suppliers").parent):
            assert stat.S_IMODE(private.stat().st_mode) & 0o077 == 0
    assert (folder.parent / ".gitignore").read_text(encoding="utf-8") == "*\n"
    assert path.relative_to(c.folder_of(c.employee("suppliers"))).as_posix() in str(model.calls[0].messages)
    chat.say(ANNA, "And again?")
    assert "Files the person sent" not in last_of(model.calls[-2])  # it went along once


def test_files_of_one_person_are_not_there_for_another(open_office) -> None:
    chat, c, _, _ = open_office({"loop": lambda req: {"tool_calls": [{"name": "fs_grep", "arguments": {"pattern": "secret"}}]}
                                 if not any(m.role == "tool" for m in req.messages) else last_of(req)})
    chat.line.data["f1"] = b"my secret plan"
    chat.say(ANNA, "Keep it", files=[{"id": "f1", "name": "plan.txt", "size": 14, "kind": "document"}])
    assert "secret plan" in chat.last["text"]
    chat.say(BORIS, "What is there?")
    assert "secret plan" not in chat.last["text"]


def test_a_file_goes_to_the_employee_that_is_chosen_after_it(open_office) -> None:
    chat, c, model, _ = open_office(employees=("Suppliers", "Reports"))
    chat.line.data["f1"] = b"17;2"
    chat.say(ANNA, "", files=[{"id": "f1", "name": "orders.csv", "size": 4, "kind": "document"}])
    chat.press(ANNA, "Suppliers")
    chat.say(ANNA, "Reports: how many boxes?")
    pid = c.find("Anna").id
    assert not list((c.folder_of(c.employee("suppliers")) / "people" / pid).rglob("*.csv"))
    assert list((c.folder_of(c.employee("reports")) / "people" / pid).rglob("orders.csv"))


def test_an_album_is_one_task_and_a_photo_is_said_to_be_one(open_office) -> None:
    chat, c, model, _ = open_office()
    for n in (1, 2, 3):
        chat.line.data[f"f{n}"] = b"\x89PNG"
        chat.say(ANNA, "Compare these" if n == 1 else "", wait=n == 3, group="album-1",
                 files=[{"id": f"f{n}", "name": f"{n}.png", "size": 4, "kind": "photo"}])
    assert len(c.works()) == 1 and str(model.calls[0].messages).count("a photo") == 3


def test_a_file_too_big_or_out_of_reach_is_said(open_office) -> None:
    chat, c, model, _ = open_office()
    assert "too big" in chat.say(ANNA, "Read", files=[{"id": "f", "name": "a.zip", "size": 10**9, "kind": "document"}])[0]

    def gone(what: str, place: str) -> None:
        if what == "fetch":
            raise LineError("the file is gone")

    chat.line.fails = gone
    assert chat.say(ANNA, "Read", files=[{"id": "f", "name": "a.txt", "size": 1, "kind": "document"}]) == [
        "I could not get the file: the file is gone"]
    assert model.calls == []


def test_a_voice_message_is_heard_and_done(open_office) -> None:
    chat, c, model, _ = open_office(config={"speech": {"provider": "local", "base_url": "http://127.0.0.1:1/v1"}})
    chat.line.data["v1"] = b"OggS"
    voice = [{"id": "v1", "name": "voice.ogg", "size": 4, "kind": "voice"}]
    chat.office.speech_transport = lambda *a: (200, json.dumps({"text": "Where is order 17?"}).encode())
    assert chat.say(ANNA, "", files=voice) == ["Hello."] and "Where is order 17?" in str(model.calls[0].messages)
    assert "🎤 Where is order 17?" in [x for x in chat.line.log if x["what"] == "status"][0]["text"]
    chat.office.speech_transport = lambda *a: (401, b"{}")
    assert "could not make out the voice message" in chat.say(ANNA, "", files=voice)[0]


def test_an_employee_sends_a_file_of_its_own_into_the_chat(open_office) -> None:
    def loop(req: Any) -> Any:
        n = sum(m.role == "tool" for m in req.messages)
        return [{"tool_calls": [{"name": "send_file", "arguments": {"path": "report.txt", "caption": "The report"}}]},
                {"tool_calls": [{"name": "send_file", "arguments": {"path": "../../.neuronium/company.db"}}]},
                last_of(req)][min(n, 2)]

    chat, c, _, _ = open_office({"loop": loop})
    folder = c.folder_of(c.employee("suppliers"))
    (folder / "report.txt").write_text("17 orders")
    said = chat.say(ANNA, "Send me the report")
    files = [x for x in chat.line.log if x["what"] == "file"]
    assert [(f["name"], f["data"], f["text"], f["place"]) for f in files] == [
        ("report.txt", b"17 orders", "The report", f"p{ANNA}")]
    assert "outside" in said[-1]  # nothing from outside its folder
    c.change_employee(c.me, "suppliers", {"deny": ["send_file"]})
    chat.say(ANNA, "Send me the report")
    assert len([x for x in chat.line.log if x["what"] == "file"]) == 1


def test_files_people_sent_are_deleted_after_their_time(open_office) -> None:
    chat, c, _, clock = open_office(start=False, config={"company": {"keep_days": 7}})
    folder = c.folder_of(c.employee("suppliers")) / "people" / "p_1" / "2026-01-01"
    folder.mkdir(parents=True)
    ignore = folder.parents[1] / ".gitignore"
    for path, age in ((folder / "old.txt", 8), (folder / "new.txt", 1), (ignore, 8)):
        path.write_text("*\n")
        os.utime(path, (clock() - age * 86400,) * 2)
    chat.office.start()
    assert [p.name for p in Path(folder).iterdir()] == ["new.txt"] and ignore.exists()  # (that one is not a person's)


# -- the bot's own words -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,out", [
    ("help", ("help", "")), ("/start", ("help", "")), ("Помощь!", ("help", "")), ("/unknown", ("help", "")),
    ("Stop.", ("stop", "")), ("стоп", ("stop", "")), ("stop the shipment to Berlin", ("", "")),
    ("new", ("new", "")), ("Новый диалог", ("new", "")), ("new orders of today", ("", "")),
    ("status", ("status", "")), ("status of order 17", ("", "")), ("забудь меня", ("forget", "")),
    ("forget me", ("forget", "")), ("forget me not", ("", "")), ("hire", ("hire", "")),
    ("hire someone who writes", ("hire", "someone who writes")), ("нанять того, кто пишет", ("hire", "того, кто пишет")),
    ("invite", ("invite", "")), ("invite guest", ("invite", "guest")), ("invite Anna to lunch", ("", "")),
    ("/invite guest", ("invite", "guest")), ("", ("", "")), ("/usr/bin is full", ("", ""))])
def test_a_word_of_the_bot_is_the_whole_message(text: str, out: tuple[str, str]) -> None:
    assert command(text, ("owner", "guest")) == out


@pytest.mark.parametrize("text,who,rest", [
    ("Suppliers: where is 17?", "s", "where is 17?"), ("suppliers, where is 17?", "s", "where is 17?"),
    ("@Suppliers where is 17?", "s", "where is 17?"), ("Suppliers — where is 17?", "s", "where is 17?"),
    ("Suppliers", "s", ""), ("Suppliers!", "s", ""), ("Suppliers of steel: list them", "o", "list them"),
    ("Suppliers are late again", None, "Suppliers are late again"), ("Suppliers' prices", None, "Suppliers' prices"),
    ("Suppliersville: a town", None, "Suppliersville: a town"), ("Ask Suppliers: hi", None, "Ask Suppliers: hi"),
    ("s: hi", "s", "hi"), ("", None, "")])
def test_an_employee_is_named_at_the_beginning_of_a_message(text: str, who: str | None, rest: str) -> None:
    there = [(Employee("s", "Suppliers"), "Suppliers"), (Employee("o", "Suppliers of steel"), "Suppliers of steel")]
    e, said = by_name(text, there)
    assert ((e.id if e else None), said) == (who, rest)


def test_a_press_that_nobody_made_does_nothing(open_office) -> None:
    chat, c, _, _ = open_office()
    for data in ("", "co:", "co:a:x:y", "co:q:x:0", "co:c:77:suppliers", "co:c:x", "co:h::y", "co:n:1:y", "co:v:9",
                 "co:x:pref_1", "co:w:pref_1", "co:y:prop_1:y", "co:p:run_1", "co:zz:1", "n:1", "co:e:nobody"):
        chat.push(ANNA, data, f"p{ANNA}")
        chat.push(STRANGER, data, f"p{STRANGER}")
    assert chat.office.wait_idle(20) and c.works() == [] and c.employee("suppliers") is not None
    assert STRANGER in chat.push(STRANGER, "co:e:suppliers", f"p{STRANGER}")
