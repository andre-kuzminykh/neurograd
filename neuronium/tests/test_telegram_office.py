"""The company in Telegram (NG-1335), over a fake Bot API: the owner's own agent and the employees in one bot, an employee
with a bot of its own, and what the office needs of Telegram. What the office itself does is in ``test_office.py``."""
from __future__ import annotations

import html
import json
import re
import threading
from typing import Any

import pytest
from company import employee, last, merged, person, until
from test_office import DRAFT, asks_first, writes_once
from test_telegram import ME, OTHER, STRANGER, TOKEN, FakeTelegram, message, press

from neuronium.channels.line import LineError, Press
from neuronium.channels.telegram import TelegramApi, new_pairing_code
from neuronium.channels.telegram_office import CompanyBot, OfficeBot, TelegramLine
from neuronium.company.desk import OWN

ANNA, BORIS, GROUP = 333, 444, -500
THEIRS = "777:OWN-token-abcdefghijklmnop"  # an employee's own bot


class TheirTelegram(FakeTelegram):
    """The Bot API as an employee's own bot sees it."""

    def __call__(self, url: str, data: bytes | None, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        assert THEIRS in url and TOKEN not in url
        return super().__call__(url.replace(THEIRS, TOKEN), data, headers, timeout)


def said(fake: FakeTelegram, chat: int = 0, after: int = 0) -> list[str]:
    """The messages sent (to one chat), as a person reads them."""
    return [plain(p["text"]) for p in fake.sent()[after:] if not chat or p["chat_id"] == chat]


def plain(text: str) -> str:
    return html.unescape(re.sub(r"</?[a-z][^>]*>", "", text))


def button(fake: FakeTelegram, label: str, chat: int = 0) -> str:
    """The data of the newest button whose label holds ``label``, sent or edited in."""
    with fake.lock:
        calls = [p for m, p in fake.calls if m in ("sendMessage", "editMessageText", "sendDocument")]
    for p in reversed(calls):
        for row in ((p.get("reply_markup") or {}).get("inline_keyboard") or []) if p["chat_id"] == (chat or p["chat_id"]) \
                else []:
            for b in row:
                if label in b["text"]:
                    return b["callback_data"]
    raise AssertionError(f"no button {label!r}")


def toasts(fake: FakeTelegram) -> list[str]:
    return [p["text"] for p in fake.sent("answerCallbackQuery") if p.get("text")]


@pytest.fixture
def make_bot(make_company):
    """``make_bot(handlers, config=None, employees=("Suppliers",), people=True)`` → (bot, Telegram, company, model): the
    owner is ME by the config's list; Anna is a member, Boris an administrator."""
    made: list[CompanyBot] = []

    def make(handlers: dict[str, Any] | None = None, config: dict[str, Any] | None = None, *,
             employees: tuple[str, ...] = ("Suppliers",), people: bool = True, start: bool = True):
        c, model, _ = make_company(handlers, merged({"channels": {"telegram": {"allow_users": [ME]}}}, config))
        for name in employees:
            employee(c, name)
        if people:
            person(c, "Anna", handles={"telegram": str(ANNA)})
            person(c, "Boris", role="admin", handles={"telegram": str(BORIS)})
        fake = FakeTelegram()
        bot = CompanyBot(c, TelegramApi(TOKEN, fake, sleep=lambda s: None))
        made.append(bot)
        for chat in (ME, OTHER, ANNA, STRANGER, GROUP):  # they have the keyboard: no one-time message about it
            bot.store.put(f"kb.{chat}", json.dumps(bot.keyboard(), ensure_ascii=False))
        if start:
            bot.start()
        return bot, fake, c, model

    yield make
    for bot in made:
        bot.stop()
        bot.store.close()


def feed(bot: Any, *updates: dict[str, Any]) -> None:
    for u in updates:
        bot.receive(u)
        assert (bot.wait_idle(20) if isinstance(bot, CompanyBot) else bot.office.wait_idle(20)), "it did not get done"


# -- one bot, two sides ------------------------------------------------------------------------------------------------
def test_with_no_company_it_is_the_owners_bot_as_before(make_bot) -> None:
    bot, fake, c, model = make_bot(employees=(), people=False)
    feed(bot, message("hi"), message("hi", user=STRANGER))
    assert said(fake) == ["Hello.", "This bot is private. Your Telegram id is 999: its owner can let you in with "
                                    "`neuronium telegram pair`."]
    assert not c.in_use() and c.works() == [] and bot.store.q("SELECT COUNT(*) AS n FROM history")[0]["n"] == 1
    menu = [x["command"] for x in fake.sent("setMyCommands")[0]["commands"]]
    assert {"settings", "mode", "hire", "employees", "preferences"} <= set(menu)
    feed(bot, message("/help"))
    assert "/skills" in said(fake)[-1] and "/hire" in said(fake)[-1]


def test_the_first_employee_is_hired_in_the_owners_chat(make_bot) -> None:
    bot, fake, c, _ = make_bot({"employee.draft": DRAFT}, employees=(), people=False)
    feed(bot, message("I need someone who answers suppliers"))
    assert said(fake) == ["Shall I draft a new employee for this?"]
    feed(bot, press(button(fake, "Yes"), user=ME, chat=ME))
    assert c.employees() == []
    feed(bot, press(button(fake, "Create"), user=ME, chat=ME))
    assert [e.id for e in c.employees()] == ["suppliers"]
    commands = len(fake.sent("setMyCommands"))
    bot.poll_once(0)
    assert len(fake.sent("setMyCommands")) > commands  # there is a company now: everybody has a menu of their own
    feed(bot, message("/hire"), message("someone who answers suppliers"))  # the word, and then whom
    assert button(fake, "Create")
    feed(bot, message("I need someone who fixes roofs"))
    feed(bot, press(button(fake, "No, just answer"), user=ME, chat=ME))
    assert said(fake)[-1] == "Hello." and c.works() == []  # the own agent's answer


def test_a_member_reaches_the_employees_and_never_the_own_agent(make_bot) -> None:
    bot, fake, c, model = make_bot()
    feed(bot, message("Where is order 17?", user=ANNA))
    assert said(fake, ANNA) == ["Hello."]
    assert [(w["employee"], w["person"]) for w in c.works()] == [("suppliers", c.find("Anna").id)]
    assert "works on Suppliers" in str(model.calls[0].messages[0].content)
    assert bot.store.q("SELECT * FROM history") == [] and bot.store.q("SELECT * FROM updates") == []
    feed(bot, message("/employees", user=ANNA))
    assert "Suppliers" in said(fake, ANNA)[-1] and "own agent" not in said(fake, ANNA)[-1]
    feed(bot, message("/settings", user=ANNA), message("/mode auto", user=ANNA))
    assert not any("Settings" in x or "Mode" in x for x in said(fake, ANNA)) and bot.mode_of(ANNA) == "ask"
    for data in ("m:h:s:a", "a:0123456789ab:y", "r:run_1:u", "n:run_1:0", "q:0", "v:1:s"):  # the own agent's buttons
        feed(bot, press(data, user=ANNA, chat=ME))
    assert c.engine.store.query("SELECT * FROM feedback") == []


def test_the_owner_calls_an_employee_by_name_and_comes_back(make_bot) -> None:
    bot, fake, c, model = make_bot({"loop": lambda req: "from Suppliers" if "works on Suppliers" in str(
        req.messages[0].content) else "from my own agent"})
    feed(bot, message("hi"), message("Suppliers: where is order 17?"), message("and order 18?"))
    assert said(fake) == ["from my own agent", "Suppliers\n\nfrom Suppliers", "Suppliers\n\nfrom Suppliers"]
    feed(bot, message("/employees"))
    assert "My own agent" in said(fake)[-1] and "Suppliers (answers here now)" in said(fake)[-1]
    feed(bot, press(button(fake, "My own agent"), user=ME, chat=ME), message("and now?"))
    assert said(fake)[-2:] == ["My own agent answers here now.", "from my own agent"]
    feed(bot, message("Suppliers"), message("My own agent: what is new?"), message("go on"))
    assert said(fake)[-3:] == ["Suppliers answers here now.", "from my own agent", "from my own agent"]
    asked = [r["question"] for r in bot.store.q("SELECT question FROM history ORDER BY id")]
    assert asked == ["hi", "and now?", "what is new?", "go on"]  # without the name


def test_the_own_agents_words_stay_its_own_while_an_employee_answers(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    feed(bot, message("Suppliers"), message("⚙️ Settings"), message("🆕 New conversation"))
    assert "Settings of this chat" in said(fake)[-2]
    assert said(fake)[-1] == "A new conversation. What was said before is not read any more."  # the employee's
    feed(bot, message("My own agent"), message("🆕 New conversation"))
    assert said(fake)[-1].startswith("Forgot our conversation")


def test_the_owner_who_names_a_closed_employee_is_told_why(make_bot) -> None:
    """Regression: "Payroll: …" to an employee the owner is not among went to the owner's own agent as a task."""
    bot, fake, c, model = make_bot()
    employee(c, "Payroll", talk=["group:hr"])
    feed(bot, message("Payroll: who is new?"))
    assert said(fake) == ["This employee is not open to you."] and model.calls == []
    assert (last(c)["target"], last(c)["reason"]) == ("payroll", "not_open")
    feed(bot, message("Payroll is late again"))  # no name at the start of a message: a task like any other
    assert said(fake)[-1] == "Hello."


# -- the door (NG-1310, NG-1314) -----------------------------------------------------------------------------------------
def test_an_invitations_link_lets_a_stranger_in(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    feed(bot, message("/invite", user=BORIS), press("co:i:guest", user=BORIS, chat=BORIS))
    text = plain([p for m, p in fake.calls if m == "editMessageText"][-1]["text"])
    link, code = re.search(r"https://t\.me/testbot\?start=(\S+)", text)[0], re.search(r"start=(\S+)", text)[1]
    assert code in text.split(link)[0]
    vera = message(f"/start {code}", user=STRANGER)
    vera["message"]["from"].update(first_name="Vera", last_name="Ito", language_code="ru")
    feed(bot, vera)
    assert c.find("Vera Ito").role == "guest" and "Your role here: guest" in said(fake, STRANGER)[0]
    feed(bot, message(f"/start {code}", user=STRANGER))  # the link again: what the bot does, and no task made of it
    assert "I am the way" in said(fake, STRANGER)[-1] and c.works() == []
    feed(bot, message("/start 22222-33333", user=998))
    assert said(fake, 998) == ["This code opens nothing: it was used, or its time is over. Ask for a new one."]


def test_a_first_message_is_answered_in_the_language_telegram_is_in(make_bot) -> None:
    bot, fake, c, _ = make_bot(config={"channels": {"telegram": {"language": "auto"}}})
    _, code = c.invite(c.me, role="guest")
    first = message(f"/start {code}", user=STRANGER)
    first["message"]["from"]["language_code"] = "ru-RU"
    feed(bot, first)
    assert "Добро пожаловать" in said(fake, STRANGER)[0]
    feed(bot, message("Where is order 17?", user=STRANGER), message("/new", user=STRANGER))
    assert said(fake, STRANGER)[-1].startswith("A new conversation")  # they write in English since


def test_a_pairing_code_still_makes_an_owner(make_bot) -> None:
    bot, fake, c, _ = make_bot(config={"channels": {"telegram": {"allow_users": []}}})
    code = new_pairing_code(bot.store, clock=bot.clock)
    feed(bot, message(f"/start {code}", user=STRANGER), message("hi", user=STRANGER))
    assert said(fake, STRANGER) == ["Connected: you can write tasks here now.", "Hello."]
    assert c.by_handle("telegram", str(STRANGER)).role == "owner"
    feed(bot, message("hello", user=998))
    assert "998" in said(fake, 998)[0] and last(c)["reason"] == "unknown"  # in the record of access too


def test_somebody_switched_off_is_out_whatever_the_config_says(make_bot) -> None:
    bot, fake, c, model = make_bot(config={"channels": {"telegram": {"allow_users": [ME, ANNA]}}})
    feed(bot, message("hi", user=ANNA))
    assert said(fake, ANNA) == ["Hello."] and c.works() == []  # the list lets her write to the own agent
    c.change_person(c.me, "Anna", active=False)
    calls = len(model.calls)
    for text in ("hi", "Suppliers: hi", "/settings"):
        feed(bot, message(text, user=ANNA))
    feed(bot, press("m:h:s:a", user=ANNA, chat=ANNA), press("co:e:suppliers", user=ANNA, chat=ANNA))
    assert said(fake, ANNA)[1:] == ["Your access is switched off. Ask whoever runs the employees here."]
    assert len(model.calls) == calls and toasts(fake)[-1].startswith("Your access is switched off")


def test_a_person_with_the_right_reaches_the_own_agent_without_the_config(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    person(c, "Olga", role="owner", handles={"telegram": str(OTHER)})
    person(c, "Petra", role="owner")
    feed(bot, message("hi", user=OTHER), message("/mode auto", user=OTHER))
    assert said(fake, OTHER) == ["Hello.", "Mode: auto."] and c.works() == []
    c.change_person(c.me, "Olga", role="member")
    feed(bot, message("hi", user=OTHER))
    assert len(c.works()) == 1  # an employee's from now on


# -- what an employee does (NG-1317) ---------------------------------------------------------------------------------------
def test_an_action_of_an_employee_is_allowed_from_the_approvers_chat(make_bot) -> None:
    bot, fake, c, _ = make_bot({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], approvers=["role:owner"])
    bot.receive(message("write it down", user=ANNA))
    until(lambda: any("needs a yes" in x for x in said(fake, ANNA)))
    until(lambda: any("asks for a yes" in x for x in said(fake, ME)))
    data = button(fake, "Allow", ME)
    feed_ = press(data, user=ANNA, chat=ANNA)  # the same button, from somebody who may not
    bot.receive(feed_)
    until(lambda: toasts(fake))
    assert toasts(fake) == ["You are not among those who allow this employee's actions."]
    feed(bot, press(data, user=ME, chat=ME))
    assert said(fake, ANNA)[-1] == "Written." and (c.folder_of(c.employee("suppliers")) / "note.txt").is_file()


def test_stop_stops_what_runs_on_either_side(make_bot) -> None:
    started, go = threading.Event(), threading.Event()

    def loop(req: Any) -> str:
        started.set()
        go.wait(10)
        return "late"
    bot, fake, c, _ = make_bot({"loop": loop})
    bot.receive(message("Suppliers: a long task"))
    assert started.wait(10)
    bot.office.choose(str(ME), OWN)
    bot.receive(message("/stop"))
    until(lambda: "Stopping…" in said(fake, ME))
    go.set()
    assert bot.wait_idle(20)
    started.clear(), go.clear()
    bot.receive(message("a long task of my own"))
    assert started.wait(10)
    bot.office.choose(str(ME), "suppliers")
    bot.receive(message("/stop"))
    until(lambda: "Stopping the current task." in said(fake, ME))
    go.set()
    assert bot.wait_idle(20)


def test_the_last_question_is_the_one_a_message_answers(make_bot) -> None:
    bot, fake, c, _ = make_bot({"loop": asks_first("Which month?"), "employee.draft": DRAFT})
    clock = bot.clock
    bot.receive(message("how many orders?"))
    until(lambda: any("Which month?" in x for x in said(fake)))
    clock.add(1)
    bot.receive(message("/hire"))
    until(lambda: any("Write whom you need" in x for x in said(fake)))
    bot.receive(message("someone who answers suppliers"))  # to the bot's question, not to the run's
    until(lambda: any("Create" in str(p.get("reply_markup")) for m, p in list(fake.calls) if m == "editMessageText"))
    feed(bot, message("May"))
    assert "May" in said(fake)[-1]


# -- how a person likes answers, from the own agent too (NG-1341…1345) --------------------------------------------------------
def test_a_wish_said_to_the_own_agent_is_kept_and_applied_by_all(make_bot) -> None:
    wish = {"lasting": True, "only": True, "wishes": [{"kind": "units", "text": "Prices with VAT"}]}
    bot, fake, c, model = make_bot({"preference": wish})
    feed(bot, message("always give me prices with VAT"))
    assert said(fake) == ["📌 From now on, in every answer to you: “Prices with VAT”"] and bot.store.q(
        "SELECT * FROM history") == []
    feed(bot, message("what does a bolt cost?"), message("Suppliers: what does a nut cost?"), message(
        "what does a screw cost?", user=ANNA))
    asked = {what: ["Prices with VAT" in str(call.messages) for call in model.calls if what in str(call.messages)]
             for what in ("a bolt", "a nut", "a screw")}
    assert asked["a bolt"][0] and asked["a nut"][0] and not any(asked["a screw"])  # it is the owner's alone
    feed(bot, press(button(fake, "Undo"), user=ME, chat=ME))
    assert c.wishes(c.by_handle("telegram", str(ME))) == []


def test_somebody_elses_words_are_no_wish_no_name_and_no_command(make_bot) -> None:
    """What is forwarded is content: it keeps nothing for the person, chooses nobody and hires nobody."""
    bot, fake, c, model = make_bot({"preference": {"lasting": True, "only": True, "wishes": [
        {"kind": "units", "text": "Prices in euros"}]}})
    theirs = {"forward_sender_name": "A supplier"}
    for text in ("Suppliers: always give me prices in euros", "I need someone who answers suppliers", "hire someone"):
        feed(bot, message(text, **theirs), message(text, user=ANNA, **theirs))
    assert said(fake, ME) == ["Hello."] * 3 and said(fake, ANNA) == ["Hello."] * 3
    assert c.wishes(c.find("Anna")) == [] and c.wishes(c.by_handle("telegram", str(ME))) == []
    assert "someone else" in str(model.calls[0].messages[-1].content)


def test_remarks_on_the_own_agents_answers_lead_to_a_proposal(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    for why in ("too long", "shorter, please"):
        feed(bot, message("what is new?"))
        rid = bot.store.q("SELECT run_id FROM history ORDER BY id DESC LIMIT 1")[0]["run_id"]
        feed(bot, press(f"r:{rid}:d", user=ME, chat=ME), message(why))
    assert "You have said more than once" in said(fake)[-1] or "You have said more than once" in said(fake)[-2]
    feed(bot, press(button(fake, "Yes"), user=ME, chat=ME))
    assert c.wishes(c.by_handle("telegram", str(ME)))[0].startswith("Answer shorter")


def test_forget_me_takes_the_own_agents_chat_with_it(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    fake.files["f1"] = b"my secret plan"
    feed(bot, message("remember the word heliotrope"), message("", document={"file_id": "f1", "file_name": "plan.txt",
                                                                            "file_size": 14}))
    feed(bot, message("Suppliers: heliotrope again"), message("My own agent: hi"), message("/forget_me"))
    feed(bot, press(button(fake, "Yes"), user=ME, chat=ME))
    held = json.dumps([[dict(r) for r in bot.store.q(f"SELECT * FROM {t}")] for t in ("history", "outbox", "state")])
    for db in (c.engine.store, c.engine_of("suppliers").store, c.db):
        held += str([db.query(f"SELECT * FROM {t['name']}") for t in db.query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE '%fts%'")])
    assert "heliotrope" not in held and "plan.txt" not in held
    assert not list(c.engine.workspace.project_root.rglob("plan.txt"))
    done = plain([p for m, p in fake.calls if m == "editMessageText"][-1]["text"])
    assert done == "Done. Deleted: wishes 0, tasks 3, files 1."


# -- groups -----------------------------------------------------------------------------------------------------------------
def test_in_a_group_the_one_who_is_named_answers(make_bot) -> None:
    bot, fake, c, _ = make_bot({"loop": lambda req: "from Suppliers" if "works on Suppliers" in str(
        req.messages[0].content) else "from Reports"}, employees=("Suppliers", "Reports"))
    group = {"chat": GROUP, "chat_type": "supergroup"}
    feed(bot, message("Suppliers: hi", user=ANNA, **group))
    assert fake.sent() == []  # not said to the bot
    feed(bot, message("@testbot Suppliers: hi", user=ANNA, **group), message("@testbot Reports, hi", user=ANNA, **group))
    assert said(fake, GROUP) == ["Suppliers\n\nfrom Suppliers", "Reports\n\nfrom Reports"]
    feed(bot, message("@testbot My own agent: hi", **group), message("/status@testbot", **group))  # the owner, there too
    assert said(fake, GROUP)[2] == "from Reports" and "Model:" in said(fake, GROUP)[3]
    feed(bot, message("@testbot who are you", user=STRANGER, **group))
    assert "999" in said(fake)[-1]


def test_an_album_goes_to_one_answer_whole(make_bot) -> None:
    bot, fake, c, _ = make_bot()
    bot.office.album_wait = bot.album_wait = 0.05
    fake.files.update(p1=b"one", p2=b"two")
    photo = [{"file_id": "p1", "width": 9, "height": 9}], [{"file_id": "p2", "width": 9, "height": 9}]
    group = {"chat": GROUP, "chat_type": "group", "media_group_id": "g1"}
    bot.receive(message("", caption="@testbot Suppliers: look at these", photo=photo[0], **group))
    bot.receive(message("", photo=photo[1], **group))  # it names nobody
    assert bot.wait_idle(20)
    assert said(fake, GROUP) == ["Suppliers\n\nHello."] and len(c.works()) == 1
    assert len(list((c.folder_of(c.employee("suppliers")) / "people").rglob("photo-*.jpg"))) == 2


# -- the menu ----------------------------------------------------------------------------------------------------------------
def test_everybody_sees_the_words_that_are_theirs(make_bot) -> None:
    bot, fake, c, _ = make_bot(config={"channels": {"telegram": {"language": "auto"}}})
    menus = {(p.get("scope", {}).get("chat_id", 0), p.get("language_code", "")): {x["command"]: x["description"]
                                                                                  for x in p["commands"]}
             for p in fake.sent("setMyCommands")}
    assert set(menus) == {(chat, lang) for chat in (0, ME, BORIS) for lang in ("", "ru")}
    assert "mode" not in menus[0, ""] and "hire" not in menus[0, ""] and "employees" in menus[0, ""]
    assert "hire" in menus[BORIS, ""] and "mode" not in menus[BORIS, ""]
    assert {"hire", "mode", "settings", "employees"} <= set(menus[ME, ""])
    assert menus[0, "ru"]["stop"] == "остановить задачу, которая идёт"


# -- an employee's own bot ------------------------------------------------------------------------------------------------------
def test_an_employee_has_a_bot_of_its_own(make_bot) -> None:
    bot, _, c, model = make_bot(employees=("Suppliers", "Reports"), start=False)
    c.change_employee(c.me, "reports", {"talk": ["person:Boris"]})
    theirs = TheirTelegram()
    own = OfficeBot(c, TelegramApi(THEIRS, theirs, sleep=lambda s: None), "suppliers")
    try:
        own.start()
        assert own.line.name == "telegram:777" and {x["command"] for x in theirs.sent("setMyCommands")[0]["commands"]} == {
            "new", "stop", "status", "preferences", "forget_me", "help"}
        theirs.updates = [message("Reports: hi", user=ANNA), message("/help", user=ANNA)]
        assert own.poll_once(0) == 2 and own.office.wait_idle(20)
        assert any(x.startswith("I am Suppliers. works on Suppliers") for x in said(theirs, ANNA))
        assert [w["employee"] for w in c.works()] == ["suppliers"] and "Reports: hi" in str(model.calls[0].messages[-1])
        assert own.poll_once(0) == 0
        assert theirs.sent("getUpdates")[-1]["offset"] == int(own.office.talks.get("", "offset")) > 1000
        feed(own, message("hello", user=STRANGER))
        assert "999" in said(theirs, STRANGER)[0]
        c.change_employee(c.me, "suppliers", {"talk": ["person:Boris"]})
        feed(own, message("hi", user=ANNA))
        assert said(theirs, ANNA)[-1] == "This employee is not open to you." and len(c.works()) == 1
        feed(own, message("hi", user=ANNA, chat=GROUP, chat_type="group"))  # not named there
        assert said(theirs, GROUP) == []
    finally:
        own.stop()


def test_an_approval_is_asked_by_one_bot_and_shown_where_the_task_is(make_bot) -> None:
    bot, fake, c, _ = make_bot({"loop": writes_once}, employees=())
    employee(c, "Suppliers", tools=["files"], approvers=["role:owner"])
    theirs = TheirTelegram()
    own = OfficeBot(c, TelegramApi(THEIRS, theirs, sleep=lambda s: None), "suppliers")
    try:
        own.start()
        own.receive(message("write it down", user=ANNA))
        until(lambda: any("needs a yes" in x for x in said(theirs, ANNA)))
        until(lambda: any("asks for a yes" in x for x in said(fake, ME) + said(theirs, ME)))
        assert len([x for x in said(fake, ME) + said(theirs, ME) if "asks for a yes" in x]) == 1
        asked = fake if said(fake, ME) else theirs
        (bot if asked is fake else own).receive(press(button(asked, "Allow", ME), user=ME, chat=ME))
        until(lambda: said(theirs, ANNA)[-1] == "Written.")
    finally:
        own.stop()


# -- Telegram as a line ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def line() -> tuple[TelegramLine, FakeTelegram, list[float]]:
    fake, slept = FakeTelegram(), []
    return TelegramLine(TelegramApi(TOKEN, fake, sleep=slept.append)), fake, slept


def refusal(code: int, why: str, wait: int = 0) -> tuple[int, dict[str, Any]]:
    return code, {"ok": False, "error_code": code, "description": why, **({"parameters": {"retry_after": wait}} if wait
                                                                         else {})}


def test_a_text_telegram_cannot_mark_up_goes_as_it_is(line) -> None:
    tg, fake, _ = line
    fake.fail["sendMessage"] = [refusal(400, "Bad Request: can't parse entities")]
    assert tg.send("5", "**bold** <b>", [[("Yes", "co:y:1:y")]])
    assert fake.sent()[0]["text"] == "**bold** <b>" and "parse_mode" not in fake.sent()[0]
    assert fake.sent()[0]["reply_markup"] == {"inline_keyboard": [[{"text": "Yes", "callback_data": "co:y:1:y"}]]}
    fake.fail["sendMessage"] = [refusal(400, "Bad Request: can't parse entities")]
    tg.send("5", "<b>⏳ 3 s</b>\n<i>a &lt; b</i>", ready=True)
    assert fake.calls[-1][1]["text"] == "⏳ 3 s\na < b"
    tg.send("5", "x" * 5000)
    assert len(fake.sent()[-1]["text"]) == 4096


def test_what_telegram_refuses_is_told_apart(line) -> None:
    tg, fake, slept = line
    for code, why, gone in ((403, "Forbidden: bot was blocked by the user", True), (400, "Bad Request: chat not found", True),
                            (400, "Bad Request: message is too long", False)):
        fake.fail["sendMessage"] = [refusal(code, why)] * 2
        with pytest.raises(LineError) as exc:
            tg.send("5", "hello")
        assert exc.value.gone is gone and TOKEN not in str(exc.value)
        fake.fail.clear()
    fake.fail["editMessageText"] = [refusal(400, "Bad Request: message is not modified: specified new message content …")]
    tg.edit("5", "7", "the same")  # it says that already
    fake.fail["editMessageText"] = [refusal(429, "Too Many Requests", 7)]
    with pytest.raises(LineError) as exc:
        tg.edit("5", "7", "⏳", ready=True)  # a live status is left out, not waited for
    assert exc.value.wait == 7 and slept == []
    fake.fail["editMessageText"] = [refusal(429, "Too Many Requests", 7)]
    tg.edit("5", "7", "Allowed by Boris")  # a word that has to stand there is
    assert slept == [7] and fake.sent("editMessageText")[-1]["reply_markup"] == {"inline_keyboard": []}


def test_nothing_is_whispered_in_a_group_but_said_in_the_persons_own_chat(line) -> None:
    tg, fake, _ = line
    assert tg.whisper("-5", "111", "for you") is True and fake.sent()[-1]["chat_id"] == 111
    fake.fail["sendMessage"] = [refusal(403, "Forbidden: bot can't initiate conversation with a user")]
    assert tg.whisper("-5", "222", "for you") is False
    assert tg.private("111") and not tg.private("-5") and tg.pace("-5")[0] > tg.pace("111")[0]


def test_what_comes_from_telegram_is_read_as_it_is_vouched_for(line) -> None:
    tg, _, _ = line
    tg.username = "testbot"
    m = tg.incoming(message("hi", user=ANNA, reply_to_message={"text": "the answer", "from": {"is_bot": True,
                                                                                             "username": "testbot"}}))
    assert (m.user, m.place, m.text, m.quoted, m.quoted_mine) == (str(ANNA), str(ANNA), "hi", "the answer", True)
    other = message("hi", user=ANNA)
    other["message"]["from"]["is_bot"] = True
    assert tg.incoming(other) is None and tg.incoming({"update_id": 1, "channel_post": {"text": "hi"}}) is None
    assert tg.incoming(message("hi @otherbot", chat=-5, chat_type="group")) is None
    assert tg.incoming(message("/new@testbot", chat=-5, chat_type="group")).text == "/new"
    voice = tg.incoming(message("", voice={"file_id": "v1", "file_size": 3}))
    assert voice.files[0]["kind"] == "voice" and voice.files[0]["id"] == "v1"
    assert tg.mask(f"the token is {TOKEN}") == "the token is [hidden]"
    tg.unbutton(Press("1", "5", "7", "co:s:run_1"))
