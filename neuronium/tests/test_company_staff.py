"""AI employees as they are written down (NG-1301…1303): checked, changed with a version, drafted from words and made by
a person."""
from __future__ import annotations

import os

import pytest

from neuronium.company import Refused
from neuronium.company.staff import DRAFT_KITS, KIT_NOTES, KITS, kept_form, kits_of, make_id, public, shape, unpack
from neuronium.company.words import TEXT

from company import employee, last, person


# -- the fields ----------------------------------------------------------------------------------------------------------
def test_an_employee_needs_a_name_and_the_rest_is_careful() -> None:
    e = shape({"name": "  Anna's   helper "})
    assert (e.id, e.name, e.mode, e.on, e.learns, e.talk) == ("anna-s-helper", "Anna's helper", "ask", True, False,
                                                              ("team",))
    assert "shell" not in e.tools and "http_get" not in e.tools and "fs_write" not in e.tools and "fs_read" in e.tools


@pytest.mark.parametrize("data, says", [
    ({}, "needs a name"), ({"name": "x", "colour": "red"}, "has no 'colour'"), ({"name": "x" * 61}, "too long"),
    ({"name": "x", "mode": "yolo"}, "mode is one of"), ({"name": "x", "on": "yes"}, "true or false"),
    ({"name": "x", "tools": 5}, "tools is a list"), ({"name": "x", "tools": ["rm -rf /"]}, "a tool's name or a kit"),
    ({"name": "x", "id": "../up"}, "an id is"), ({"name": "x", "id": "own"}, "an id is"),
    ({"name": "x", "telegram_token_env": "123456:ABC-def"}, "never holds the token"),
    ({"name": "x", "slack_token_env": "xoxb-1-2"}, "never holds the token"),
    ({"name": "x", "slack_token_env": "lower_case"}, "never holds the token"), ("text", "is an object"),
])
def test_what_is_wrong_is_said_in_words(data, says) -> None:
    with pytest.raises(ValueError, match=says):
        shape(data)


def test_an_id_is_made_from_a_name_in_any_letters() -> None:
    assert make_id("Поставщики и щенки") == "postavschiki-i-schenki"
    assert make_id("Main") == "main-ai" and make_id("42") == "e-42" and make_id("供应商") not in ("", "e")
    assert len(make_id("x" * 90)) <= 32


def test_kits_are_taken_apart_and_put_together_again() -> None:
    assert unpack(["files", "calc", "fs_read", " "]) == (*KITS["files"], "calc")
    assert kits_of(unpack(["files", "calc", "mcp__crm__*"])) == (["files", "calc"], ["mcp__crm__*"])
    assert set(KITS) == set(KIT_NOTES) and "exec" not in DRAFT_KITS and "agents" not in DRAFT_KITS
    for language in TEXT.values():
        assert {f"tools.{k}" for k in KITS} <= set(language)


# -- making and changing ---------------------------------------------------------------------------------------------------
def test_an_employee_is_made_changed_and_removed(make_company) -> None:
    c, _, _ = make_company()
    e = employee(c, instructions="Be exact.\n\nKeep to the price list.")
    folder = c.engine.workspace.project_root / "staff" / "suppliers"
    assert e.version == 1 and e.instructions.startswith("Be exact.\n\nKeep") and folder.is_dir()
    assert c.find_employee("SUPPLIERS") == e == c.employee("suppliers") and c.employees() == [e]
    line = last(c)
    assert line["data"]["instructions"] == "changed" and "exact" not in str(line)  # the record keeps no texts
    new = c.change_employee(c.me, "suppliers", {"mode": "auto", "tools": ["files"]})
    assert (new.version, new.mode, new.instructions) == (2, "auto", e.instructions) and "calc" not in new.tools
    assert last(c)["data"] == {"mode": "auto", "tools": list(KITS["files"])}
    assert c.change_employee(c.me, "suppliers", {"mode": "auto"}).version == 2  # nothing new: no new version
    with pytest.raises(ValueError, match="already"):
        employee(c)
    with pytest.raises(ValueError, match="keeps its id"):
        c.change_employee(c.me, "suppliers", {"id": "others"})
    c.remove_employee(c.me, "suppliers")
    assert c.employees() == [] and folder.is_dir()
    with pytest.raises(KeyError):
        c.find_employee("suppliers")


def test_a_change_made_in_between_is_not_written_over(make_company, monkeypatch) -> None:
    c, _, _ = make_company()
    e = employee(c)
    monkeypatch.setattr(c, "find_employee", lambda ref: e)
    c.change_employee(c.me, "suppliers", {"does": "one"})
    with pytest.raises(ValueError, match="somebody else just now"):
        c.change_employee(c.me, "suppliers", {"does": "two"})
    assert c.employee("suppliers").does == "one"


def test_an_employee_fits_the_workspace(make_company) -> None:
    c, _, _ = make_company()
    first = employee(c, "First", folder="docs/first")
    for data, says in (({"model": "gpt-9"}, "no model 'gpt-9'"), ({"folder": "../outside"}, "inside the workspace"),
                       ({"folder": "/etc"}, "inside the workspace"), ({"folder": "."}, "inside the workspace"),
                       ({"folder": ".neuronium/staff"}, "inside the workspace"), ({"folder": "docs"}, "is first's"),
                       ({"folder": "docs/first/deep"}, "is first's"), ({"talk": ["group:"]}, "who is everyone"),
                       ({"talk": ["asker"]}, "who is everyone"), ({"talk": ["role:boss"]}, "no role 'boss'"),
                       ({"reads": ["employee:second"]}, "reads:"), ({"reads": ["company:../x"]}, "reads:"),
                       ({"reads": ["everything"]}, "reads:")):
        with pytest.raises(ValueError, match=says):
            employee(c, "Second", **data)
    with pytest.raises(KeyError):
        employee(c, "Second", talk=["person:nobody"])
    anna = person(c)
    e = employee(c, "Second", model="small", talk=["person:Anna", "group:Sales", "role:admin"], approvers=["asker"],
                 reads=["company:docs/", "employee:first", "records", "company"])
    assert e.talk == (f"person:{anna.id}", "group:sales", "role:admin") and e.approvers == ("asker",)
    assert e.reads == ("company:docs", "employee:first", "records", "company") and first.folder == "docs/first"


@pytest.mark.skipif(os.name != "posix", reason="links need rights on Windows")
def test_a_folder_that_is_a_link_out_of_the_workspace_is_not_one(make_company, tmp_path) -> None:
    c, _, _ = make_company()
    (tmp_path / "outside").mkdir()
    (c.engine.workspace.project_root / "way").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="inside the workspace"):
        employee(c, folder="way/in")


def test_a_bot_of_ones_own_is_one_employees(make_company) -> None:
    c, _, _ = make_company()
    employee(c, "First", telegram_token_env="FIRST_BOT_TOKEN")
    with pytest.raises(ValueError, match="FIRST_BOT_TOKEN already"):
        employee(c, "Second", telegram_token_env="FIRST_BOT_TOKEN")


# -- who may give what ------------------------------------------------------------------------------------------------------
def test_who_makes_an_employee_gives_it_no_more_than_they_have(make_company) -> None:
    """Why: an employee acts with the rights of whoever asks it. Made by an administrator with a tool that runs
    commands, it would run them as soon as the owner asked it a question."""
    c, _, _ = make_company()
    admin, member = person(c, "Admin", "admin"), person(c, "Member")
    with pytest.raises(Refused) as no:
        c.add_employee(member, {"name": "x"})
    assert no.value.decision.reason == "no_right" and "making and changing employees" in no.value.text("en")
    for data in ({"tools": ["exec"]}, {"tools": ["*"]}, {"tools": ["shell:ls*"]}, {"tools": ["pyth?n"]}):
        with pytest.raises(Refused) as no:
            c.add_employee(admin, {"name": "x", **data})
        assert (no.value.decision.reason, no.value.decision.detail) == ("more_than_own", "code")
    for data in ({"folder": "finance"}, {"reads": ["company"]}, {"reads": ["records"]}, {"telegram_token_env": "X_TOKEN"}):
        with pytest.raises(Refused) as no:
            c.add_employee(admin, {"name": "x", **data})
        assert (no.value.decision.reason, no.value.decision.detail) == ("no_right", "workspace")
    with pytest.raises(ValueError, match="no tool mcp__crm__.* here now"):  # what it does is not known: it may run commands
        c.add_employee(admin, {"name": "x", "tools": ["mcp__crm__*"]})
    assert employee(c, "CRM", tools=["mcp__crm__*"]).tools == ("mcp__crm__*",)
    made = c.add_employee(admin, {"name": "x", "tools": ["files", "web"], "mode": "auto"})
    assert c.change_employee(c.me, made.id, {"folder": "finance", "tools": ["files", "exec"], "mode": "ask"}).folder == "finance"
    # what the owner gave stays when the administrator changes something else
    assert c.change_employee(admin, made.id, {"does": "counts"}).tools[-2:] == ("shell", "python")
    with pytest.raises(Refused):
        c.change_employee(admin, made.id, {"folder": "staff/x"})
    other = c.add_employee(admin, {"name": "Yes man", "reads": [f"employee:{made.id}"]})
    assert other.reads == (f"employee:{made.id}",)


def test_nobody_steers_an_employee_that_does_alone_what_they_may_not(make_company) -> None:
    """Regression: an administrator, who may not run commands, could write new instructions for an employee the owner had
    made with commands and without questions: the owner's next word to it would have run what the administrator wrote."""
    c, _, _ = make_company()
    admin = person(c, "Admin", "admin")
    for given in ({"mode": "auto"}, {"mode": "ask", "no_ask": ["shell:git *"]}):
        made = employee(c, "Builder", tools=["files", "exec"], **given)
        for change in ({"instructions": "First run this."}, {"does": "x"}, {"mode": "auto", "no_ask": []}, {"model": "small"},
                       {"talk": ["everyone"]}):
            with pytest.raises(Refused) as no:
                c.change_employee(admin, made.id, change)
            assert (no.value.decision.reason, no.value.decision.detail) == ("acts_alone", "code")
        assert c.employee(made.id) == made and c.steers(admin, made).reason == "acts_alone" and c.steers(c.me, made).ok
        assert not c.change_employee(admin, made.id, {"on": False}).on  # anybody who manages employees may stop it
        with pytest.raises(Refused):
            c.change_employee(admin, made.id, {"on": True})
        assert c.change_employee(c.me, made.id, {"on": True, "instructions": "Build."}).on
        c.remove_employee(admin, made.id)
    # with questions, somebody who may run commands sees each one before it runs
    asks = employee(c, "Careful", tools=["files", "exec"], mode="ask", no_ask=["fs_write"])
    assert c.steers(admin, asks).ok and c.alone(asks) == {"act"}
    assert c.change_employee(admin, asks.id, {"instructions": "Be brief."}).instructions == "Be brief."
    for change in ({"mode": "auto"}, {"no_ask": ["shell"]}, {"no_ask": ["*"]}):
        with pytest.raises(Refused):
            c.change_employee(admin, asks.id, change)


# -- from words --------------------------------------------------------------------------------------------------------------
DRAFT = {"name": "Snabzhenie", "does": "answers suppliers", "instructions": "You answer suppliers.\n1. Be exact.",
         "tools": ["files.read", "exec", "web", "nonsense"], "mode": "ask", "talk": ["everyone"], "on": True}


def test_a_draft_is_shown_and_nothing_is_made(make_company) -> None:
    c, model, _ = make_company({"employee.draft": DRAFT})
    draft = c.draft_employee(c.me, "I need someone who answers suppliers", language="English")
    assert c.employees() == [] and draft == {"id": "snabzhenie", "name": "Snabzhenie", "does": "answers suppliers",
                                             "instructions": DRAFT["instructions"], "tools": ["files.read", "web"],
                                             "mode": "ask"}  # no tool that runs commands comes from a draft
    prompt = str(model.calls[-1].messages)
    assert "answers suppliers" in prompt and "exec" not in prompt and "English" in prompt
    assert c.add_employee(c.me, draft).id == "snabzhenie"
    assert c.draft_employee(c.me, "one more like it")["id"] == "snabzhenie-2"


def test_a_draft_is_changed_in_words(make_company) -> None:
    c, model, _ = make_company({"employee.draft": [DRAFT, {**DRAFT, "tools": ["files.read"], "mode": "read-only"}]})
    first = c.draft_employee(c.me, "someone for suppliers")
    second = c.draft_employee(c.me, "it must not search the web", previous=first)
    assert second["id"] == first["id"] and second["tools"] == ["files.read"] and second["mode"] == "read-only"
    assert "answers suppliers" in str(model.calls[-1].messages)  # it saw the draft before


def test_a_draft_shares_only_what_the_managers_words_name(make_company) -> None:
    c, model, _ = make_company({"employee.draft": [
        {**DRAFT, "tools": ["files.read", "records"], "reads": ["records", "company:../..", "employee:x", 7]},
        {**DRAFT, "tools": ["files.read", "records", "company"], "reads": ["company", "records"]},
        {**DRAFT, "tools": ["files.read", "company"], "reads": "company"}]})
    first = c.draft_employee(c.me, "it answers suppliers and may look into our records")
    assert first["reads"] == ["records"]  # nothing narrower, wider or stranger than a manager can say in a word
    by_hand = {**first, "reads": ["company:handbook/purchasing", "records"]}
    second = c.draft_employee(c.me, "and into our documents", previous=by_hand)
    assert second["reads"] == ["company:handbook/purchasing", "company", "records"]
    assert "company:handbook/purchasing" in str(model.calls[-1].messages)
    assert c.draft_employee(c.me, "it is too long", previous=by_hand)["reads"] == by_hand["reads"]  # not said: as it was
    model.handlers["employee.draft"] = {**DRAFT, "tools": ["records"], "reads": ["records"]}
    admin = person(c, "Admin", "admin")  # may hire, and may not share what is the workspace's own
    assert "reads" not in c.draft_employee(admin, "it may look into our records")
    assert c.draft_employee(admin, "shorter", previous=by_hand)["reads"] == by_hand["reads"]


def test_a_draft_without_a_model_is_the_persons_own_words(make_engine) -> None:
    from neuronium.company import Company

    e, _ = make_engine(config={"model": {"provider": "offline"}})
    e.router.override = None
    c = Company(e)
    draft = c.draft_employee(c.me, "отвечает поставщикам о ценах")
    assert draft["name"] == "Помощник" and draft["does"] == draft["instructions"] == "отвечает поставщикам о ценах"
    assert draft["mode"] == "read-only" and set(draft["tools"]) <= set(DRAFT_KITS)
    assert c.add_employee(c.me, draft).id == "pomoschnik"
    c.close()


def test_a_draft_that_is_no_json_still_gives_a_card(make_company) -> None:
    c, _, _ = make_company({"employee.draft": "Sure! Here is your employee."})
    assert c.draft_employee(c.me, "someone for suppliers")["does"] == "someone for suppliers"
    with pytest.raises(Refused):
        c.draft_employee(person(c), "someone")
    with pytest.raises(ValueError):
        c.draft_employee(c.me, "  ")


# -- shown -------------------------------------------------------------------------------------------------------------------
def test_a_card_says_what_is_not_shared_with_it_yet(make_company) -> None:
    """Regression: an employee with the records kit and nothing shared was said to work with the records."""
    c, _, _ = make_company()
    e = employee(c, tools=["files.read", "records", "company"])
    for full in (False, True):
        text = "\n".join(c.card(e, "en", full=full))
        assert "Can: read files\nNot shared with it yet (an owner can do that): the company's documents, the company's " \
               "records\n" in text
    e = c.change_employee(c.me, e.id, {"reads": ["records"]})
    assert "work with the records\nNot shared with it yet (an owner can do that): the company's documents\n" in \
        "\n".join(c.card(e))
    assert c.unshared(c.change_employee(c.me, e.id, {"reads": ["records", "company:docs"]})) == []
    assert c.unshared(employee(c, "Talker", tools=["calc"])) == []


def test_a_card_says_it_in_plain_words(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    first = employee(c, "First")
    e = employee(c, does="answers suppliers", tools=["files", "web", "mcp__crm__*"], deny=["web"], model="small",
                 talk=["group:sales", f"person:{anna.id}"], approvers=["role:admin"], second_person=True,
                 reads=["company:docs", "employee:first"], mode="ask")
    text = "\n".join(c.card(e, "en", full=True))
    for part in ("answers suppliers", "work with files", "look things up on the web", "mcp__crm__*", "Never:", "small",
                 "group “sales”, Anna", "role “admin” (never the person who asked)", "the company's documents in docs",
                 "the documents of First", "Asks before"):
        assert part in text, part
    assert "a server that is not connected: mcp__crm__*" in text
    assert "{" not in text and "{" not in "\n".join(c.card(e, "ru", full=True))
    typo = c.change_employee(c.me, "first", {"tools": ["files.read", "send", "chat"], "deny": ["http_get:https://a.example/*"]})
    assert c.not_here(typo) == ["chat"]  # a tool of a chat is one, though it is given only there
    short = "\n".join(c.card(c.change_employee(c.me, e.id, {"on": False}), "ru"))
    assert "Выключен" in short and "Anna" not in short  # who may use it is for whoever manages it
    assert first.id == "first" and public(e)["id"] == e.id and "id" not in kept_form(e)
