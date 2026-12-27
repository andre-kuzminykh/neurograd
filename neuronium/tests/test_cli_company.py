"""The command line of a company (NG-1301…1353), offline, through main()."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from neuronium.cli import Style, main
from neuronium.cli_company import Terminal
from neuronium.company import book

from company import employee, person


@pytest.fixture
def cli(tmp_path: Path, capsys, monkeypatch):
    """``cli("people", "add", "Anna")`` → (exit code, stdout, stderr) in a workspace of its own."""
    assert main(["init", str(tmp_path)]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    capsys.readouterr()

    def run(*args: str) -> tuple[int, str, str]:
        code = main(["-w", str(tmp_path), *args])
        out, err = capsys.readouterr()
        return code, out, err

    run.root = tmp_path  # type: ignore[attr-defined]
    return run


def js(result: tuple[int, str, str]):
    assert result[0] == 0, result[2]
    return json.loads(result[1])


def test_an_employee_from_the_command_line(cli) -> None:
    assert "no employees yet" in cli("employee")[1]
    (cli.root / "how.md").write_text("Be exact.\nAsk for the order number.", encoding="utf-8")
    code, out, err = cli("employee", "add", "Suppliers", "--does", "answers suppliers", "--tools", "files,calc",
                         "--instructions", f"@{cli.root / 'how.md'}", "--talk", "group:buying")
    assert code == 0 and out.startswith("added: Suppliers (suppliers)") and "group “buying”" in out and "employee run" in err
    e = js(cli("employee", "show", "suppliers", "--json"))
    assert e["instructions"].endswith("order number.") and e["tools"][-1] == "calc" and e["version"] == 1
    assert "Ask for the order number." in cli("employee", "show", "suppliers")[1]
    assert js(cli("employee", "set", "suppliers", "--mode", "read-only", "--learns", "yes", "--json"))["learns"] is True
    assert "off" in cli("employee", "off", "suppliers")[1] and "suppliers  Suppliers  off" in cli("employee", "list")[1]
    code, _, err = cli("employee", "run", "suppliers", "hi")
    assert code == 1 and "switched off" in err and "Traceback" not in err
    cli("employee", "on", "suppliers")
    for bad, says in ((("add", "Suppliers"), "already"), (("set", "suppliers"), "what to change"),
                      (("set", "suppliers", "--model", "gpt"), "no model"), (("show", "nobody"), "no employee"),
                      (("add", "X", "--telegram-token-env", "123:abc"), "never holds the token")):
        try:
            code, _, err = cli("employee", *bad)
        except SystemExit as exc:
            code, err = 1, str(exc)
        assert code == 1 and says in err, bad
    assert "put aside" in cli("employee", "remove", "suppliers")[1] and js(cli("employee", "list", "--json")) == []


def test_work_of_an_employee_from_the_command_line(cli) -> None:
    cli("employee", "add", "Suppliers", "--does", "answers suppliers")
    code, out, err = cli("employee", "run", "suppliers", "How much are bolts?")
    assert code == 0 and "How much are bolts?" in out
    run = re.search(r"run_[0-9a-f]{12}", err).group(0)
    assert f"employee rate {run} +" in err
    assert "How much are bolts?" in cli("employee", "runs")[1] and js(cli("employee", "runs", "suppliers", "--json"))[0]["run_id"] == run
    assert "noted" in cli("employee", "rate", run, "-", "-m", "too long")[1]
    out = cli("employee", "rate", run, "-", "-m", "shorter please")[1]
    pid = re.search(r"prop_[0-9a-f]+", out).group(0)
    assert "Answer shorter" in out and "Answer shorter" in cli("preferences", "accept", pid)[1]
    code, _, err = cli("employee", "rate", run, "wonderful")
    assert code == 1 and "cannot read the rating" in err
    doc = cli.root / "staff" / "suppliers" / "prices.md"
    doc.write_text("Bolts are 12.", encoding="utf-8")
    assert "read 1 file(s)" in cli("employee", "read", "suppliers")[1]
    cli("employee", "rate", run, "+")
    out = cli("employee", "export", "suppliers", str(cli.root / "out"))[1]
    assert "1 accepted answer(s)" in out and (cli.root / "out" / "journal.jsonl").is_file()


def test_an_output_nobody_reads_to_its_end_is_no_error(cli) -> None:
    """Regression: ``neuronium approvals | head -1`` ended with a traceback about a broken pipe."""
    for n in range(3):
        cli("employee", "add", f"Employee {n}", "--does", "x" * 200)
    src = Path(__file__).resolve().parent.parent / "src"
    env = {**os.environ, "PYTHONPATH": f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    reads, writes = os.pipe()
    os.close(reads)
    try:
        done = subprocess.run([sys.executable, "-m", "neuronium.cli", "-w", str(cli.root), "employee", "list"], env=env,
                              stdout=writes, stderr=subprocess.PIPE, text=True, timeout=60)
    finally:
        os.close(writes)
    assert done.returncode == 141 and done.stderr == ""


def test_a_draft_is_made_by_a_yes(cli, monkeypatch) -> None:
    code, out, err = cli("employee", "draft", "answers suppliers")
    assert code == 0 and "answers suppliers" in out and "not made yet" in err and "no employees yet" in cli("employee")[1]
    draft = js(cli("employee", "draft", "answers suppliers", "--json"))
    (cli.root / "e.json").write_text(json.dumps(draft), encoding="utf-8")
    assert "added" in cli("employee", "add", "--from", str(cli.root / "e.json"))[1]
    assert "added: Assistant (assistant-2)" in cli("employee", "draft", "answers buyers", "-y")[1]

    class Person(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("sys.stdin", Person("it is for the night shift\ny\n"))
    out = cli("employee", "draft", "one more")[1]
    assert out.count("(assistant-3)") == 3 and "added:" in out
    monkeypatch.setattr("sys.stdin", Person("n\n"))
    assert "not made" in cli("employee", "draft", "another")[1] and len(js(cli("employee", "list", "--json"))) == 3


def test_people_from_the_command_line(cli) -> None:
    assert "nobody yet" in cli("people")[1]
    code, out, err = cli("people", "invite", "Anna", "--role", "admin", "--days", "1")
    assert re.fullmatch(r"[A-Z2-9]{5}-[A-Z2-9]{5}\n", out) and "as admin" in err and out.strip() not in err
    assert "Anna" in cli("people", "invites")[1]
    row = js(cli("people", "invites", "--json"))[0]
    cli("people", "cancel", row["id"])
    assert "no invitation waits" in cli("people", "invites")[1]
    anna = js(cli("people", "add", "Anna", "--telegram", "111", "--groups", "sales,night", "--runs-per-day", "3", "--json"))
    assert anna["groups"] == ["night", "sales"] and anna["limits"] == {"runs_per_day": 3} and anna["role"] == "member"
    cli("people", "set", "Anna", "--role", "guest", "--slack", "T01:U01")
    listed = js(cli("people", "--json"))[0]
    assert listed["role"] == "guest" and {h["channel"] for h in listed["handles"]} == {"telegram", "slack"}
    assert "111" in cli("people")[1] and "switched off" in cli("people", "off", "Anna")[1]
    cli("employee", "add", "Suppliers", "--tools", "files")
    assert cli("people", "can", "Anna", "suppliers")[:2] == (1, "no: Your access is switched off. Ask whoever runs the "
                                                                "employees here.\n")
    cli("people", "on", "Anna"), cli("people", "set", "Anna", "--role", "member")
    assert cli("people", "can", "Anna", "suppliers")[:2] == (0, "yes\n")
    assert "asks: Anna" in cli("people", "can", "Anna", "suppliers", "fs_write", "a.txt")[1]
    assert "was not given that tool" in cli("people", "can", "Anna", "suppliers", "shell")[1]
    assert "forgotten: 0 preference(s)" in cli("people", "forget", "Anna")[1]
    assert "removed Anna" in cli("people", "remove", "Anna", "--forget")[1] and "nobody yet" in cli("people")[1]
    assert "Anna" not in cli("audit", "--limit", "500")[1]


def test_the_one_at_the_computer_can_be_somebody_the_company_knows(cli) -> None:
    cli("people", "add", "Olga", "--role", "owner", "--telegram", "111")
    pid = js(cli("people", "--json"))[0]["id"]
    assert "is Olga now" in cli("people", "me", "Olga")[1]
    cli("preferences", "add", "Answer in Russian")
    assert js(cli("audit", "--json"))[-1]["who"] == pid
    cli("people", "add", "Eve")
    assert "not an owner" in cli("people", "me", "Eve")[2]


def test_roles_tokens_and_the_record(cli) -> None:
    assert "everything" in cli("roles")[1]
    assert "buyer" in cli("roles", "set", "buyer", "--rights", "talk,act", "--tokens-per-day", "1000")[1]
    cli("roles", "remove", "buyer")
    assert "buyer" not in cli("roles")[1]
    code, out, err = cli("tokens", "add", "nightly", "report", "--role", "member", "--days", "2")
    token = out.strip()
    assert token.startswith("nrn_") and "shown this once" in err
    listed = cli("tokens")[1]
    assert "nightly report" in listed and token not in listed
    assert "revoked: nightly report" in cli("tokens", "revoke", "nightly report")[1] and "revoked" in cli("tokens")[1]
    code, _, err = cli("tokens", "add", "x")
    assert code == 1 and "for a person or has a role" in err
    out = cli("audit", "--action", "token")[1]
    assert "token.made" in out and "token.revoked" in out and "role.set" not in out and token not in out
    cli("audit", "-o", str(cli.root / "a.jsonl"))
    lines = [json.loads(x) for x in (cli.root / "a.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["action"] for x in lines] == ["role.set", "role.removed", "token.made", "token.revoked"]
    assert js(cli("audit", "--json"))[-1]["action"] == "audit.exported"


def test_ones_own_preferences(cli) -> None:
    assert "no wishes kept" in cli("preferences")[1]
    assert "Prices with VAT" in cli("preferences", "add", "Prices", "with", "VAT")[1]
    first = js(cli("preferences", "--json"))["preferences"][0]
    out = cli("preferences", "set", first["id"], "Prices without VAT")[1]
    second = re.search(r"pref_[0-9a-f]+", out).group(0)
    assert "with VAT" not in out and "Prices with VAT" in cli("preferences", "undo", second)[1]
    assert "no wishes" in cli("preferences", "remove", first["id"])[1]
    cli("preferences", "add", "x"), cli("preferences", "forget")
    assert js(cli("preferences", "--json")) == {"preferences": [], "proposals": []}


# -- a company in one file ---------------------------------------------------------------------------------------------------
COMPANY = {
    "format": book.FORMAT, "about": "An invented company.",
    "roles": {"buyer": {"rights": ["talk", "act", "approve_own"], "limits": {"runs_per_day": 50}, "note": "orders goods"}},
    "people": [{"name": "Anna", "role": "buyer", "groups": ["buying"], "handles": {"telegram": "111"}},
               {"name": "Boris", "role": "admin"}],
    "employees": [{"id": "suppliers", "name": "Sasha", "does": "answers suppliers", "instructions": ["Be exact.", "", "Ask."],
                   "tools": ["files", "memory"], "talk": ["group:buying"], "approvers": ["person:Boris", "asker"]},
                  {"id": "clerk", "name": "Kim", "reads": ["employee:suppliers"]}]}


def test_a_company_is_loaded_from_a_file_and_written_to_one(cli) -> None:
    path = cli.root / "company.json"
    path.write_text(json.dumps(COMPANY), encoding="utf-8")
    out = js(cli("company", "load", str(path), "--json"))
    assert out == {"roles": {"added": ["buyer"], "changed": [], "same": []},
                   "people": {"added": ["Anna", "Boris"], "changed": [], "same": []},
                   "employees": {"added": ["suppliers", "clerk"], "changed": [], "same": []}}
    again = js(cli("company", "load", str(path), "--json"))
    assert again["employees"]["same"] == ["suppliers", "clerk"] and again["people"]["same"] == ["Anna", "Boris"] and \
        again["roles"]["same"] == ["buyer"]
    assert js(cli("employee", "show", "suppliers", "--json"))["instructions"] == "Be exact.\n\nAsk."
    changed = {**COMPANY, "employees": [{**COMPANY["employees"][0], "mode": "read-only"}],
               "people": [{**COMPANY["people"][0], "groups": ["buying", "night"], "handles": {"telegram": "112"}}]}
    path.write_text(json.dumps(changed), encoding="utf-8")
    out = js(cli("company", "load", str(path), "--json"))
    assert out["people"]["changed"] == ["Anna"] and out["employees"]["changed"] == ["suppliers"]
    assert len(js(cli("people", "--json"))) == 2 and len(js(cli("employee", "--json"))) == 2  # nothing is removed
    cli("company", "export", "--people", "-o", str(cli.root / "again.json"))
    written = json.loads((cli.root / "again.json").read_text(encoding="utf-8"))
    assert written["employees"][0]["tools"] == ["files", "memory"] and written["employees"][0]["approvers"] == [
        "person:Boris", "asker"] and written["people"][0]["handles"] == {"telegram": "112"}
    assert js(cli("company", "load", str(cli.root / "again.json"), "--json"))["people"]["same"] == ["Anna", "Boris"]
    plain = cli("company", "export")[1]
    assert "Anna" not in plain and "112" not in plain and "suppliers" in cli("company")[1]
    assert "no work yet" in cli("company", "usage")[1]


def test_the_example_company_works_as_the_docs_say(cli) -> None:
    """NG-1302: examples/company.json with its handbook, step by step as in docs/COMPANY.md; nobody in it has an id of a
    messenger, for such an id could be a real person's."""
    examples = Path(__file__).resolve().parent.parent / "examples"
    shutil.copytree(examples / "handbook", cli.root / "handbook")
    data = json.loads((examples / "company.json").read_text(encoding="utf-8"))
    assert all("handles" not in p for p in data["people"])
    assert "2 file(s)" in cli("ingest", str(cli.root / "handbook"))[1]
    assert cli("records", "schema", "--use", "demo")[0] == 0
    assert cli("records", "import", str(examples / "records-demo.jsonl"))[0] == 0
    code, out, err = cli("company", "load", str(examples / "company.json"))
    assert code == 0 and "3 added (helpdesk, suppliers, analyst)" in out and "5 added (Olga, Sasha, Boris, Rowan, Kim)" in out, err
    assert "3 same" in cli("company", "load", str(examples / "company.json"))[1]
    said = {q: cli("people", "can", *q.split())[1].strip() for q in (
        "Kim helpdesk", "Kim suppliers", "Boris suppliers fs_write letters/a.md", "Boris helpdesk fs_write a.md",
        "Rowan analyst fs_write reports/a.md", "Rowan analyst fs_write a.md", "Sasha suppliers fs_write letters/a.md")}
    assert said["Kim helpdesk"] == "yes" and "not open to you" in said["Kim suppliers"]
    assert "Olga" in said["Boris suppliers fs_write letters/a.md"] and "Sasha" in said["Boris suppliers fs_write letters/a.md"]
    assert "Boris" not in said["Boris suppliers fs_write letters/a.md"]  # a second person allows it, never who asked
    assert "not given that tool" in said["Boris helpdesk fs_write a.md"]
    assert said["Rowan analyst fs_write reports/a.md"] == "yes"
    assert said["Rowan analyst fs_write a.md"].startswith("asks: Rowan")
    assert "Olga" in said["Sasha suppliers fs_write letters/a.md"] and "Sasha" not in said["Sasha suppliers fs_write letters/a.md"]
    code, out, err = cli("employee", "run", "helpdesk", "How much is a seat from 20 seats?")
    assert code == 0 and "[offline model]" in out, err
    assert re.fullmatch(r"[A-Z0-9]{5}-[A-Z0-9]{5}", cli("people", "invite", "--for", "Boris")[1].strip())


def test_the_example_letters_work_as_the_docs_say(cli) -> None:
    """NG-1350: examples/letters.py plays the person of docs/OWN-MODELS.md: letters to an employee, a verdict on each
    answer, the export of them, and other letters as cases of its own. The model here is the offline one: always wrong."""
    examples = Path(__file__).resolve().parent.parent / "examples"
    code, _, err = cli("employee", "add", "Inbox", "--does", "sorts customers' letters", "--instructions",
                       f"@{examples / 'letters.txt'}", "--tools", "", "--mode", "read-only")
    assert code == 0, err

    env = {**os.environ, "PYTHONPATH": f"{examples.parent / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}

    def play(*args: str) -> str:
        done = subprocess.run([sys.executable, str(examples / "letters.py"), *args], cwd=cli.root, env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)
        assert done.returncode == 0, done.stderr
        return done.stdout
    assert "3 letters: the right queue in 0, the right urgency in 0, all right in 0" in play("work", "3")
    assert "2 letters: " in play("test", "2")  # it says nothing of the answers: there is nothing to learn from them
    made = js(cli("employee", "export", "inbox", str(cli.root / "out"), "--hold-out", "0", "--json"))
    assert (made["runs"], made["verdicts"]) == (3, 3)
    fixed = [json.loads(line) for line in (cli.root / "out" / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(re.fullmatch(r"queue: \w+\nurgency: [\w ]+\nnote: .+", e["correction"]) for e in fixed)
    evals = cli.root / ".neuronium" / "staff" / "inbox" / "evals"
    evals.mkdir(parents=True, exist_ok=True)
    (evals / "letters.jsonl").write_text(play("cases", "10"), encoding="utf-8")
    cases = [json.loads(line) for line in (evals / "letters.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({c["task"] for c in cases}) == 10 and all(len(c["checks"]) == 3 for c in cases)
    assert not {c["task"] for c in cases} & {e["task"] for e in fixed}  # wordings the work never had
    assert cli("config", "set", "models.other", '{"provider": "offline"}')[0] == 0
    report = js(cli("employee", "compare", "inbox", "--model", "other", "--json"))
    assert (report["cases"], report["judged"], report["score"]) == (10, 10, {"old": 0.0, "new": 0.0})  # none was exported
    code, out, _ = cli("employee", "compare", "inbox", "--model", "other", "--exported")
    assert "13 of 13 cases judged" in out and "cases of your own: 0.00 → 0.00 on 10, judged by their checks" in out
    assert re.search(r"answers people accepted: \S+ → \S+ on 3, judged by the words they share .*no model here", out), out


@pytest.mark.parametrize("data, says", [
    ({}, "not a company file"), ({"format": book.FORMAT, "staff": []}, "not staff"),
    ({"format": book.FORMAT, "employees": {}}, None), ({"format": book.FORMAT, "employees": {"a": 1}}, "employees is a list"),
    ({"format": book.FORMAT, "employees": [{"name": "A", "model": "x"}]}, r"employees\[0\]: no model 'x'"),
    ({"format": book.FORMAT, "people": [{"role": "member"}]}, r"people\[0\]"),
    ({"format": book.FORMAT, "people": [{"name": "A", "role": "boss"}]}, r"people\[0\]: no role 'boss'"),
    ({"format": book.FORMAT, "roles": {"x": {"rights": ["fly"]}}}, r"roles\.x: no right fly"),
    ({"format": book.FORMAT, "roles": {"x": ["talk"]}}, r"roles\.x: a role is"),
])
def test_a_company_file_says_what_does_not_fit(make_company, data, says) -> None:
    c, _, _ = make_company()
    if says is None:
        assert book.load(c, c.me, data)["employees"] == {"added": [], "changed": [], "same": []}
        return
    with pytest.raises(ValueError, match=says):
        book.load(c, c.me, data)


# -- an action that waits, at the terminal --------------------------------------------------------------------------------------
class _App:
    def __init__(self, yes: bool = False) -> None:
        self.args, self.style = argparse.Namespace(yes=yes, quiet=False, json=False, verbose=0), Style(io.StringIO())


def test_the_terminal_answers_for_whoever_sits_there(make_company, capsys, monkeypatch) -> None:
    write = {"tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "x"}}]}
    c, _, _ = make_company({"loop": lambda req: req.messages[-1].content if req.messages[-1].role == "tool" else write})
    employee(c, tools=["files"])
    c.surfaces.append(Terminal(c, _App()))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert "not allowed" in c.run(c.me, "suppliers", "write").output  # nobody at the terminal: no
    c.surfaces[-1].ask.interactive, c.surfaces[-1].ask.read = True, lambda: "y\n"
    assert "wrote" in c.run(c.me, "suppliers", "write").output
    written = c.folder_of(c.employee("suppliers")) / "a.txt"
    written.unlink()
    c.surfaces[-1] = Terminal(c, _App(yes=True))
    assert "wrote" in c.run(c.me, "suppliers", "write").output
    written.unlink()
    admin = person(c, "Admin", "admin")
    c.change_employee(c.me, "suppliers", {"second_person": True})
    capsys.readouterr()

    class Admin:
        def opened(self, row) -> None:
            c.answer(admin, row["id"], yes=True)

        def closed(self, row) -> None:
            pass

    c.surfaces.append(Admin())
    assert "wrote" in c.run(c.me, "suppliers", "write").output
    assert "waits for somebody else's yes" in capsys.readouterr().err


def test_ones_wishes_go_with_ones_own_runs_from_the_terminal(cli, monkeypatch) -> None:
    """NG-1341, NG-1342: they are kept from what is said in ``chat``, with a word of it, and used in ``run`` and ``chat``."""
    from neuronium.engine import Engine

    given, run = [], Engine.run
    monkeypatch.setattr(Engine, "run", lambda self, task, **kw: given.append((task, kw.get("harness"))) or run(self, task, **kw))
    cli("run", "hello")
    assert given == [("hello", None)] and not (cli.root / ".neuronium" / "company.db").exists()  # nothing makes a company
    monkeypatch.setattr("sys.stdin", io.StringIO("always answer in English\nhello\n/exit\n"))
    assert cli("chat")[0] == 0 and given.pop()[1] is None  # without a company file it is a message like any other
    given.clear()
    cli("people", "add", "Anna")
    monkeypatch.setattr("sys.stdin", io.StringIO("always answer in English\nhello\nshorter this time: hello\n/exit\n"))
    code, _, err = cli("chat")
    kept = js(cli("preferences", "--json"))["preferences"]
    assert code == 0 and [(p["text"], p["origin"], p["surface"]) for p in kept] == [("always answer in English", "said", "cli")]
    assert f"undo: `neuronium preferences undo {kept[0]['id']}`" in err
    wishes = {"_preferences": ["always answer in English"]}
    assert given == [("hello", wishes), ("shorter this time: hello", wishes)]  # a wish alone is no task
    cli("run", "hello", "--depth", "0")
    assert given[-1][1] == {"max_depth": 0, **wishes}
