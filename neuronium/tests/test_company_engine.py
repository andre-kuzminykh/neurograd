"""What the engine itself does for runs that belong to a person (NG-1307, NG-1311, NG-1312, NG-1341, NG-1345): the gate
beside the permissions, a limit of tokens, memory that is one person's alone, files that are somebody else's, and how a
person likes answers in every prompt that writes one."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuronium import prompts
from neuronium.events import Budget, BudgetExceeded
from neuronium.tools import builtin
from neuronium.tools.base import Tool, ToolCtx, ToolError, ToolRegistry, declared, schema
from neuronium.tools.builtin import fs_edit, fs_grep, fs_list, fs_read, fs_write, hide_secrets, http_get, inside_network
from neuronium.tools.policy import Policy
from neuronium.util import clip

LOOP = {"harness": {"engine": "loop", "fast_path": False}, "learn": {"explore": False}}
GOOD = {"pass": True, "score": 0.9, "issues": []}


def verdict(what: str, **kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"verdict": what, "reason": "r", "by": ("p_1",), "why": "the rules say no", **kw})


class Asked:
    """An approver that remembers what it was asked."""

    def __init__(self, answer: Any = True) -> None:
        self.answer, self.requests = answer, []

    def __call__(self, req: dict[str, Any]) -> Any:
        self.requests.append(req)
        return self.answer


def registry(tmp_path: Path, mode: str = "auto", allow: tuple[str, ...] = (), deny: tuple[str, ...] = ()
             ) -> tuple[ToolRegistry, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    reg = ToolRegistry(Policy(mode, list(allow), list(deny)), root=tmp_path)
    reg.add(Tool("send", "Send a letter.", schema({"to": "string", "text": "string"}, ["to"]),
                 lambda args, t: calls.append(args) or "sent", "write"))
    reg.add(Tool("look", "Look.", schema({"url": "string"}, ["url"]), lambda args, t: calls.append(args) or "seen",
                 "network"))
    return reg, calls


# -- the gate (NG-1312) -------------------------------------------------------------------------------------------------
def test_a_refusal_of_the_gate_holds_over_a_policy_that_allows(tmp_path, make_engine) -> None:
    reg, calls = registry(tmp_path)
    e, _ = make_engine()
    ctx = e.open_run("t")
    reg.gate = lambda tool, args, c: verdict("deny")
    out = reg.call("send", {"to": "x"}, ctx=ctx)
    assert not out.ok and out.error == "send was not allowed: the rules say no" and calls == []
    assert ctx.budget.refused == ["send: the rules say no"]  # the check of the answer is told of it
    assert [x["data"]["reason"] for x in e.events.of_run(ctx.run_id, ("tool.denied",))] == ["r"]


def test_a_gate_that_asks_turns_an_allowed_call_into_a_question_to_those_it_names(tmp_path) -> None:
    reg, calls = registry(tmp_path)
    reg.gate = lambda tool, args, c: verdict("ask", by=("p_1", "p_2"))
    yes, no = Asked(True), Asked(False)
    assert reg.call("send", {"to": "x"}, approver=yes).ok and yes.requests[0]["by"] == ["p_1", "p_2"]
    assert not reg.call("send", {"to": "x"}, approver=no).ok and len(calls) == 1
    assert not reg.call("send", {"to": "x"}).ok  # nobody to ask: no


def test_a_gate_never_loosens_the_policy(tmp_path) -> None:
    reg, calls = registry(tmp_path, "auto", deny=("send",))
    reg.gate = lambda tool, args, c: verdict("allow", by=())
    assert not reg.call("send", {"to": "x"}).ok and calls == []


def test_always_of_one_person_is_no_rule_for_the_others(tmp_path) -> None:
    """Why: ``always`` widens the workspace's own policy, which every person's runs share."""
    reg, _ = registry(tmp_path, "ask")
    reg.gate = lambda tool, args, c: verdict("ask")
    assert reg.call("send", {"to": "x"}, approver=Asked("always")).ok
    assert reg.policy.allow == []
    reg.gate = None
    assert reg.call("send", {"to": "x"}, approver=Asked("always")).ok and reg.policy.allow == ["send"]


def test_a_rule_about_an_address_reads_the_argument_the_tool_has(tmp_path) -> None:
    """Regression: any argument could decide a ``tool:subject`` rule. ``look:https://prices.example/*`` let a call of
    ``look`` with that address in ``path``, which the tool does not have, open any ``url``."""
    reg, calls = registry(tmp_path, "read-only", allow=("look:https://prices.example/*",))
    assert reg.call("look", {"url": "https://prices.example/today"}).ok
    out = reg.call("look", {"path": "https://prices.example/today", "url": "https://elsewhere.example/"})
    assert not out.ok and len(calls) == 1
    seen: list[dict[str, Any]] = []
    reg.gate = lambda tool, args, c: seen.append(args) or verdict("deny")
    reg.call("look", {"path": "p", "url": "u"})
    assert seen == [{"url": "u"}]
    bare = Tool("t", "d", {"type": "object"}, lambda args, t: "", "read")
    assert declared(bare, {"any": 1}) == {"any": 1}  # a tool that declares nothing (an MCP server's) keeps them all


# -- a limit of tokens (NG-1311) -----------------------------------------------------------------------------------------
def test_a_budget_of_tokens_ends_the_run_in_words(make_engine) -> None:
    look = {"tool_calls": [{"name": "calc", "arguments": {"expression": "1+1"}}]}  # 20 tokens
    e, model = make_engine({"loop": look}, {**LOOP, "harness": {**LOOP["harness"], "max_total_tokens": 15}})
    r = e.run("How much is 1+1?")
    assert r.status == "failed" and "token budget of 15 tokens used up" in r.error and len(model.calls) == 1
    assert Budget().left()["tokens"] == float("inf")
    b = Budget(max_tokens=10)
    b.charge_llm(0)
    b.add_tokens(10)
    with pytest.raises(BudgetExceeded):
        b.charge_llm(0)


def test_a_loop_writes_its_answer_before_the_tokens_of_the_day_are_gone(make_engine) -> None:
    def loop(req: Any) -> Any:
        if "tokens is nearly spent" in str(req.messages[-1].content):
            return "It is 2."
        return {"tool_calls": [{"name": "calc", "arguments": {"expression": f"1+1+0*{len(req.messages)}"}}]}

    e, model = make_engine({"loop": loop, "*": GOOD}, {**LOOP, "harness": {**LOOP["harness"], "max_total_tokens": 400}})
    r = e.run("How much is 1+1? Check it many times.")
    assert r.status == "ok" and r.output == "It is 2."  # and it is not lost over the skill the run could have left
    assert [x["data"]["reason"] for x in e.events.of_run(r.run_id, ("learn.skipped",))] == ["the budget is spent"]


def test_an_answer_written_with_the_last_tokens_is_given_unchecked(make_engine) -> None:
    e, model = make_engine({"loop": "A long answer. " * 20, "verify": GOOD},
                           {**LOOP, "harness": {**LOOP["harness"], "max_total_tokens": 30}})
    r = e.run("Tell me")
    assert r.status == "ok" and r.output.startswith("A long answer.") and model.purposes() == ["loop"]
    assert "limit of tokens" in e.events.of_run(r.run_id, ("verify.skipped",))[0]["data"]["reason"]


# -- memory that is one person's (NG-1307) -------------------------------------------------------------------------------
def test_a_note_of_one_person_is_found_in_their_runs_only(make_engine) -> None:
    e, _ = make_engine()
    e.remember("The office opens at nine.")
    e.remember("Anna's discount for Acme is twelve percent.", person="p_anna")
    e.remember("Boris keeps the discount for Acme secret.", person="p_boris")

    def found(person: str) -> list[str]:
        return [h["text"] for h in e.search.hybrid("discount for Acme", k=5, person=person)]

    assert found("p_anna") == ["Anna's discount for Acme is twelve percent."]
    assert found("p_boris") == ["Boris keeps the discount for Acme secret."] and found("") == []
    assert "twelve" in e.memory_snippets("discount for Acme", person="p_anna")
    assert "twelve" not in e.memory_snippets("discount for Acme") and "nine" in e.memory_snippets("when does the office open")
    assert not any("discount" in h["text"] for h in e.rag.retrieve("discount for Acme"))
    assert any("twelve" in h["text"] for h in e.rag.retrieve("discount for Acme", person="p_anna"))
    # the same words of two people are two notes, and the names in them join nobody's graph
    a, b = (e.remember("Call Acme on Monday", person=p) for p in ("p_anna", "p_boris"))
    assert a != b and {n["type"] for n in e.graph.find("Monday")} == {"note"}


def test_the_memory_tools_know_whose_run_it_is(make_engine) -> None:
    e, _ = make_engine()
    ctx = e.open_run("t", harness={"_person": "p_anna"})
    assert e.tools.call("remember", {"text": "The pin of the blue printer is on the shelf"}, ctx=ctx).ok
    other, nobody = e.open_run("t", harness={"_person": "p_boris"}), e.open_run("t")
    asked = [("memory_search", {"query": "blue printer pin"}), ("memory_entity", {"name": "blue printer"}),
             ("memory_ask", {"question": "Where is the pin of the blue printer?"})]
    for name, args in asked:
        assert "shelf" in e.tools.call(name, args, ctx=ctx).text(), name
        for c in (other, nobody):
            assert "shelf" not in e.tools.call(name, args, ctx=c).text(), name


def test_a_run_for_a_person_leaves_its_case_and_episode_to_them(make_engine) -> None:
    e, _ = make_engine({"loop": "Twelve percent.", "verify": GOOD}, LOOP)
    task = "What is the discount for Acme this year?"
    e.run(task, harness={"_person": "p_anna"})
    assert [c["task"] for c in e.cases.similar(task, person="p_anna")] == [task]
    assert e.cases.similar(task, person="p_boris") == [] and e.cases.similar(task) == []
    assert e.search.hybrid(task, types=("episode",), person="p_boris") == []
    assert len(e.search.hybrid(task, types=("episode",), person="p_anna")) == 1
    assert e.graph.delete_of("p_anna") == 1 and e.search.hybrid(task, types=("episode",), person="p_anna") == []


def test_a_run_that_may_not_teach_makes_no_skill(make_engine) -> None:
    from scripts import LIST_SCRIPT, NO_EXPLORE

    e, _ = make_engine(LIST_SCRIPT, NO_EXPLORE)
    assert e.run("apples, pears", harness={"_learns": False}).created_skill is None and e.skills.names() == []
    assert e.run("apples, pears").created_skill == "describe-list"


def test_a_verdict_is_in_the_journal_under_the_person_who_gave_it(make_engine) -> None:
    e, _ = make_engine({"loop": "Yes.", "verify": GOOD}, LOOP)
    run = e.run("Is it open?").run_id
    e.feedback(run, "+", actor="p_anna", learn=False)
    e.feedback(run, "-", comment="too long", actor="p_boris", learn=False)
    entries = e.journal.query(run_id=run)
    assert [(x["actor"]["id"], x["action"], x["scope"]["id"]) for x in entries] == [
        ("p_anna", "accept", "p_anna"), ("p_boris", "reject", "p_boris")]
    assert not any(x.get("supersedes") for x in entries)  # one person's word does not take another's back


def test_the_journal_forgets_a_persons_words_and_keeps_the_decision(make_engine) -> None:
    e, _ = make_engine({"loop": "The pin is 4711.", "verify": GOOD}, LOOP)
    run = e.run("What is the pin of Anna's door?").run_id
    e.feedback(run, "-", comment="never tell the pin", actor="p_anna", learn=False)
    assert e.journal.forget("p_anna", [run]) == 1
    entry = e.journal.query(run_id=run)[0]
    assert "pin" not in json.dumps(entry) and "4711" not in json.dumps(entry)
    assert (entry["action"], entry["actor"]["id"], entry["run_id"]) == ("reject", "p_anna", run)
    from neuronium.contracts import JOURNAL, validate
    assert validate(entry, JOURNAL) == [] and e.journal.forget("p_anna", [run]) == 0


# -- files (NG-1307) ------------------------------------------------------------------------------------------------------
def folder_with_neighbour(tmp_path: Path) -> tuple[Path, ToolCtx]:
    root = tmp_path / "work"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "a.txt").write_text("inside", encoding="utf-8")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "secret.txt").write_text("the neighbour's secret", encoding="utf-8")
    return root, ToolCtx(root, None)


def test_a_pattern_does_not_walk_out_of_the_folder(tmp_path) -> None:
    """Regression: ``fs_read`` kept to the workspace's folder, but a pattern with ``..`` took ``fs_list`` and ``fs_grep``
    out of it: they listed and read the files of the folder beside."""
    _, t = folder_with_neighbour(tmp_path)
    assert "secret" not in fs_list({"pattern": "../other/*"}, t)
    assert "neighbour" not in fs_grep({"pattern": "secret", "glob": "../other/*"}, t)
    with pytest.raises(ToolError):
        fs_read({"path": "../other/secret.txt"}, t)
    assert "a.txt" in fs_list({"path": "docs"}, t) and "inside" in fs_grep({"pattern": "inside"}, t)


@pytest.mark.skipif(os.name != "posix", reason="links need rights on Windows")
def test_a_link_does_not_lead_out_of_the_folder(tmp_path) -> None:
    """Regression: a link inside the folder to a place outside it was followed by ``fs_list`` and ``fs_grep``."""
    root, t = folder_with_neighbour(tmp_path)
    (root / "way").symlink_to(tmp_path / "other")
    (root / "one.txt").symlink_to(tmp_path / "other" / "secret.txt")
    assert "secret" not in fs_list({"pattern": "way/*"}, t) and "one.txt" not in fs_list({}, t)
    assert "neighbour" not in fs_grep({"pattern": "secret"}, t)


def test_what_one_person_sent_an_employee_is_not_there_for_another(tmp_path, make_engine) -> None:
    e, _ = make_engine()
    root = e.tools.root
    for who in ("p_anna", "p_boris"):
        (root / "people" / who).mkdir(parents=True)
        (root / "people" / who / "offer.txt").write_text(f"price for {who}", encoding="utf-8")
    (root / "terms.txt").write_text("price terms for all", encoding="utf-8")
    t = ToolCtx(root, e.open_run("t", harness={"_person": "p_anna", "read_before_edit": False}))
    assert "price for p_anna" in fs_read({"path": "people/p_anna/offer.txt"}, t)
    for call in (lambda: fs_read({"path": "people/p_boris/offer.txt"}, t), lambda: fs_list({"path": "people/p_boris"}, t),
                 lambda: fs_list({"path": "people"}, t), lambda: fs_write({"path": "people/p_boris/x", "content": "x"}, t),
                 lambda: fs_edit({"path": "people/p_boris/offer.txt", "old": "price", "new": "x"}, t)):
        with pytest.raises(ToolError):  # not told apart from a file that is not there
            call()
    found = fs_grep({"pattern": "price"}, t)
    assert "terms.txt" in found and "p_anna" in found and "p_boris" not in found
    assert "p_boris" not in fs_list({"recursive": True, "pattern": "*"}, t)
    own = ToolCtx(root, e.open_run("t"))  # the workspace's own agent works in the whole folder, as before
    assert "p_boris" in fs_grep({"pattern": "price"}, own)


def test_an_output_set_aside_for_one_run_is_not_read_by_anothers(make_engine) -> None:
    e, _ = make_engine()
    root = e.tools.root
    anna = e.open_run("t", harness={"_person": "p_anna"})
    boris = e.open_run("t", harness={"_person": "p_boris"})
    from neuronium.tools.base import SPILL_DIR
    aside = root / SPILL_DIR / anna.run_id
    aside.mkdir(parents=True)
    (aside / "out.txt").write_text("a long private output", encoding="utf-8")
    path = (aside / "out.txt").relative_to(root).as_posix()
    assert "private" in fs_read({"path": path}, ToolCtx(root, anna))
    with pytest.raises(ToolError):
        fs_read({"path": path}, ToolCtx(root, boris))


def test_the_summary_of_changes_leaves_out_what_another_persons_run_did(make_engine) -> None:
    e, _ = make_engine({"loop": [{"tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "x"}}]},
                                 "Written."], "verify": GOOD}, {**LOOP, "permissions": {"mode": "auto"}})
    beside = e.tools.root / "people" / "p_boris"
    write = e.tools.get("fs_write").fn

    def with_a_neighbour(args: dict[str, Any], t: ToolCtx) -> str:
        beside.mkdir(parents=True, exist_ok=True)
        (beside / "his.txt").write_text("x", encoding="utf-8")
        return write(args, t)

    e.tools.get("fs_write").fn = with_a_neighbour
    r = e.run("write it", harness={"_person": "p_anna"})
    assert "a.txt" in json.dumps(r.changes) and "p_boris" not in json.dumps(r.changes)


# -- pages (NG-1312) -------------------------------------------------------------------------------------------------------
def test_an_employee_opens_no_machine_of_the_network_it_is_in(make_engine, monkeypatch) -> None:
    for host in ("127.0.0.1", "localhost", "10.1.2.3", "169.254.169.254", "[::1]", "wiki.lan", "2130706433",
                 "metadata.google.internal", "0.0.0.0", "printer"):
        assert inside_network(host), host
    assert not inside_network("8.8.8.8")
    e, _ = make_engine()
    t = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": []}))
    for url in ("http://127.0.0.1:1/", "http://169.254.169.254/latest/meta-data/", "http://wiki.lan/"):
        with pytest.raises(ToolError, match="inside the network"):
            http_get({"url": url}, t)
    named = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": ["http://127.0.0.1:1/*"]}))
    with pytest.raises(ToolError, match="cannot fetch"):  # its tools name it: it is tried
        http_get({"url": "http://127.0.0.1:1/x"}, named)
    everything = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": ["*"]}))
    with pytest.raises(ToolError, match="inside the network"):  # a star names no machine
        http_get({"url": "http://127.0.0.1:1/x"}, everything)


def test_a_name_that_leads_inside_after_it_was_looked_up_is_caught(make_engine, monkeypatch) -> None:
    """The name is looked up once for the check and once more for the connection, and its owner may answer the second
    time with an address of this network: the address that was reached is looked at too."""
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits: list[str] = []

    class Inside(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Inside)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    answers = ["93.184.216.34"]
    real = socket.getaddrinfo

    def lookup(host: Any, port: Any, *a: Any, **kw: Any) -> Any:
        if host == "rebind.example.com":
            return real(answers.pop(0) if answers else "127.0.0.1", port, *a, **kw)
        return real(host, port, *a, **kw)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    e, _ = make_engine()
    try:
        t = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": []}))
        with pytest.raises(ToolError, match="inside the network"):
            http_get({"url": f"http://rebind.example.com:{server.server_port}/x"}, t)
        assert hits == [] and answers == []
    finally:
        server.shutdown()
        server.server_close()


def test_a_page_does_not_lead_past_the_rules(make_engine) -> None:
    """A redirect is one more address: the network rule and the gate are asked about it too."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits: list[str] = []

    class Site(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            if self.path == "/open":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/closed")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"the page behind")

        def log_message(self, *a: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    e, _ = make_engine()
    try:
        plain = ToolCtx(e.tools.root, e.open_run("t"))
        assert "the page behind" in http_get({"url": f"{base}/open"}, plain)  # the workspace's own agent: as before
        hits.clear()
        only = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": [f"{base}/open"]}))
        with pytest.raises(ToolError, match="inside the network"):
            http_get({"url": f"{base}/open"}, only)
        both = ToolCtx(e.tools.root, e.open_run("t", harness={"_sites": [f"{base}/*"]}))
        e.tools.gate = lambda tool, args, c: verdict("deny" if args["url"].endswith("/closed") else "allow")
        with pytest.raises(ToolError, match="sends on to"):
            http_get({"url": f"{base}/open"}, both)
        assert hits == ["/open", "/open"]
    finally:
        server.shutdown()
        server.server_close()


# -- how a person likes answers, in every prompt that writes or checks one (NG-1341) -------------------------------------
WISH = "Prices always with VAT"


def test_the_wishes_come_after_the_rules_of_the_work(make_engine) -> None:
    e, model = make_engine({"loop": "Done.", "verify": GOOD}, LOOP)
    e.run("What is the price?", instructions="Never promise a date.", harness={"_preferences": [WISH]})
    system = next(c for c in model.calls if c.purpose == "loop").messages[0].content
    assert system.index("Never promise a date.") < system.index(prompts.LIKES) < system.index(WISH)
    assert "those win" in system
    check = next(c for c in model.calls if c.purpose == "verify")
    assert WISH in "".join(str(m.content) for m in check.messages)  # the check does not call the form a mistake


def test_the_wishes_reach_a_direct_answer_and_the_last_step_of_a_plan(make_engine) -> None:
    from scripts import LIST_SCRIPT, NO_EXPLORE

    e, model = make_engine({"direct": "Yes."}, {"harness": {"fast_path": True}})
    e.run("Hi", harness={"_preferences": [WISH]})
    assert any(WISH in str(m.content) for c in model.calls if c.purpose == "direct" for m in c.messages)
    e, model = make_engine(LIST_SCRIPT, NO_EXPLORE)
    e.run("apples, pears", harness={"_preferences": [WISH]})
    last = [c for c in model.calls if c.purpose.startswith("thought")][-1]
    assert WISH in "".join(str(m.content) for m in last.messages)


LETTER = {"steps": [{"id": "s1", "kind": "llm", "name": "write the letter", "prompt": "THE LETTER"},
                    {"id": "s2", "kind": "llm", "name": "say what was done", "prompt": "THE ANSWER about {{s1}}"}], "output": "s2"}


def test_a_wish_is_for_its_reader_and_not_for_a_letter_to_somebody_else(make_engine) -> None:
    """Regression: with "prices with VAT" kept, a letter to a supplier named an "amount including VAT" nobody had asked for:
    the planner wrote the wish into the step that wrote the letter, and that step was shown it too. The planner is told
    of it in other words now, and only the step that writes the answer itself is shown it."""
    from scripts import NO_EXPLORE

    e, model = make_engine({"plan": LETTER, "thought.cot": "Text.", "verify": GOOD}, NO_EXPLORE)
    e.run("Write to Nordfrost", harness={"_preferences": [WISH]})

    def shown(purpose: str, about: str = "") -> str:
        [said] = [t for c in model.calls if c.purpose.startswith(purpose)
                  if about in (t := "\n\n".join(str(m.content) for m in c.messages))]
        return said
    plan = shown("plan")
    assert WISH in plan and "do not write it into a step" in plan and "Follow it in that answer" not in plan
    letter, answer = shown("thought", "THE LETTER"), shown("thought", "THE ANSWER")
    assert WISH not in letter and prompts.LIKES not in letter
    assert WISH in answer and "Follow it in that answer" in answer and "as if you had not been told this" in answer
    # what the steps share comes first, so a provider's cache serves it to the last one too
    assert answer.startswith(letter[:letter.index("THE LETTER")].rstrip()[:400])


def test_a_step_that_turns_out_to_be_the_answer_is_written_for_its_reader(make_engine) -> None:
    """A plan made in parts that ends with nothing more to do: its last step was written as one on the way."""
    from scripts import NO_EXPLORE

    first = {"steps": [{"id": "s1", "kind": "llm", "name": "look", "prompt": "LOOK"}], "output": "s1", "more": True,
             "remaining": "answer"}
    for wishes, calls in (([WISH], 2), ([], 1)):
        e, model = make_engine({"plan": first, "plan.extend": {"steps": [], "more": False}, "thought.cot": "Text.",
                                "verify": GOOD}, NO_EXPLORE)
        assert e.run("Look at it", harness={"_preferences": wishes}).text() == "Text."
        steps = ["".join(str(m.content) for m in c.messages) for c in model.calls if c.purpose.startswith("thought")]
        assert len(steps) == calls and [WISH in s for s in steps] == [False, True][:calls]


def test_the_wishes_block_is_taken_out_of_the_planners_words_too() -> None:
    for block in (prompts.person_preferences([WISH]), prompts.person_preferences([WISH], planner=True)):
        assert prompts.without_preferences(f"## Rules\n\n{block}\n\n## Task") == "## Rules\n\n## Task"


def test_without_wishes_a_prompt_is_as_it_was(make_engine) -> None:
    assert prompts.person_preferences([]) == "" == prompts.person_preferences(["  "])
    e, model = make_engine({"loop": "Done.", "verify": GOOD}, LOOP)
    e.run("What is the price?")
    assert not any(prompts.LIKES in str(m.content) for c in model.calls for m in c.messages)


def test_the_wishes_can_be_taken_out_of_a_prompt_whole() -> None:
    before, after = "## Rules\nBe exact.", "## Task\n- not a wish\n\nText"
    block = prompts.person_preferences(["Answer in English", "No tables"])
    assert prompts.without_preferences(f"{before}\n\n{block}\n\n{after}") == f"{before}\n\n{after}"
    assert prompts.without_preferences(f"{before}\n\n{block}") == before
    assert prompts.without_preferences(before) == before


# -- secrets in what a person sees ---------------------------------------------------------------------------------------
def test_a_secret_is_hidden_by_its_name_and_by_its_shape() -> None:
    env = {"OPENAI_API_KEY": "a-key-of-an-odd-shape", "PATH": "/usr/bin/and/more", "SHORT_TOKEN": "abc"}
    text = ("key a-key-of-an-odd-shape, bot 123456789:AAE-abcdefghijklmnopqrstuvwxyz12345, slack xoxb-1234567890-abcdefghij, "
            "ours nrn_0123456789ab_abcdefghijklmnop, path /usr/bin/and/more, order 20261225-0001 abc")
    out = hide_secrets(text, env)
    assert out.count(builtin.HIDDEN) == 4 and "/usr/bin/and/more" in out and "order 20261225-0001 abc" in out
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\ndef\n-----END RSA PRIVATE KEY-----"
    assert hide_secrets(f"x {pem} y", {}) == f"x {builtin.HIDDEN} y"


@pytest.mark.parametrize("n", [6, 9, 20])
def test_a_secret_cut_in_the_middle_is_hidden_too(n) -> None:
    """Regression: a status and a graph of operations showed the beginning of a key that a tool had printed: the text
    was cut in the middle of it first, and no longer held the value looked for."""
    value, hidden = "a-key-of-an-odd-shape", builtin.HIDDEN
    env = {"OPENAI_API_KEY": value}
    assert hide_secrets(clip(f"it says {value} and more", 8 + n + 1), env) == f"it says {hidden}…"
    assert hide_secrets(f"it says {value[:n]}", env) == f"it says {hidden}"  # cut with no mark
    middle = f"it says {value[:n]}\n… [900 characters cut] …\n{value[-n:]} and more"
    assert hide_secrets(middle, env) == f"it says {hidden}\n… [900 characters cut] …\n{hidden} and more"
    assert hide_secrets(f"[… 9 …]\n{value[-n:]}.", env) == f"[… 9 …]\n{hidden}."
    assert hide_secrets("a-key-chain opens the door, a-key…", env) == "a-key-chain opens the door, a-key…"
    assert hide_secrets("token sk-proj-abcd… and 12345678:AAEab…", {}) == f"token {hidden}… and {hidden}…"  # by its shape
