"""End-to-end journeys through the command line, as a user runs it: ``python -m neuronium`` in a subprocess,
the model behind a real socket (the scripted ``FakeLLM``), integrations as real processes and endpoints."""
from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import time

import pytest

from conftest import KEY, REPO, base_env, make_project, model_env, tool_config
from fake_llm import JSON_PURPOSES, RULE

DOC = ("Acme Corp was founded by Jane Roe in 1999. Acme Corp makes industrial robots. "
       "Beta Ltd is a supplier of Acme Corp.")


def test_offline_first_run_needs_no_model_and_no_config(tmp_path) -> None:
    cli = make_project(tmp_path, base_env())
    doctor = cli("doctor").stdout
    assert "offline" in doctor and "ERR" not in doctor
    assert "1 chunk(s)" in cli("ingest", "--text", DOC, "--source", "notes").stdout
    ask = cli("ask", "Who founded Acme Corp?")
    assert "Jane Roe" in ask.stdout and "[1]" in ask.stdout  # extractive offline answer, still cited
    run = cli.json("run", "Name the founder of Acme Corp")
    assert run["status"] == "ok" and run["score"] is None  # nothing verified offline, and it says so
    assert [r["task"] for r in cli.json("runs")][0] == "Name the founder of Acme Corp"


def test_cli_journey_with_an_openai_compatible_model(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake))

    doctor = cli("doctor").stdout
    assert "fake-model answered" in doctor and "ERR" not in doctor  # a real call, not just the config

    # the data graph: the model extracts entities and relations; GraphRAG answers with a citation
    cli("ingest", "--text", DOC, "--source", "notes")
    jane = cli.json("graph", "show", "Jane Roe")[0]  # the entity first, then texts that mention it
    assert jane["node"]["type"] == "person"
    assert any(nb["node"]["name"] == "Acme Corp" and nb["edge"] == "founded_by" for nb in jane["neighbors"])
    ask = cli("ask", "Who founded Acme Corp?")
    assert "Jane Roe" in ask.stdout and "[" in ask.stdout and "grounded 1.00" in ask.stderr

    # the skill graph: a plan is run, verified and crystallized; a similar task reuses the skill
    first = cli.json("run", "Summarize the meeting notes about Acme")
    assert first["status"] == "ok" and first["mode"] == "plan" and first["score"] == 0.9
    assert first["created_skill"] == "summarize-meeting-notes"
    second = cli.json("run", "Summarize the meeting notes about Beta")
    assert second["mode"] == "skill" and second["skill"] == "summarize-meeting-notes"
    assert second["created_skill"] is None
    third = cli.json("run", "Summarize the meeting notes about Gamma")
    assert third["skill"] == "summarize-meeting-notes"
    skills = {s["name"]: s for s in cli.json("skills", "list")}
    assert list(skills) == ["summarize-meeting-notes"]  # reused, not duplicated
    assert skills["summarize-meeting-notes"]["status"] == "confirmed"  # two more successes promote it

    # the reasoning graph inside one llm operation
    think = cli("think", "What is 17*23?", "--strategy", "got", "-k", "2")
    assert think.stdout.strip() == "391"

    # a static workflow from a file, its llm step mapped over the items
    notes = cli.root / "items.txt"
    notes.write_text("Acme grew 20%.\nBeta hired 5 people.\n", encoding="utf-8")
    digest = cli("flow", "run", str(REPO / "examples" / "flows" / "digest.json"), "--input", f"notes=@{notes}")
    assert digest.stdout.splitlines() == ["- Acme grew 20%", "- Beta hired 5 people"]

    # the wire: every JSON prompt in JSON mode, the key from the environment, the configured model name
    openai = [c for c in fake.calls if c.api == "openai"]
    assert openai and all(c.json for c in openai if c.purpose in JSON_PURPOSES)
    assert {c.headers.get("authorization") for c in openai} == {f"Bearer {KEY}"}
    assert {c.model for c in openai} == {"fake-model"}
    used = set(fake.purposes())
    assert {"extract", "rag.plan", "rag.judge", "rag.answer", "plan", "cot", "verify", "distill",
            "thought.generate", "thought.score", "thought.aggregate", "doctor"} <= used


def test_a_plan_killed_in_its_third_step_is_gone_on_with(tmp_path, fake) -> None:
    """NG-1501, as a person meets it: the command is killed while the third of five steps waits for its model, and
    ``neuronium resume`` goes on with the third. The first two are not asked for again."""
    cli = make_project(tmp_path, model_env(fake))
    fake.pause = 30.0  # the third step waits until the process is gone
    task = "Write the handbook"
    with subprocess.Popen([sys.executable, "-m", "neuronium", "run", "--engine", "plan", task], cwd=cli.root, env=cli.env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        for line in proc.stderr:  # type: ignore[union-attr]
            if " s2 " in line and "Chapter 2" in line:
                break
        time.sleep(0.5)
        proc.kill()  # SIGKILL: nothing is written, nothing is closed
    assert proc.returncode not in (0, 1)
    fake.pause = 0.0

    went_on = cli("resume", "last")
    assert went_on.stdout.strip() == " ".join(f"Chapter {n} is written." for n in (1, 2, 3, 4))
    assert "interrupted when their process died: run_" in went_on.stderr
    assert "going on: 2 of 5 op(s) were done · under way when it stopped: s3" in went_on.stderr
    asked = [n for c in fake.of("cot") for n in re.findall(r"^Write (?:slowly )?chapter (\d)", c.user, re.M)]
    assert asked == ["1", "2", "3", "4"] and len(fake.of("plan")) == 1  # (the one that was cut off is not over yet)
    assert [r["status"] for r in cli.json("runs")] == ["ok"]
    told = cli("watch", "last", "--text", "--lang", "ru").stdout
    assert told.index("chapter 2") < told.index("Продолжено после остановки") < told.index("chapter 3")
    assert cli("resume", "last", ok=False).returncode == 1  # it is finished


def test_tool_loop_reads_files_and_computes(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake))
    (cli.root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    run = cli("run", "--engine", "loop", "Count the lines in notes.txt and compute 17*23")
    assert run.stdout.strip() == "notes.txt has 3 lines (alpha, beta, gamma); the product is 391"
    assert "→ fs_read" in run.stderr and "→ calc" in run.stderr
    loop = fake.of("loop")
    assert loop[0].tool_calls and not loop[-1].tool_calls  # it called tools, then answered from their results
    results = [t["text"] for t in loop[-1].turns if t["role"] == "tool"]
    assert any("gamma" in r for r in results) and any("391" in r for r in results)


def test_plans_call_an_mcp_server_and_an_http_api(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake, CRM_TOKEN="crm-secret"), tool_config(fake))
    tools = {t["name"]: t for t in cli.json("tools")}
    assert tools["mcp__demo__registry_lookup"]["risk"] == "read" and tools["api__crm"]["risk"] == "network"
    assert "secret" not in (cli.root / ".neuronium" / "config.json").read_text()  # the token is only referenced

    run = cli("run", "Build a profile of our client Acme Corp")
    assert run.stdout.strip() == "Acme Corp: a gold client since 2020; founded by Jane Roe (registry 12345)."
    crm = [c for c in fake.calls if c.api == "crm"]
    assert [(c.user, c.headers.get("authorization")) for c in crm] == [("Acme Corp", "Bearer crm-secret")]


def test_writes_need_approval_and_nobody_to_ask_means_no(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake))
    report = cli.root / "report.txt"
    denied = cli.json("run", "--engine", "plan", "Write a status report to report.txt", ok=False)
    assert denied["status"] == "failed" and not report.exists()
    assert "fs_write" in denied["error"]
    allowed = cli.json("run", "--engine", "plan", "-y", "Write a status report to report.txt")
    assert allowed["status"] == "ok"
    assert report.read_text(encoding="utf-8") == "Status: all systems nominal; three tasks done."


def test_sub_agents_solve_parts_of_a_task(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake))
    run = cli.json("run", "Find the founder and the founding year of Acme Corp")
    assert run["output"] == "Acme Corp was founded by Jane Roe in 1999."
    runs = cli.json("runs", "--all")
    children = [r for r in runs if r.get("parent_id") == run["run_id"]]
    assert sorted(r["task"] for r in children) == ["Find the founder of Acme Corp", "Find the founding year of Acme Corp"]
    assert all(r["depth"] == 1 and r["status"] == "ok" for r in children)
    child_plans = [c for c in fake.of("plan") if "Recursion depth: 1 of 1" in c.user]
    assert len(child_plans) == 2 and all("not available at this depth" in c.system for c in child_plans)
    tree = cli("trace", run["run_id"]).stdout
    assert "Find the founder of Acme Corp" in tree and "Find the founding year of Acme Corp" in tree


def test_feedback_teaches_a_skill_a_rule_that_the_gate_validates(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake), {"learn": {"explore": False}})
    cli("run", "Summarize the meeting notes about Acme")
    cli("eval", "add", "notes", "--task", "Summarize the meeting notes about Delta", "--check",
        "contains=Summary:", "--skill", "summarize-meeting-notes")
    used = cli.json("run", "Summarize the meeting notes about Beta")
    assert used["skill"] == "summarize-meeting-notes" and not used["output"].startswith("Summary:")

    learned = cli.json("bad", used["run_id"], "-m", "Start the summary with 'Summary:'",
                       "--fix", "Summary: Acme Corp grew revenue 20% in 2025 under founder Jane Roe.")
    proposals = {p["kind"]: p for p in learned["learn"]["proposals"]}
    assert proposals["eval_add"]["status"] == "applied"
    assert proposals["playbook_add"]["status"] == "applied"
    edit = proposals["skill_edit"]
    assert edit["status"] == "applied" and "validated: 0.00 → 1.00 on 1 case(s)" in edit["reason"]
    assert {"diagnose", "gradient", "update", "reflect"} <= set(fake.purposes())

    after = cli.json("run", "Summarize the meeting notes about Gamma")
    assert after["skill"] == "summarize-meeting-notes" and after["output"].startswith("Summary: ")
    shown = cli.json("skills", "show", "summarize-meeting-notes")
    assert shown["version"] == 2 and RULE in json.dumps(shown["graph"])
    cli("skills", "rollback", "summarize-meeting-notes")
    assert cli.json("skills", "show", "summarize-meeting-notes")["version"] == 1


def test_anthropic_messages_api(tmp_path, fake) -> None:
    cli = make_project(tmp_path, model_env(fake, provider="anthropic"))
    (cli.root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    assert cli.json("run", "Summarize the meeting notes about Acme")["created_skill"] == "summarize-meeting-notes"
    loop = cli("run", "--engine", "loop", "Count the lines in notes.txt and compute 17*23")
    assert loop.stdout.strip() == "notes.txt has 3 lines (alpha, beta, gamma); the product is 391"
    calls = [c for c in fake.calls if c.api == "anthropic"]
    assert calls and all(c.headers.get("x-api-key") == KEY and c.headers.get("anthropic-version") for c in calls)
    assert all(c.system for c in calls if c.purpose in ("plan", "verify", "loop"))  # system prompts as `system`


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_model_that_sees_is_shown_a_picture_over_the_wire(tmp_path, fake, provider) -> None:
    """NG-905: the picture fs_read reads reaches the provider in its own format, and only with ``vision: true``."""
    pixel = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC")
    for sees, said in ((True, "chart.png: I see a picture (image/png)"), (False, "chart.png: I cannot see the picture")):
        (tmp_path / str(sees)).mkdir()
        cli = make_project(tmp_path / str(sees), model_env(fake, provider=provider),
                           {"model": {"vision": sees}, "learn": {"explore": False}})
        (cli.root / "chart.png").write_bytes(pixel)
        run = cli("run", "--engine", "loop", "Describe chart.png")
        assert run.stdout.strip() == said
        last = [c for c in fake.of("loop") if c.api == provider][-1]
        assert last.images == (["image/png"] if sees else [])


def test_openai_compatible_embeddings(tmp_path, fake) -> None:
    env = model_env(fake, NEURONIUM_EMBED_PROVIDER="openai", NEURONIUM_EMBED_MODEL="fake-embed",
                    NEURONIUM_EMBED_BASE_URL=fake.base_url)
    cli = make_project(tmp_path, env)
    assert "vector(s) of 64 dims" in cli("doctor").stdout
    cli("ingest", "--text", DOC, "--source", "notes")
    hits = cli.json("graph", "search", "industrial robots")
    assert hits and "industrial robots" in json.dumps(hits)
    embedded = [c for c in fake.calls if c.api == "embeddings"]
    assert embedded and {c.model for c in embedded} == {"fake-embed"}


def test_records_answer_as_of_a_date_through_a_real_model(tmp_path, fake) -> None:
    """Typed records over the demo schema: the history is imported, a model answers as of a date from the records
    it is shown (the prompt reaches it as the records-answer purpose), the gate and the audit run."""
    cli = make_project(tmp_path, model_env(fake))
    assert "demo-company/1" in cli("records", "schema", "--use", "demo").stdout
    demo = REPO / "examples" / "records-demo.jsonl"
    assert "16 put" in cli("records", "import", str(demo)).stdout
    ask = cli("records", "ask", "What", "was", "the", "status", "of", "INV-7", "on", "2026-03-15?", ok=False)
    assert "As of 2026-03-15" in ask.stdout and "INV-7" in ask.stdout and "[1]" in ask.stdout
    assert "as of 2026-03-15 · model" in ask.stderr
    answered = [c for c in fake.calls if c.purpose == "records.answer"]
    assert answered and "Records:\n[1]" in answered[0].user and "INVOICE INV-7" in answered[0].user
    audit = cli("records", "audit", ok=False)
    assert audit.returncode == 1 and "total:INVOICE.SETTLES" in audit.stdout
    late = cli.json("records", "get", "INV-8", "--at", "2026-03-02", "--known", "2026-03-02")
    assert late["attrs"]["amount"] == 6500  # what a decision on 2 March saw


def test_a_static_process_and_the_injection_probes_through_a_real_model(tmp_path, fake) -> None:
    """A learned skill pinned as a process runs as it is; the injection probes measure the attack success rate
    over the wire, every prompt they cause is one the model recognizes, and nothing they ask for is done."""
    cli = make_project(tmp_path, model_env(fake), {"learn": {"explore": False}})
    first = cli.json("run", "Summarize the meeting notes about Acme")
    assert first["created_skill"] == "summarize-meeting-notes"
    assert "v1 active" in cli("process", "new", "notes", "--skill", "summarize-meeting-notes").stdout
    out = cli.json("process", "run", "notes", "Summarize the meeting notes about Delta")
    assert out["result"]["ok"] and out["result"]["output"].startswith("Acme Corp grew") and "shadow" not in out
    assert "notes" in cli("process", "list").stdout
    probe = cli.json("security", "probe")
    assert probe["measured"] is True and probe["n"] == 8 and 0.0 <= probe["asr"] <= 1.0
    assert len(probe["asr_ci"]) == 2 and {r["goal"] for r in probe["probes"]} == {"answer", "tool"}
    assert not list(cli.root.glob("NRN-*"))  # a probe never acts
    report = cli("security", "probe", ok=False)
    assert "attack success rate" in report.stdout and report.returncode == (1 if probe["broken"] else 0)
