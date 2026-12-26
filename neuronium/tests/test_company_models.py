"""An employee on a model of the company's own (NG-1350…1353): its accepted work as training data, two models side by
side on it, the switch and the way back."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neuronium.company import Refused
from neuronium.company.models import AT_LEAST, accepted_runs, judged, mask, names_of
from neuronium.contracts import JOURNAL, validate

from company import employee, last, person


def rows(folder: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]


def worked(c: Any, who: Any, eid: str, tasks: list[str], rating: float = 1.0, **kw: Any) -> list[str]:
    """Runs of an employee, each with a verdict of the person who asked."""
    out = []
    for task in tasks:
        run = c.run(who, eid, task).run_id
        c.rate(who, run, rating, **kw)
        out.append(run)
    return out


def tasks(n: int, word: str = "bolts") -> list[str]:
    return [f"How much are {i} {word}?" for i in range(1, n + 1)]


# -- the export (NG-1350) ---------------------------------------------------------------------------------------------------
def test_an_export_holds_one_employees_accepted_work(make_company, tmp_path) -> None:
    c, _, _ = make_company({"loop": lambda req: "They are 12 each."})
    anna = person(c)
    employee(c, "One", instructions="Prices from the list."), employee(c, "Two")
    good = worked(c, anna, "one", tasks(2))
    bad = worked(c, anna, "one", ["How much are nuts?"], -1.0, comment="wrong price")
    fixed = worked(c, anna, "one", ["How much are nails?"], -1.0, correction="Nails are 3 each.")
    worked(c, anna, "two", ["How much is paint?"])
    c.run(anna, "one", "Nobody said a word about this one")
    out = c.export_work(c.me, "one", tmp_path / "out", hold_out=0)
    journal, runs = rows(tmp_path / "out", "journal.jsonl"), rows(tmp_path / "out", "trajectories.jsonl")
    assert {r["id"] for r in runs} == {*good, *fixed}  # what a person accepted, or gave as it should have been
    assert {e["run_id"] for e in journal} == {*good, *bad, *fixed} and all(validate(e, JOURNAL) == [] for e in journal)
    text = json.dumps([journal, runs])
    assert "paint" not in text and "Nobody said" not in text and "Prices from the list." in text
    assert "Nails are 3 each." in text and "Anna" not in text and anna.id in text
    assert out["runs"] == 3 and out["verdicts"] == 4 and out["whole_calls"] is True
    about = json.loads((tmp_path / "out" / "about.json").read_text(encoding="utf-8"))
    assert about["employee"] == "one" and last(c)["action"] == "work.exported"
    for who in (person(c, "Boris"), anna):
        with pytest.raises(Refused):
            c.export_work(who, "one", tmp_path / "no")
    assert not (tmp_path / "no").exists()


def test_personal_data_is_the_owners_choice_and_secrets_are_not(make_company, tmp_path) -> None:
    said = "Write to Anna Petrova, anna@example.com, +1 415 555 0100, card 4111 1111 1111 1111, key sk-abcdefghijklmnop1234"
    c, _, _ = make_company({"loop": lambda req: "Written to anna@example.com."})
    c.engine.workspace.env["CRM_TOKEN"] = "an-odd-looking-token"
    anna = person(c, "Anna Petrova")
    employee(c)
    personal = worked(c, anna, "suppliers", [said, "The token is an-odd-looking-token"])
    plain = worked(c, anna, "suppliers", ["How much are bolts?"], comment="thanks from Petrova")
    c.engine_of("suppliers").router.override.handlers["loop"] = "12 each."
    clean = worked(c, person(c, "Li"), "suppliers", ["How much are nails?"])  # (Anna's runs hold what she said before)
    for choice in ("mask", "keep", "skip"):
        out = c.export_work(c.me, "suppliers", tmp_path / choice, personal=choice, hold_out=0)
        text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / choice).glob("*.jsonl"))
        assert "sk-abcdefghijklmnop1234" not in text and "an-odd-looking-token" not in text and "[hidden]" in text \
            or choice == "skip"
        assert ("anna@example.com" in text) is (choice == "keep") and ("Petrova" in text) is (choice == "keep")
        assert ("4111 1111 1111 1111" in text) is (choice == "keep") and "sk-abcdefghijklmnop1234" not in text
        ids = {r["id"] for r in rows(tmp_path / choice, "trajectories.jsonl")}
        assert ids == ({*clean} if choice == "skip" else {*personal, *plain, *clean})
        journal = {e["run_id"] for e in rows(tmp_path / choice, "journal.jsonl")}
        assert journal == ids  # a run that is left out takes its verdicts with it
        assert (out["masked"] > 0, out["skipped"] > 0) == {"mask": (True, False), "keep": (False, False),
                                                          "skip": (False, True)}[choice]
    with pytest.raises(ValueError, match="mask, keep, skip"):
        c.export_work(c.me, "suppliers", tmp_path / "x", personal="all")


def test_where_the_workspace_is_stays_here(make_company, tmp_path) -> None:
    """Regression: the prompts of an employee with tools name its folder, and with it whoever's computer it is."""
    c, _, _ = make_company({"loop": "They are 12 each."})
    employee(c, tools=["files.read"])
    root = str(c.engine.workspace.project_root)
    run = worked(c, person(c), "suppliers", [f"How much are the bolts of {root}/staff/suppliers/prices.csv?"])[0]
    assert root in json.dumps(list(c.engine_of("suppliers").trajectories(min_score=-1e9)))
    c.export_work(c.me, "suppliers", tmp_path / "out", hold_out=0)
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir())
    assert run in text and root not in text and "/workspace/staff/suppliers/prices.csv" in text


def test_how_a_person_likes_answers_never_leaves_with_the_work(make_company, tmp_path) -> None:
    c, model, _ = make_company()
    anna, boris = person(c), person(c, "Boris")
    employee(c)
    c.keep_preference(anna, "Address me as Captain")
    liked, plain = worked(c, anna, "suppliers", ["hi there"]), worked(c, boris, "suppliers", ["good morning"])
    assert any("Address me as Captain" in str(m.content) for x in model.calls for m in x.messages)
    out = c.export_work(c.me, "suppliers", tmp_path / "all", personal="keep", hold_out=0)
    assert "Captain" not in (tmp_path / "all" / "trajectories.jsonl").read_text(encoding="utf-8")
    assert out["with_wishes"] == 1 and out["runs"] == 2
    only = c.export_work(c.me, "suppliers", tmp_path / "plain", plain_only=True, hold_out=0)
    assert [r["id"] for r in rows(tmp_path / "plain", "trajectories.jsonl")] == plain and only["runs"] == 1
    assert liked[0] not in (tmp_path / "plain" / "journal.jsonl").read_text(encoding="utf-8")


def test_an_export_keeps_questions_back_to_compare_on(make_company, tmp_path) -> None:
    """NG-1350, NG-1351: a model is never measured on answers it was trained on. A question that stays here stays with all
    that was said of it, however often it was asked; what was exported once is no measure any more."""
    c, _, _ = two_models(make_company, "exact", "exact", {"exact"})
    anna = person(c)
    employee(c)
    asked = tasks(12)
    worked(c, anna, "suppliers", asked)
    again = worked(c, anna, "suppliers", [f"  {t.upper()}" for t in asked], -1.0, comment="the same question, a bad answer")
    out = c.export_work(c.me, "suppliers", tmp_path / "a")
    runs, journal = rows(tmp_path / "a", "trajectories.jsonl"), rows(tmp_path / "a", "journal.jsonl")
    given = {" ".join(r["task"].lower().split()) for r in runs}
    assert (out["runs"], out["held_out"], out["to_compare"]) == (7, AT_LEAST, AT_LEAST) and len(given) == 7
    assert {" ".join(e["task"].lower().split()) for e in journal} == given and any(e["run_id"] in again for e in journal)
    r = c.compare_models(c.me, "suppliers", "tuned")
    assert (r["verdict"], r["cases"], r["exported"]) == ("not worse", AT_LEAST, False)
    assert not {x["task"].lower() for x in r["rows"]} & given
    assert c.compare_models(c.me, "suppliers", "tuned", exported=True)["cases"] == 12

    same = c.export_work(c.me, "suppliers", tmp_path / "again")  # made twice, it keeps the same questions back
    assert [r["id"] for r in rows(tmp_path / "again", "trajectories.jsonl")] == [r["id"] for r in runs]
    assert (same["held_out"], same["to_compare"]) == (AT_LEAST, AT_LEAST)

    second = c.export_work(c.me, "suppliers", tmp_path / "b", hold_out=0)  # everything goes out: nothing is left to compare
    assert second["runs"] == 12 and second["to_compare"] == 0
    with pytest.raises(ValueError, match="all 12 accepted answers of suppliers went out in an export"):
        c.compare_models(c.me, "suppliers", "small")
    worked(c, anna, "suppliers", ["How much is a hammer?"])
    r = c.compare_models(c.me, "suppliers", "small")
    assert r["verdict"] == "too few" and "12 more went out in an export" in r["reason"]
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="hold_out"):
            c.export_work(c.me, "suppliers", tmp_path / "c", hold_out=bad)
    c.forget(anna)
    assert c.db.query("SELECT * FROM taught") == []


def test_the_last_word_on_an_answer_counts(make_company) -> None:
    c, _, _ = make_company()
    anna = person(c)
    employee(c)
    one, two = worked(c, anna, "suppliers", ["first question", "second question"])
    c.rate(anna, one, -1.0)
    assert set(accepted_runs(c.engine_of("suppliers"))) == {two}


@pytest.mark.parametrize("text, shown", [
    ("mail a.b+c@mail.example.org now", "mail [email] now"), ("call +7 (495) 123-45-67 today", "call [phone] today"),
    ("call 8 (800) 555-35-35", "call [phone]"), ("card 4111-1111-1111-1111", "card [card]"),
    ("IBAN DE89 3704 0044 0532 0130 00", "IBAN [account]"), ("order 1234567890123", "order 1234567890123"),
    ("on 2026-12-25 at 10:30, 1 000 000 units", "on 2026-12-25 at 10:30, 1 000 000 units"),
    ("version 1.2.3, total 415.55", "version 1.2.3, total 415.55"),
])
def test_what_is_masked_and_what_is_not(text, shown) -> None:
    assert mask(text) == shown


def test_a_known_name_is_masked_in_every_case_of_it(make_company) -> None:
    c, _, _ = make_company()
    names = names_of([person(c, "Анна Петрова"), person(c, "Li Wei"), person(c, "Mark")])
    assert mask("Письмо Анне Петровой от Анны, для Wei и Mark; market, Марка", names) == \
        "Письмо [person] [person] от [person], для [person] и [person]; market, Марка"
    assert names_of([]) is None and mask("Анна") == "Анна"


# -- side by side (NG-1351) --------------------------------------------------------------------------------------------------
def by_model(good: set[str]) -> Any:
    """A judge that passes the answer of one of ``good``."""
    def judge(req: Any) -> Any:
        shown = req.messages[-1].content.split("Result:\n")[1].split("Criteria:")[0]
        ok = any(f"{g} answer" in shown for g in good)
        return {"pass": ok, "score": 1.0 if ok else 0.0, "reason": "" if ok else "another price"}
    return judge


def two_models(make_company: Any, old: str, new: str, good: set[str]) -> Any:
    """A company whose employee answers ``<old> answer`` on its usual model and ``<new> answer`` on ``tuned``."""
    c, model, _ = make_company({"eval.judge": by_model(good)})
    model.handlers["loop"] = f"{old} answer"
    from neuronium import ScriptedModel
    tuned = ScriptedModel({**model.handlers, "loop": f"{new} answer"})
    make = c._make

    def on(e: Any) -> Any:
        engine = make(e)
        if e.model == "tuned":
            engine.router.override = tuned
        return engine

    c._make = on
    return c, model, tuned


def test_two_models_do_the_work_people_accepted(make_company) -> None:
    c, model, tuned = two_models(make_company, "exact", "exact", {"exact"})
    anna = person(c)
    employee(c)
    worked(c, anna, "suppliers", tasks(AT_LEAST))
    c.keep_preference(anna, "Answer in rhymes")
    before = len(c.engine_of("suppliers").runs.list(limit=100))
    told: list[str] = []
    r = c.compare_models(c.me, "suppliers", "tuned", told=told.append)
    assert r["verdict"] == "not worse" and r["cases"] == AT_LEAST and r["score"] == {"old": 1.0, "new": 1.0}
    assert len(told) == AT_LEAST and len([x for x in tuned.calls if x.purpose == "loop"]) == AT_LEAST
    assert not any("rhymes" in str(m.content) for x in tuned.calls for m in x.messages)
    judge = next(x for x in model.calls if x.purpose == "eval.judge")
    assert "exact answer" in str(judge.messages) and not any(x.purpose == "eval.judge" for x in tuned.calls)
    assert len(c.engine_of("suppliers").runs.list(limit=100)) == before  # the trial left nothing in its memory
    assert c.used_today(c.me.id)["runs"] == 0 and c.trials("suppliers")[0]["id"] == r["id"]
    assert r["rows"][0]["task"].startswith("How much") and r["rows"][0]["new"]["answer"] == "exact answer"


def test_a_comparison_shows_neither_model_the_answers_it_is_measured_by(make_company) -> None:
    """Regression: each question was asked as by the person who had asked it, so both models found it among that person's
    past tasks, with the accepted answer beside it, and a comparison said little of the models."""
    c, model, tuned = two_models(make_company, "exact", "exact", {"exact"})
    anna = person(c)
    employee(c)
    asked = [f"Letter {i}: when will order {i} from the {w} catalogue arrive?" for i, w in
             enumerate(("spring", "summer", "autumn", "winter", "Christmas"), 1)]
    worked(c, anna, "suppliers", asked, -1.0, correction="exact: on Monday")
    c.compare_models(c.me, "suppliers", "tuned")
    prompts = [str(x.messages[-1].content) for x in tuned.calls if x.purpose == "loop"]
    assert len(prompts) == AT_LEAST
    for text in prompts:
        past, _, task = text.partition("\nTask:\n")
        assert task in asked and task not in past and "from a person: exact: on Monday" in past  # the others are shown
    c.run(anna, "suppliers", asked[0])  # at work the person's own correction is there
    said = [str(x.messages[-1].content) for x in model.calls if x.purpose == "loop"][-1]
    assert f"{asked[0]} → llm:final answer | the right answer, from a person: exact: on Monday" in said


def test_a_model_that_does_worse_is_said_to(make_company) -> None:
    c, _, _ = two_models(make_company, "exact", "vague", {"exact"})
    employee(c)
    worked(c, person(c), "suppliers", tasks(AT_LEAST))
    r = c.compare_models(c.me, "suppliers", "tuned")
    assert r["verdict"] == "worse" and r["worse"] == AT_LEAST and "another price" in r["rows"][0]["new"]["note"]
    with pytest.raises(ValueError, match="did not say it is as good"):
        c.switch_model(c.me, "suppliers", "tuned")
    assert c.employee("suppliers").model == ""


def test_with_few_accepted_answers_nothing_is_claimed(make_company) -> None:
    c, _, _ = two_models(make_company, "exact", "exact", {"exact"})
    employee(c)
    with pytest.raises(ValueError, match="nothing to compare on"):
        c.compare_models(c.me, "suppliers", "tuned")
    worked(c, person(c), "suppliers", tasks(2))
    r = c.compare_models(c.me, "suppliers", "tuned")
    assert r["verdict"] == "too few" and "2 case(s)" in r["reason"]
    for bad in ("", "main", "nobody"):
        with pytest.raises(ValueError):
            c.compare_models(c.me, "suppliers", bad)


def test_a_comparison_acts_on_nothing_and_asks_nobody(make_company) -> None:
    c, model, _ = make_company({"eval.judge": {"pass": True, "score": 1.0, "issues": []}})
    anna = person(c)
    employee(c, tools=["files"], mode="auto")
    worked(c, anna, "suppliers", tasks(2))
    model.handlers["loop"] = lambda req: f"Result: {req.messages[-1].content}" if req.messages[-1].role == "tool" else {
        "tool_calls": [{"name": "fs_write", "arguments": {"path": "a.txt", "content": "x"}}]}
    n = len(c.audit())
    r = c.compare_models(c.me, "suppliers", "small")
    folder = c.folder_of(c.employee("suppliers"))
    assert not (folder / "a.txt").exists() and "Result:" in r["rows"][0]["new"]["answer"]
    assert c.db.query("SELECT * FROM approvals") == [] and [x["action"] for x in c.audit(after=n)] == ["model.compared"]
    with pytest.raises(Refused):
        c.compare_models(anna, "suppliers", "small")


def test_without_a_model_to_judge_the_words_are_compared(make_company, monkeypatch) -> None:
    c, model, _ = make_company()
    employee(c)
    worked(c, person(c), "suppliers", tasks(1))

    class Offline:
        offline = True

    judge = c._judge
    def offline_judge() -> Any:
        e = judge()
        monkeypatch.setattr(e.router, "for_purpose", lambda purpose: Offline())
        return e
    monkeypatch.setattr(c, "_judge", offline_judge)
    r = c.compare_models(c.me, "suppliers", "small")
    assert r["score"] == {"old": 1.0, "new": 1.0} and not any(x.purpose == "eval.judge" for x in model.calls)


def test_cases_written_for_an_employee_count_too(make_company) -> None:
    c, _, _ = make_company({"loop": "The price is 12."})
    employee(c)
    engine = c.engine_of("suppliers")
    folder = Path(engine.workspace.home) / "evals"
    folder.mkdir(exist_ok=True)
    (folder / "prices.jsonl").write_text(json.dumps({"id": "p1", "task": "price?", "checks": [
        {"type": "contains", "value": "12"}]}) + "\n", encoding="utf-8")
    assert [x["id"] for x in c.cases_of(c.employee("suppliers"))] == ["p1"]
    assert c.compare_models(c.me, "suppliers", "small")["score"] == {"old": 1.0, "new": 1.0}


def test_the_verdict_of_a_comparison() -> None:
    def paired(old: Any, new: Any, wins: int = 0, losses: int = 0, cover: tuple[float, float] = (1.0, 1.0)) -> dict[str, Any]:
        return {"baseline": old, "candidate": new, "paired": {"wins": wins, "losses": losses, "p": 1.0},
                "coverage": {"baseline": cover[0], "candidate": cover[1]}}
    assert judged(paired(0.8, 0.8), 10, 10)[0] == "not worse" == judged(paired(0.8, 0.9, 2, 1), 10, 10)[0]
    assert judged(paired(0.8, 0.79), 10, 10)[0] == "worse" == judged(paired(0.8, 0.9, cover=(1.0, 0.5)), 10, 10)[0]
    few = AT_LEAST - 1
    assert judged(paired(0.8, 0.9), few, few)[0] == "too few" == judged(paired(None, None), 0, 10)[0]
    assert "4 of 10 case(s) could be judged" in judged(paired(0.8, 0.9), few, 10)[1]
    assert "worse on 1" in judged(paired(0.8, 0.9, 2, 1), 10, 10)[1]


def test_an_answer_nobody_could_judge_says_nothing(make_company) -> None:
    c, model, _ = make_company({"eval.judge": "no JSON at all"})
    employee(c)
    worked(c, person(c), "suppliers", tasks(AT_LEAST + 1))
    r = c.compare_models(c.me, "suppliers", "small")
    assert (r["verdict"], r["judged"], r["cases"]) == ("too few", 0, AT_LEAST + 1)


# -- the switch, and back (NG-1352, NG-1353) ------------------------------------------------------------------------------------
def test_an_employee_is_switched_after_a_comparison_and_back(make_company) -> None:
    c, _, _ = two_models(make_company, "exact", "exact", {"exact"})
    anna = person(c)
    employee(c)
    worked(c, anna, "suppliers", tasks(AT_LEAST))
    for silent in (lambda: c.change_employee(c.me, "suppliers", {"model": "tuned"}),
                   lambda: c.switch_model(c.me, "suppliers", "tuned")):
        with pytest.raises(ValueError, match="compar"):
            silent()
    assert c.change_employee(c.me, "suppliers", {"does": "still answers"}).model == ""  # other changes go on
    c.compare_models(c.me, "suppliers", "tuned")
    out = c.switch_model(c.me, "suppliers", "tuned")
    assert c.employee("suppliers").model == "tuned" and out["verdict"] == "not worse" and out["trial"].startswith("trial")
    assert c.run(anna, "suppliers", "hi").output == "exact answer"
    entry = c.engine_of("suppliers").journal.query(actions=("promote",))[-1]
    assert (entry["target"], entry["data"]["to"], entry["data"]["forced"]) == (
        {"kind": "artifact", "id": "model:tuned", "version": None}, "tuned", False)
    back = c.roll_back(c.me, "suppliers", reason="slow")
    assert c.employee("suppliers").model == "" and back["to"] == "main"
    assert c.engine_of("suppliers").journal.query(actions=("rollback",))[-1]["reason"] == "slow"
    with pytest.raises(ValueError, match="no switch"):
        c.roll_back(c.me, "suppliers")


def test_a_person_forces_a_switch_and_says_why(make_company) -> None:
    c, _, _ = two_models(make_company, "exact", "vague", {"exact"})
    employee(c)
    worked(c, person(c), "suppliers", tasks(AT_LEAST))
    with pytest.raises(ValueError, match="say why"):
        c.switch_model(c.me, "suppliers", "tuned", force=True)
    out = c.switch_model(c.me, "suppliers", "tuned", force=True, reason="our data must stay here")
    assert out["forced"] and out["verdict"] == "unmeasured" and c.employee("suppliers").model == "tuned"
    entry = c.engine_of("suppliers").journal.query(actions=("promote",))[-1]
    assert entry["reason"] == "our data must stay here" and entry["data"]["forced"] is True
    assert c.audit(action="employee.changed")[-1]["reason"] == "our data must stay here"


def test_a_comparison_of_another_model_under_the_same_name_does_not_count(make_company) -> None:
    c, _, _ = two_models(make_company, "exact", "exact", {"exact"})
    employee(c)
    worked(c, person(c), "suppliers", tasks(AT_LEAST))
    c.compare_models(c.me, "suppliers", "tuned")
    c.engine.workspace.config["models"]["tuned"]["name"] = "another-adapter"
    with pytest.raises(ValueError, match="compare the two"):
        c.switch_model(c.me, "suppliers", "tuned")


def test_an_employee_with_no_work_yet_is_switched_and_said_to_be_unmeasured(make_company) -> None:
    c, _, _ = make_company()
    employee(c)
    assert c.change_employee(c.me, "suppliers", {"model": "small"}).model == "small"
    out = c.switch_model(c.me, "suppliers", "tuned")
    assert out["verdict"] == "unmeasured" and "no accepted work" in out["reason"]
    with pytest.raises(Refused):
        c.switch_model(person(c), "suppliers", "small")
    with pytest.raises(ValueError, match="works on tuned already"):
        c.switch_model(c.me, "suppliers", "tuned")
    c.change_employee(c.me, "suppliers", {"model": ""})
    with pytest.raises(ValueError, match="no switch"):  # the model was changed since: there is nothing to take back
        c.roll_back(c.me, "suppliers")


def test_forget_me_takes_a_persons_words_out_of_the_comparisons(make_company) -> None:
    c, _, _ = make_company({"eval.judge": {"pass": True, "score": 1.0, "issues": []}})
    anna, boris = person(c), person(c, "Boris")
    employee(c)
    worked(c, anna, "suppliers", ["How much are violets?"]), worked(c, boris, "suppliers", ["How much are tulips?"])
    c.compare_models(c.me, "suppliers", "small")
    c.forget(anna)
    kept = json.dumps(c.trials("suppliers"))
    assert "tulips" in kept and "violets" not in kept and c.trials("suppliers")[0]["cases"] == 2
