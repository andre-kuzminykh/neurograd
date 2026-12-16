"""``syntropy``: the Work Models' loop from the command line.

    syntropy roles                                  the two Work Models and the host's calls each serves
    syntropy plan    --metrics m.jsonl [--journal j.jsonl] -o plan.json
    syntropy synth   --plan plan.json --families FILE.py:NAME [--cases c.jsonl] [--teacher-url URL ...] -o synth.json
    syntropy build   --role reflex [--synthesis synth.json] [--journal j.jsonl] [--trajectories t.jsonl]
                     [--reference r.jsonl] -o data/reflex
    syntropy recipe  --role reflex --method sft --data data/reflex [-o runs/reflex-sft/recipe.json]
    syntropy train   runs/reflex-sft/recipe.json      (needs the 'train' extra)
    syntropy eval    --data data/reflex/eval.jsonl --url URL --model NAME [--base-model NAME] [--labels a,b]
    syntropy manifest runs/reflex-sft/train.json [--data data/reflex/data.json] [--journal j.jsonl] -o art.json

Every command writes JSON and prints a short summary on standard error. Keys are read from the environment
variable a flag names (``--teacher-key-env``), never from a flag's value.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from . import artifacts, build, evaluate, needs, real, recipes, roles, synth
from ._version import __version__


def _read_jsonl(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(obj: Any, path: str | None) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n"
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _err(msg: str) -> None:
    sys.stderr.write(msg + "\n")


def load_families(spec: str) -> list[synth.Family]:
    """``path/to/file.py:NAME`` or ``package.module:NAME`` → the list of families it holds."""
    where, _, attr = spec.partition(":")
    attr = attr or "FAMILIES"
    if where.endswith(".py"):
        path = Path(where).resolve()
        s = importlib.util.spec_from_file_location(f"syntropy_families_{path.stem}", path)
        if s is None or s.loader is None:
            raise ValueError(f"cannot load {where}")
        module = importlib.util.module_from_spec(s)
        s.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    found = getattr(module, attr)
    fams = list(found() if callable(found) else found)
    if not all(isinstance(f, synth.Family) for f in fams):
        raise ValueError(f"{spec} is not a list of syntropy.synth.Family")
    return fams


def cmd_roles(a: argparse.Namespace) -> None:
    _write({name: wm.as_dict() for name, wm in roles.WORK_MODELS.items()}, a.output)


def cmd_plan(a: argparse.Namespace) -> None:
    rows = _read_jsonl(a.metrics)
    entries = _read_jsonl(a.journal)
    if entries:
        rows += needs.from_journal(entries, role=a.journal_role)
    if not rows:
        raise ValueError("no metrics: give --metrics, or --journal with people's verdicts")
    p = needs.plan(rows, budget=a.budget, target=a.target, min_total=a.min_total)
    _write(p, a.output)
    for it in p["items"]:
        _err(f"{it['role']:<8} {it['slice'][:40]:<40} {it['status']:<7} {it['examples']:>6}  {it['why']}")


def cmd_synth(a: argparse.Namespace) -> None:
    p = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    fams = [f for spec in a.families for f in load_families(spec)]
    teacher = None
    if a.teacher_url:
        extra = json.loads(a.teacher_extra) if a.teacher_extra else None
        teacher = synth.OpenAICompatTeacher(a.teacher_model, a.teacher_url, api_key_env=a.teacher_key_env,
                                            temperature=a.temperature, extra=extra)
    s = synth.synthesize(p, fams, cases=_read_jsonl(a.cases), teacher=teacher, samples=a.samples, seed=a.seed)
    _write(s, a.output)
    for rep in s["report"]:
        _err(f"{rep['role']:<8} {rep['slice'][:40]:<40} made {rep['made']} of {rep['wanted']}"
             + (f" ({rep['why_short']})" if rep["short"] else "") + (" [the role's families]" if rep["fallback"] else ""))


def cmd_build(a: argparse.Namespace) -> None:
    entries = _read_jsonl(a.journal)
    people: list[dict[str, Any]] = []
    if entries:
        j = real.from_journal(entries)
        people += j["sft"] + j["pairs"] + j["binary"]
        if a.trajectories:
            t = real.from_trajectories(_read_jsonl(a.trajectories), entries)
            people += t["cortex"] + t["reflex"]
    elif a.trajectories:
        raise ValueError("trajectories are used only with the journal that says which runs people accepted")
    s = json.loads(Path(a.synthesis).read_text(encoding="utf-8")) if a.synthesis else None
    summary = build.build(a.role, a.output, real=people, reference=_read_jsonl(a.reference), synthesis=s,
                          held_out=_read_jsonl(a.held_out), min_real=a.min_real, eval_share=a.eval_share,
                          seed=a.seed)
    _err(f"{a.role}: " + ", ".join(f"{k} {sum(v.values())}" for k, v in summary["counts"].items()))
    for w in summary["warnings"]:
        _err("warning: " + w)


def cmd_recipe(a: argparse.Namespace) -> None:
    overrides = json.loads(a.set) if a.set else {}
    adapter = {"kind": a.adapter} if a.adapter else {}
    if a.rank:
        adapter["r"], adapter["alpha"] = a.rank, 2 * a.rank
    serve = None
    if a.serve:  # GGUF is served merged by llama.cpp; the others by vLLM, beside the base or merged
        gguf = a.serve.startswith("gguf")
        serve = {"engine": "llama.cpp" if gguf else "vllm", "quantization": a.serve, "merge": gguf}
    r = recipes.recipe(a.role, a.method, data=a.data, out=a.out, base=a.base, start=a.start, seed=a.seed,
                       adapter=adapter or None, serve=serve, **overrides)
    if a.output:
        recipes.save(r, a.output)
    else:
        _write(r, None)
    _err(f"{a.role} {a.method} on {r['base']}; then: syntropy train {a.output or 'RECIPE.json'}")


def cmd_train(a: argparse.Namespace) -> None:
    from . import train

    report = train.run(a.recipe, log=_err)
    _err(f"done in {report['seconds']} s: {report['adapter']}")


def eval_labels(data: str, rows: list[dict[str, Any]], given: str | None) -> list[str]:
    """A decision model's closed set of labels, as the trainer reads it: from the held-out examples and the training
    examples `build` wrote beside them (``sft.jsonl``), so a held-out file whose answers share one label is still
    scored. ``given`` ("allow,hold") overrides it."""
    if given:
        return [x.strip().lower() for x in given.split(",") if x.strip()]
    sft = Path(data).with_name("sft.jsonl")
    seen = _read_jsonl(str(sft)) if sft.exists() else []
    return evaluate.labels_of(rows + [x for x in seen if "messages" in x])


def cmd_eval(a: argparse.Namespace) -> None:
    rows = _read_jsonl(a.data)
    if not rows:
        raise ValueError(f"nothing to evaluate in {a.data}")
    extra = json.loads(a.extra) if a.extra else None
    labels = eval_labels(a.data, rows, a.labels)

    def model(name: str) -> synth.OpenAICompatTeacher:
        return synth.OpenAICompatTeacher(name, a.url, api_key_env=a.key_env, temperature=0.0, extra=extra)

    trained = evaluate.score(model(a.model), rows, limit=a.limit, labels=labels)
    out: dict[str, Any] = {"trained": {k: v for k, v in trained.items() if k != "results"}}
    each = {r["i"]: {"i": r["i"], "id": rows[r["i"]].get("id") or rows[r["i"]].get("source"), "trained": r["ok"],
                     "why": r["why"]} for r in trained["results"]}
    if a.base_model:
        base = evaluate.score(model(a.base_model), rows, limit=a.limit, labels=labels)
        out = evaluate.compare(base, trained)
        for r in base["results"]:
            each[r["i"]].update(base=r["ok"], base_why=r["why"])
    out["examples"] = list(each.values())  # which example passed and why, to look into
    _write(out, a.output)
    _err(json.dumps({k: out[k] for k in ("wins", "losses", "p", "verdict") if k in out} or out["trained"]))


def cmd_manifest(a: argparse.Namespace) -> None:
    report = json.loads(Path(a.report).read_text(encoding="utf-8"))
    data = json.loads(Path(a.data).read_text(encoding="utf-8")) if a.data else None
    m = artifacts.manifest(report, data=data, entries=_read_jsonl(a.journal))
    _write(m, a.output)
    _err(f"{m['id']} ({m['kind']}) for {', '.join(m['applies_to']['purposes'])}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="syntropy", description="Work Models from metrics, people's data and "
                                 "verified synthetic tasks.")
    ap.add_argument("--version", action="version", version=f"syntropy {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Any, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    sp = add("roles", cmd_roles, "the Work Models")
    sp.add_argument("-o", "--output")
    sp = add("plan", cmd_plan, "metrics → where to make data, and how much")
    sp.add_argument("--metrics", help="JSON lines of syntropy.metric/1")
    sp.add_argument("--journal", help="a neurograd.journal/1 export: people's verdicts as metrics too")
    sp.add_argument("--journal-role", default="reflex", choices=roles.ROLES)
    sp.add_argument("--budget", type=int, default=1000)
    sp.add_argument("--target", type=float, default=0.9)
    sp.add_argument("--min-total", type=int, default=20)
    sp.add_argument("-o", "--output")
    sp = add("synth", cmd_synth, "synthetic tasks where the plan says, verified")
    sp.add_argument("--plan", required=True)
    sp.add_argument("--families", action="append", default=[], help="FILE.py:NAME or module:NAME (repeatable)")
    sp.add_argument("--cases", help="fixed tasks as JSON lines")
    sp.add_argument("--teacher-url", help="an OpenAI-compatible base URL (vLLM, llama.cpp, Ollama, a provider)")
    sp.add_argument("--teacher-model", default="teacher")
    sp.add_argument("--teacher-key-env", help="the environment variable holding the teacher's key")
    sp.add_argument("--teacher-extra", help="JSON added to every request's body")
    sp.add_argument("--temperature", type=float, default=0.8)
    sp.add_argument("--samples", type=int, default=4)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("-o", "--output", required=True)
    sp = add("build", cmd_build, "one Work Model's training files")
    sp.add_argument("--role", required=True, choices=roles.ROLES)
    sp.add_argument("--synthesis")
    sp.add_argument("--journal")
    sp.add_argument("--trajectories", help="`neuronium export trajectories` output")
    sp.add_argument("--reference", help="reference records as JSON lines")
    sp.add_argument("--held-out", help="examples measured elsewhere, as JSON lines: their prompts are not trained on")
    sp.add_argument("--min-real", type=float, default=0.2)
    sp.add_argument("--eval-share", type=float, default=0.1)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("-o", "--output", required=True)
    sp = add("recipe", cmd_recipe, "write a training recipe")
    sp.add_argument("--role", required=True, choices=roles.ROLES)
    sp.add_argument("--method", default="sft", choices=recipes.METHODS)
    sp.add_argument("--data", required=True)
    sp.add_argument("--base")
    sp.add_argument("--start", help="an adapter to continue from")
    sp.add_argument("--adapter", choices=recipes.ADAPTERS, help="the adapter kind, instead of the role's default "
                    "(qlora needs a CUDA GPU)")
    sp.add_argument("--rank", type=int, help="the adapter's rank r (alpha is set to 2r)")
    sp.add_argument("--serve", choices=recipes.SERVING, help="how it is served, instead of the role's default "
                    "(gguf-*: merged and quantized for llama.cpp, e.g. a small reflex on a CPU)")
    sp.add_argument("--out", help="where the run writes its adapter (runs/ROLE-METHOD)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--set", help='hyperparameters as JSON, e.g. {"epochs": 3, "lr": 5e-5}')
    sp.add_argument("-o", "--output")
    sp = add("train", cmd_train, "run a recipe (needs the 'train' extra)")
    sp.add_argument("recipe")
    sp = add("eval", cmd_eval, "score a served model on people's held-out examples")
    sp.add_argument("--data", required=True)
    sp.add_argument("--url", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--base-model", help="the same examples on the base, compared pair by pair")
    sp.add_argument("--key-env")
    sp.add_argument("--extra", help="JSON added to every request's body")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--labels", help="a decision model's closed set of answers, e.g. allow,hold (by default read "
                    "from the examples and the sft.jsonl beside them)")
    sp.add_argument("-o", "--output")
    sp = add("manifest", cmd_manifest, "a trained Work Model as an artifact/1 manifest")
    sp.add_argument("report")
    sp.add_argument("--data")
    sp.add_argument("--journal")
    sp.add_argument("-o", "--output")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as exc:
        _err(f"syntropy: {exc}")
        return 1
    return 0
