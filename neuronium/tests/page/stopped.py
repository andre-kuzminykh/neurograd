"""The page of the graphs with a plan whose process was killed in the middle and which goes on (NG-1501): two orders are
read again by nobody, the letter that was under way is asked about, the rest is done. The process really dies. No network.

    python tests/page/stopped.py run.html [speed]
"""
# ruff: noqa: E501
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neuronium import Engine, ScriptedModel  # noqa: E402
from neuronium.tools.base import Tool, schema  # noqa: E402
from neuronium.web import recorded  # noqa: E402

DIES = "--dies" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT, SPEED = Path(ARGS[0] if ARGS else "stopped.html"), float(ARGS[1]) if len(ARGS) > 1 else 1.0
rnd = random.Random(5)

TASK = "Разбери заявки трёх кофеен, закажи у поставщика недостающее и запиши заказ в журнал"
PLAN = {"steps": [
    {"id": "s1", "kind": "tool", "name": "Прочитать заявки", "tool": "orders", "args": {"shop": "{{item}}"},
     "foreach": '["Север", "Маяк", "Полдень"]'},
    {"id": "s2", "kind": "tool", "name": "Посмотреть остатки", "tool": "stock", "args": {}, "after": ["s1"]},
    {"id": "s3", "kind": "llm", "name": "Посчитать, чего не хватает", "prompt": "Чего не хватает: заявки {{s1}}, склад {{s2}}"},
    {"id": "s4", "kind": "tool", "name": "Отправить заказ поставщику", "tool": "mail_send",
     "args": {"to": "zakaz@postavshik.example", "text": "{{s3}}"}},
    {"id": "s5", "kind": "tool", "name": "Записать заказ в журнал", "tool": "fs_write",
     "args": {"path": "журнал.md", "content": "{{s3}}"}, "after": ["s4"]},
    {"id": "s6", "kind": "llm", "name": "Отчитаться", "prompt": "Отчёт: {{s3}}", "after": ["s5"]}], "output": "s6"}
SAID = {"Чего не хватает": "Не хватает 12 кг эспрессо и 4 коробок стаканов",
        "Отчёт": "Заявки разобраны. Поставщику заказано 12 кг эспрессо и 4 коробки стаканов, заказ записан в журнал."}


def nap(a: float, b: float) -> None:
    time.sleep(rnd.uniform(a, b) * SPEED)


def think(req) -> str:
    nap(1.4, 2.2)
    asked = req.messages[-1].content
    return "ANSWER: " + next(v for k, v in SAID.items() if k in asked)


def slow(value, a: float = .7, b: float = 1.4):
    def handler(_req):
        nap(a, b)
        return value
    return handler


def tool(value: str, a: float, b: float):
    def fn(args, _t) -> str:
        nap(a, b)
        return value.format(**args)
    return fn


def sent(args, _t) -> str:
    nap(1.0, 1.4)
    if DIES:
        os._exit(3)  # the letter is gone, and nobody was told
    return "отправлено"


root = Path(os.environ.get("STOPPED_AT") or tempfile.mkdtemp())
model = ScriptedModel({"plan": slow(PLAN, 1.6, 2.2), "thought": think, "verify": slow({"pass": True, "score": .95, "issues": []}),
                       "distill": slow({"name": "order-what-is-missing", "description": "Заказ недостающего по заявкам", "doc": "Заявки, остатки, заказ."})})
engine = Engine(root, config={"model": {"provider": "openai", "name": "модель"}, "harness": {"fast_path": False, "parallel": 1},
                              "learn": {"explore": False}}, model=model, env={})
num = schema({"shop": "string"}, [])
engine.tools.add(Tool("orders", "Заявка кофейни.", num, tool("«{shop}»: 6 кг эспрессо, 2 коробки стаканов", .7, 1.1)))
engine.tools.add(Tool("stock", "Остатки на складе.", schema({}), tool("6 кг эспрессо, 2 коробки стаканов", .8, 1.2)))
engine.tools.add(Tool("mail_send", "Отправить письмо.", schema({"to": "string", "text": "string"}), sent, risk="write"))
engine.events.subscribe(lambda ev: None)


def person(request):
    if request["kind"] != "question":
        return True
    nap(2.6, 3.0)
    return "Да, сделано"


engine.approver = person
if DIES:
    engine.run(TASK, mode="plan")
    raise SystemExit("it was to die")
subprocess.run([sys.executable, __file__, str(OUT), str(SPEED), "--dies"], env={**os.environ, "STOPPED_AT": str(root)}, check=False)
time.sleep(1.5 * SPEED)
[run] = engine.runs.list(5)
engine.recover()
result = engine.resume(run["id"])
assert result.ok, result.error
page, graph = recorded(engine, engine.runs.get(run["id"]), "ru")
OUT.write_text(page, encoding="utf-8")
print(OUT, len(page), "·", [n["status"] for n in graph.steps("r1")], result.output)
engine.close()
if "STOPPED_AT" not in os.environ:
    shutil.rmtree(root, ignore_errors=True)
assert threading.active_count() < 20
