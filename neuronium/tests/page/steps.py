"""The page of the graphs with a task done by the tool loop, which works by a list of steps (NG-704): the list as it is
sent, a step added and one dropped on the way, a person's words, the history summed up, a check that sends the work back.
No network.

    python tests/page/steps.py run.html [speed] [--no-list]      ``--no-list``: the same work with no list of steps
"""
# ruff: noqa: E501
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neuronium import Engine, ScriptedModel  # noqa: E402
from neuronium.tools.base import Tool, schema  # noqa: E402
from neuronium.web import recorded  # noqa: E402

LISTED = "--no-list" not in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT, SPEED = Path(ARGS[0] if ARGS else "steps.html"), float(ARGS[1]) if len(ARGS) > 1 else 1.0
rnd = random.Random(7)

TASK = "Собери новости трёх конкурентов за неделю и подготовь сводку для директора"
A, B, C = "Найти новости трёх конкурентов", "Прочитать статьи", "Сверить даты и источники"
D, E, F = "Написать сводку", "Сохранить сводку в файл", "Посмотреть канал «Кофемира»"


def nap(a: float, b: float) -> None:
    time.sleep(rnd.uniform(a, b) * SPEED)


def call(name: str, **args):
    return {"name": name, "arguments": args}


def steps(*items: str, why: str = ""):
    rows = [{"state": state, "what": what} for state, _, what in (i.partition(" ") for i in items)]
    return [call("steps", steps=rows, **({"why": why} if why else {}))] if LISTED else []


def turn(text: str, *calls):
    return {"text": text, "tool_calls": [c for some in calls for c in (some if isinstance(some, list) else [some])]}


TURNS = [
    turn("Начну с поиска новостей.", steps(f"now {A}", f"next {B}", f"next {C}", f"next {D}", f"next {E}"),
         call("web_search", query="Арома новости недели"), call("web_search", query="Кофемир новости недели"),
         call("web_search", query="Эспрессо-Сервис новости недели")),
    turn("Есть статьи о двух из трёх, открываю их.", steps(f"done {A}", f"now {B}", f"next {C}", f"next {D}", f"next {E}"),
         call("http_get", url="https://aroma.example/news"), call("http_get", url="https://espresso.example/blog")),
    turn("", steps(f"done {A}", f"done {B}", f"now {F}", f"next {D}", f"next {E}",
                   why="О «Кофемире» статей нет, но у него есть канал; даты названы в самих статьях"),
         call("http_get", url="https://coffeemir.example/channel")),
    turn("Цены есть в прайсах, смотрю оба.", call("http_get", url="https://aroma.example/price"),
         call("http_get", url="https://coffeemir.example/price")),
    turn("", steps(f"done {A}", f"done {B}", f"done {F}", f"done {D}", f"now {E}"),
         call("fs_write", path="сводка.md", content="Сводка: «Арома» открыла склад, «Кофемир» снизил цены.")),
    "Сводка готова: «Арома» открыла склад, «Кофемир» снизил цены на 5 %, «Эспрессо-Сервис» нанимает инженеров.",
    turn("Дат в сводке нет, уточняю.", call("http_get", url="https://aroma.example/news/warehouse")),
    "Сводка готова: 12 мая «Арома» открыла склад, 14 мая «Кофемир» снизил цены на 5 %, 15 мая «Эспрессо-Сервис» начал "
    "нанимать инженеров. Она лежит в файле сводка.md.",
]
PAGES = {"news/warehouse": "Склад открыт 12 мая.", "news": "Склад на 4 000 м² открыт. " * 40, "blog": "Ищем инженеров. " * 60,
         "channel": "С 14 мая цены ниже на 5 %. " * 30, "aroma.example/price": "Группа 2: 412 000 ₽", "price": "Группа 2: 432 000 ₽"}
turns = iter(TURNS)


def loop(_req):
    nap(.9, 2.0)
    return next(turns)


def verify(_req):
    nap(.8, 1.3)
    verify.n += 1
    return {"pass": verify.n > 1, "score": .93 if verify.n > 1 else .5,
            "issues": [] if verify.n > 1 else ["В сводке не названы даты"]}


verify.n = 0


def compact(_req):
    nap(.8, 1.2)
    return "Новости «Аромы» и «Эспрессо-Сервиса» прочитаны, у «Кофемира» открыт канал."


def get(args, _t):
    nap(.6, 1.6)
    return next(text for part, text in PAGES.items() if part in args["url"])


def search(args, _t):
    nap(.7, 1.5)
    return "ничего за неделю" if "Кофемир" in args["query"] else f"1. {args['query']}: статья на сайте"


root = Path(tempfile.mkdtemp(prefix="neuronium-page-"))
engine = Engine(root, config={"model": {"provider": "openai", "name": "scripted"},
                              "harness": {"fast_path": False, "link_sources": False, "steps": LISTED, "context_tokens": 2600},
                              "learn": {"explore": False, "auto_skills": False}},
                model=ScriptedModel({"loop": loop, "verify": verify, "compact": compact, "*": "ok"}, name="scripted"), env={})
engine.tools.add(Tool("http_get", "Open a page", schema({"url": "string"}, ["url"]), get, "network"))
engine.tools.add(Tool("web_search", "Search the web", schema({"query": "string"}, ["query"]), search, "network"))
engine.tools.policy.allow += ["http_get", "web_search"]


def approve(_req):
    nap(1.4, 2.0)
    return True


engine.approver = approve
engine.playbook.add("strategy", "В сводке называй источник и дату каждой новости", source="person")
heard = []


def on(ev):
    if ev["type"] == "tool.call" and "channel" in str(ev["data"].get("args")) and not heard:
        heard.append(threading.Timer(.2 * SPEED, lambda: engine.steer("last", "Добавь и цены конкурентов")))
        heard[0].start()


engine.events.subscribe(on)
r = engine.run(TASK, mode="loop")
OUT.write_text(recorded(engine, engine.runs.get(r.run_id), lang="ru")[0], encoding="utf-8")
print(r.status, r.run_id, OUT)
for kind in ("loop.steps", "loop.compacted", "loop.sent_back", "person.heard"):
    print(kind, len(engine.events.of_run(r.run_id, (kind,))))
engine.close()
shutil.rmtree(root, ignore_errors=True)
