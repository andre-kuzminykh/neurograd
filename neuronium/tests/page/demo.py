"""The page of the graphs with something on it: the real engine with a scripted model, at a human pace. No network.

    python tests/page/demo.py run.html [speed]          one run as a file that plays it again
    python tests/page/demo.py --serve 8791 [speed]      the same engine behind the server: give it any task on the page

It shows what the graph can show: a plan, a step for each of three suppliers, the tool loop, a repair, words added on
the way, a check that sends the work back, a question before a file is written, a skill learned. ``speed`` .1 is ten
times faster. The pictures: ``node tests/page/shot.js`` (needs Playwright).
"""
# ruff: noqa: E401, E501, E701, E702, E741
import random
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neuronium import Engine, ScriptedModel
from neuronium.web import recorded
from neuronium.tools.base import Tool, schema, ToolError

SERVE = int(sys.argv[2]) if sys.argv[1:2] == ["--serve"] else 0
SPEED = float(sys.argv[3 if SERVE else 2]) if len(sys.argv) > (3 if SERVE else 2) else 1.0
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and not SERVE else Path("run.html")
rnd = random.Random(4)
def nap(a, b): time.sleep(rnd.uniform(a, b) * SPEED)

TASK = "Подготовь предложение для кофейни «Север»: сравни трёх поставщиков кофемашин, посчитай смету и напиши письмо"
PLAN = {"steps": [
    {"id": "s1", "kind": "tool", "name": "Прочитать бриф кофейни", "tool": "fs_read", "args": {"path": "бриф.txt"}},
    {"id": "s2", "kind": "tool", "name": "Найти поставщиков", "tool": "web_search", "args": {"query": "поставщики кофемашин с установкой"}},
    {"id": "s3", "kind": "agent", "name": "Изучить каждого поставщика", "task": "Узнай цену, срок и гарантию у поставщика {{item}}",
     "foreach": "{{s2}}", "after": ["s1", "s2"]},
    {"id": "s4", "kind": "tool", "name": "Посчитать смету", "tool": "calc", "args": {"expression": "сумма {{s3}}"}},
    {"id": "s5", "kind": "llm", "name": "Выбрать лучшего", "prompt": "Выбери поставщика по цене, сроку и гарантии: {{s3}}, смета {{s4}}", "strategy": "got"},
    {"id": "s6", "kind": "llm", "name": "Написать письмо", "prompt": "Письмо кофейне: {{s5}}"}],
    "output": "s6"}
REVISED = {"steps": [
    {"id": "s7", "kind": "tool", "name": "Узнать цену доставки", "tool": "http_get", "args": {"url": "https://delivery.example/tariff"}},
    {"id": "s8", "kind": "tool", "name": "Пересчитать смету с НДС и доставкой", "tool": "calc", "args": {"expression": "(412000 + 9000) * 1.2"}, "after": ["s7"]},
    {"id": "s9", "kind": "llm", "name": "Письмо с доставкой и НДС", "prompt": "Письмо кофейне: {{s5}}, смета {{s8}}"},
    {"id": "s10", "kind": "tool", "name": "Сохранить письмо", "tool": "fs_write", "args": {"path": "письмо.md", "content": "{{s9}}"}}],
    "output": "s9"}
AMEND = {"steps": [
    {"id": "s11", "kind": "tool", "name": "Уточнить срок поставки", "tool": "http_get", "args": {"url": "https://aroma.example/delivery"}},
    {"id": "s12", "kind": "llm", "name": "Письмо со сроком поставки", "prompt": "Дополни письмо {{s9}} сроком {{s11}}"},
    {"id": "s13", "kind": "tool", "name": "Сохранить письмо", "tool": "fs_write", "args": {"path": "письмо.md", "content": "{{s12}}"}}],
    "output": "s12"}
LETTER = "Здравствуйте! Предлагаем кофейне «Север» машину от «Арома»: 505 200 ₽ с НДС и доставкой, гарантия 24 месяца"

engine = None
def plan(req):
    text = "\n".join(m.content for m in req.messages if isinstance(m.content, str))
    if "Узнай цену, срок" not in text.split("Task:")[-1]:
        nap(1.6, 2.2); return PLAN
    who = next(w for w in ("Арома", "Кофемир", "Эспрессо-Сервис") if w in text.split("Task:")[-1])
    nap(.8, 1.6)
    if who == "Кофемир":
        return {"steps": []}  # no usable plan: the tool loop takes the task
    site = {"Арома": "aroma", "Эспрессо-Сервис": "espresso"}[who]
    return {"steps": [{"id": "s1", "kind": "tool", "name": "Открыть прайс", "tool": "http_get", "args": {"url": f"https://{site}.example/price"}},
                      {"id": "s2", "kind": "tool", "name": "Открыть условия гарантии", "tool": "http_get", "args": {"url": f"https://{site}.example/warranty"}},
                      {"id": "s3", "kind": "llm", "name": "Свести цену, срок и гарантию", "prompt": f"Сведи про {who}: {{{{s1}}}} {{{{s2}}}}"}], "output": "s3"}
def revise(req): nap(1.4, 2.0); return REVISED
def amend(req): nap(1.2, 1.8); return AMEND
def loop(req):
    text = "\n".join(m.content for m in req.messages if isinstance(m.content, str))
    who = next((w for w in ("Арома", "Кофемир", "Эспрессо-Сервис") if w in text), "Арома")
    turns = sum(m.role == "assistant" for m in req.messages)
    nap(.9, 2.2)
    site = {"Арома": "aroma", "Кофемир": "coffeemir", "Эспрессо-Сервис": "espresso"}[who]
    if turns == 0:
        return {"text": f"Начну с прайса и условий «{who}».", "tool_calls": [
            {"name": "http_get", "arguments": {"url": f"https://{site}.example/price"}},
            {"name": "http_get", "arguments": {"url": f"https://{site}.example/warranty"}}]}
    if turns == 1 and who == "Эспрессо-Сервис":
        return {"text": "Цены на сайте нет, поищу отзывы с ценой.", "tool_calls": [{"name": "web_search", "arguments": {"query": f"{who} цена кофемашина"}}]}
    return {"Арома": "«Арома»: 412 000 ₽, гарантия 24 месяца", "Кофемир": "«Кофемир»: 455 000 ₽, гарантия 12 месяцев",
            "Эспрессо-Сервис": "«Эспрессо-Сервис»: около 430 000 ₽, гарантия 12 месяцев"}[who]
def thought(req):
    nap(.8, 2.4)
    p = req.purpose
    text = req.messages[-1].content if isinstance(req.messages[-1].content, str) else ""
    if p == "thought.score": return {"score": rnd.choice([0.6, 0.7, 0.8, 0.9])}
    if p == "thought.critique": return "Гарантия учтена, срок поставки не назван."
    if "Сведи про Арома" in text: return "ANSWER: «Арома»: 412 000 ₽, гарантия 24 месяца"
    if "Сведи про" in text: return "ANSWER: «Эспрессо-Сервис»: около 430 000 ₽, гарантия 12 месяцев"
    if "сроком" in text or "Дополни" in text: return f"ANSWER: {LETTER}, срок поставки 10 дней."
    if "Письмо" in text: return f"ANSWER: {LETTER}."
    return "ANSWER: Лучше «Арома»: дешевле на 18 000 ₽ и гарантия вдвое длиннее."
def verify(req):
    nap(1.0, 1.6)
    text = "\n".join(m.content for m in req.messages if isinstance(m.content, str))
    if "10 дней" in text.split("## Result")[-1] or verify.n >= 4 and "10 дней" in text: ok = True
    else: ok = "поставщика" in text and "Узнай цену" in text
    verify.n += 1
    return {"pass": ok, "score": .94 if ok else .55, "issues": [] if ok else ["В письме не назван срок поставки"]}
verify.n = 0
def repair(req):
    nap(.8, 1.2)
    if "espresso" in req.messages[-1].content:
        return {"action": "replace", "why": "прайса на сайте нет, цену ищем в отзывах", "step": {"id": "s1", "kind": "tool", "name": "Найти цену в отзывах",
                "tool": "web_search", "args": {"query": "Эспрессо-Сервис цена кофемашина отзывы"}}}
    return {"action": "replace", "why": "calc считает числа, а получил текст: сумма названа прямо",
    "step": {"id": "s4", "kind": "tool", "name": "Посчитать смету по ценам", "tool": "calc", "args": {"expression": "412000 + 0"}}}
def distill(req): nap(.8, 1.1); return {"name": "предложение-с-выбором-поставщика", "description": "Сравнить поставщиков, посчитать смету и написать письмо", "doc": "Изучить каждого, посчитать, выбрать, написать."}

root = Path(tempfile.mkdtemp(prefix="neuronium-page-"))
def folder():  # a project with something in it: notes that name each other, tables, code
    for topic, n in (("поставщики", 26), ("клиенты", 40), ("сметы", 18), ("письма", 30), ("исследования", 55)):
        (root / "материалы" / topic).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            other = rnd.randrange(n)
            (root / "материалы" / topic / f"{topic}-{i:02}.md").write_text(f"# {topic.capitalize()} {i}\n\nСм. также [{topic} {other}]({topic}-{other:02}.md).\n\n| Что | Сколько |\n|---|---|\n| Срок | {i + 3} дней |\n", encoding="utf-8")
    (root / "код").mkdir()
    (root / "код" / "смета.py").write_text("from . import цены\n\n\ndef итог(сумма, доставка):\n    return (сумма + доставка) * 1.2\n", encoding="utf-8")
    (root / "код" / "цены.py").write_text("МАШИНА = 412_000\n", encoding="utf-8")
    (root / "цены.csv").write_text("поставщик,цена,гарантия\nАрома,412000,24\nКофемир,455000,12\n", encoding="utf-8")
folder()
(root / "бриф.txt").write_text("Кофейня «Север», 40 мест, нужна машина на 2 группы, бюджет до 520 000 ₽", encoding="utf-8")
model = ScriptedModel({"plan": plan, "plan.revise": revise, "plan.amend": amend, "loop": loop, "thought": thought, "verify": verify,
                       "repair": repair, "distill": distill, "*": "ok"}, name="scripted")
engine = Engine(root, config={"model": {"provider": "openai", "name": "scripted"},
                              "harness": {"fast_path": False, "engine": "plan", "check_rounds": 1, "link_sources": False}, "learn": {"explore": False, "auto_skills": True}}, model=model, env={})
SITES = {"aroma.example/price": "Группа 2: 412 000 ₽", "aroma.example/warranty": "24 месяца", "coffeemir.example/price": "455 000 ₽",
         "coffeemir.example/warranty": "12 месяцев", "delivery.example/tariff": "9 000 ₽ по городу", "aroma.example/delivery": "Срок поставки 10 дней", "espresso.example/warranty": "12 месяцев"}
def get(args, t):
    nap(.6, 1.8)
    for k, v in SITES.items():
        if k in args["url"]: return v
    raise ToolError("HTTP 404: страницы с ценами нет")
def search(args, t):
    nap(.7, 1.5)
    if "Эспрессо" in args["query"]: return "отзыв: взяли за 430 тысяч"
    return "Арома\nКофемир\nЭспрессо-Сервис"
engine.tools.add(Tool("http_get", "Open a page", schema({"url": "string"}, ["url"]), get, "network"))
engine.tools.add(Tool("web_search", "Search the web", schema({"query": "string"}, ["query"]), search, "network"))
def approve(req): nap(1.6, 2.2); return True
if not SERVE:
    engine.approver = approve
engine.tools.policy.allow += ["http_get", "web_search", "calc"]
engine.playbook.add("strategy", "Сравнивая поставщиков, называй цену, срок и гарантию каждого", source="person")
engine.playbook.add("format", "Цены в письмах указывай с НДС", source="person")
said = threading.Event()
def on(ev):
    if ev["type"] == "op.start" and ev["node"] == "s5" and ev["data"].get("depth", 0) == 0 and not said.is_set():
        said.set()
        threading.Timer(1.2 * SPEED, lambda: engine.steer("last", "Добавь доставку и укажи цены с НДС")).start()
engine.events.subscribe(on)
if SERVE:
    from http.server import ThreadingHTTPServer

    from neuronium.serve.http import Api, make_handler
    server = ThreadingHTTPServer(("127.0.0.1", SERVE), make_handler(Api(engine, token="", approval_timeout=300)))
    server.daemon_threads = True
    print(f"http://127.0.0.1:{SERVE}/watch", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
else:
    r = engine.run(TASK)
    OUT.write_text(recorded(engine, engine.runs.get(r.run_id), lang="ru")[0], encoding="utf-8")
    print(r.status, r.run_id, OUT)
shutil.rmtree(root, ignore_errors=True)
