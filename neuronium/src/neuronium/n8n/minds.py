"""The nodes of n8n that ask a model, as steps that ask one here (docs/BY-HAND.md, "A step that asks a model").

There a model, a memory, tools and the form of the answer are nodes of their own, plugged into the one that asks; here they
are what one step says of itself. A tool of an agent is a step that it may use, and what makes a step of a node makes a tool
of it as well: whatever can be done by a step, an agent can do.

The models that a file names are not taken over: the steps ask those of the settings, and the report says which were asked
there.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from typing import Any, Callable, Iterable

from ..skills.form import FormError, schema_of
from ..skills.ir import LOOP_CALLS
from ..util import clip
from . import texts
from .canvas import Canvas, Node
from .lay import FINISH, LEFT_OUT, MAKERS, CannotBe, Laying, calls_itself, maker, part_called, slug
from .nodes import readable
from .request import host_of
from .texts import formula, group, is_counted, text

SYSTEM, PERSON, MODEL = "system", "user", "assistant"  # who said a message
_WHO = {"SystemMessagePromptTemplate": SYSTEM, "HumanMessagePromptTemplate": PERSON, "AIMessagePromptTemplate": MODEL,
        "system": SYSTEM, "developer": SYSTEM, "assistant": MODEL, "model": MODEL}
_CHAT = "chatTrigger"


# -- what a step is told ------------------------------------------------------------------------------------------------------
def _words(said: Iterable[tuple[str, Any]]) -> tuple[str, str]:
    """Messages as the standing instructions of a step and what it works on. What the model is to have said itself stands
    in the question as a conversation."""
    told = [(who, str(t)) for who, t in said if str(t).strip()]
    rules = [t for who, t in told if who == SYSTEM]
    rest = [(who, t) for who, t in told if who != SYSTEM]
    if not rest:  # one that has only instructions is asked with them
        return "", "\n\n".join(rules)
    if any(who == MODEL for who, _ in rest):
        last = rest.pop()[1] if rest[-1][0] == PERSON else "Go on."
        lines = "\n".join(f"{'You' if who == MODEL else 'They'}: {t}" for who, t in rest)
        return "\n\n".join(rules), f"What was said before:\n{lines}\n\n{last}"
    return "\n\n".join(rules), "\n\n".join(t for _, t in rest)


def _problem(n: Node) -> Any:
    """What it works on: the text it has, else what a chat before it said."""
    given = n.has.get("text", n.has.get("prompt"))
    if given is not None:
        return text(given)
    if str(n.has.get("promptType") or "").strip("=") == "define":
        return ""
    if n.has.get("promptType") == "guardrails":
        return formula("$json.guardrailsInput")
    said = {1: "input", 1.1: "chat_input", 1.2: "chat_input"}.get(n.version, "chatInput") if n.type == "chainLlm" else "chatInput"
    return formula(f"$json.{said}")


def _picture(name: Any) -> str:
    """A file of the row that a model is to look at. Without it the step fails: a picture nobody saw is not described."""
    name = str(name or "data").strip()
    code = f"$binary.{name}" if re.fullmatch(r"[A-Za-z_]\w*", name) else f"$binary[{texts.as_code(name)}]"
    return "{{= " + code + " }}"


def _named(n: Node, i: int, what: str) -> str:
    """What the ``i``-th step of a node gave for this row, by its name: the steps after it work on the rows that came to
    the node, not on what that step made of them."""
    return f"$({json.dumps(f'{n.name} ({i})', ensure_ascii=False)}).all()[$itemIndex].{what}"


def _ask(n: Node, b: Laying, prompt: Any, gives: str, *, shown: Iterable[str] = (), urls: Iterable[Any] = (), kind: str = "llm",
         **more: Any) -> dict[str, Any]:
    """A step that asks a model about every row that came. ``urls``: pictures by their addresses, which steps of their own
    fetch before it."""
    pictures, urls, after = list(shown), list(urls), None
    if not str(prompt).strip() and not pictures and not urls:
        raise CannotBe("it does not say what it asks the model")
    if urls:
        after = b.came(n)
        for i, url in enumerate(urls, 1):
            b.tool(n, "http_request", {"url": text(url), "answer": "file", "into": "picture"}, after=after)
            pictures.append("{{= " + _named(n, i, "binary.picture") + " }}")
    return b.step(n, kind, after=after, **{"task" if kind == "agent" else "prompt": prompt}, **more,
                  pictures=pictures[0] if len(pictures) == 1 else pictures, foreach="$input", gives=gives)


def _pace(options: dict[str, Any]) -> dict[str, Any]:
    """How many it asks at once, and how long it rests between them."""
    said = options.get("batching")
    said = said.get("batch", said) if isinstance(said, dict) else {}
    size, rest = _count(said.get("batchSize")), _count(said.get("delayBetweenBatches"))
    return {**({"at_once": size} if size else {}), **({"pace": round(rest / 1000 / max(1, size), 3)} if rest else {})}


def _count(value: Any) -> int:
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return 0


# -- the form of its answer ---------------------------------------------------------------------------------------------------
_USUAL = {"state": "California", "cities": ["Los Angeles", "San Francisco"]}  # what a parser asks for that says nothing


def _form(n: Node, b: Laying) -> Any:
    """The form of the answer (``Op.form``), by the parser that is plugged in; None: there is none."""
    if n.has.get("hasOutputParser") is False:
        return None
    return next((_form_by(p, b) for p in b.part(n, "outputParser")), None)


def _form_by(p: Node, b: Laying) -> Any:
    if p.type == "outputParserAutofixing":  # it asks once more when the answer is in another form: so does every step here
        return next((_form_by(q, b) for q in b.part(p, "outputParser")), None)
    if p.type == "outputParserItemList":
        return {"type": "array", "items": {"type": "string"}}
    if p.type != "outputParserStructured":
        raise CannotBe(f"the form of its answer is read by {p.type!r}, which is not known here")
    has = p.has
    given = has.get("jsonSchema") if p.version < 1.2 else has.get("inputSchema") if has.get("schemaType") == "manual" else \
        has.get("jsonSchemaExample")
    given = given or has.get("inputSchema") or has.get("jsonSchemaExample") or has.get("jsonSchema") or has.get("jsonExample")
    if not given:
        b.book.tell(p, "", "it says nothing of the form of the answer: there the example of the node stands then, a state and "
                           "its cities; write your own")
        given = _USUAL
    return _as_form(given, p, b)


def _as_form(value: Any, p: Node, b: Laying) -> Any:
    """A JSON Schema or an example, as a step says it; one with formulas in it is filled in when the step is made."""
    if is_counted(value):
        return text(value)
    try:
        made = json.loads(value.strip().removeprefix("="), strict=False) if isinstance(value, str) else value
        schema_of(made)
    except (ValueError, FormError) as exc:
        why = f"the form of the answer cannot be read: {exc}"
        b.book.tell(p, FINISH, why)
        raise CannotBe(why) from None
    return made


# -- the conversation it goes on with -----------------------------------------------------------------------------------------
_KEPT = {"memoryBufferWindow": "", "memoryPostgresChat": "Postgres", "memoryRedisChat": "Redis", "memoryMongoDbChat": "MongoDB",
         "memoryXata": "Xata", "memoryZep": "Zep", "memoryMotorhead": "Motorhead"}


def _talk(n: Node, b: Laying) -> Any:
    """The conversation of a step (``Op.talk``), by the memory that is plugged in."""
    for m in b.part(n, "memory"):
        if m.type not in _KEPT:
            b.book.tell(m, FINISH, f"a conversation kept by {m.type!r} is not known here")
            return None
        if _KEPT[m.type]:
            b.book.tell(m, "", f"there the conversation is kept in {_KEPT[m.type]}; here the process keeps it itself, and what "
                               "was said there is not brought over")
        given = m.has.get("sessionKey")
        if m.has.get("sessionIdType") == "customKey" and not str(given or "").strip("= \n"):
            b.book.tell(m, FINISH, "it does not say whose conversation it is: write its key")
            return None
        if given and m.has.get("sessionIdType") != "fromInput":
            key = text(given)
        elif m.version < 1.1:
            key = "chat_history"
        else:
            chat = next((c.name for c in b.book.board.nodes.values() if c.type == _CHAT), "")
            said = f" || $({json.dumps(chat, ensure_ascii=False)}).first().json.sessionId" if chat else ""
            key = formula(f"$json.sessionId{said}")
        last = m.has.get("contextWindowLength", 5)
        return key if last == 5 else {"key": key, "last": text(last)}
    return None


# -- an agent -------------------------------------------------------------------------------------------------------------------
@maker("agent")
def agent(n: Node, b: Laying) -> None:
    if n.has.get("agent") == "sqlAgent":
        raise CannotBe("it looks up a database by itself (an SQL agent)")
    said, options = _agent(n, b), n.has.get("options") or {}
    form, tools = said.pop("form"), said.pop("tools")
    more: dict[str, Any] = {"at_once": 1} if said["talk"] is not None else {}  # one conversation goes on message by message
    more.update(_pace(options))
    if tools:
        said["tools"] = tools
    else:
        said.pop("turns", None)
    if options.get("returnIntermediateSteps"):
        b.say(n, "there it gives what its tools did as well (intermediateSteps); here that is in the history of the run")
    _ask(n, b, said.pop("task"), "output", kind="agent" if tools else "llm", form=form, **said, **more)


def _agent(n: Node, b: Laying) -> dict[str, Any]:
    """What a step of an agent says: of one that works by itself, and of one that another uses as a tool."""
    options = n.has.get("options") or {}
    most, looks = options.get("maxIterations"), options.get("passthroughBinaryImages")
    if looks or looks is None and _has_pictures(n, b):
        shown = ['{{=? Object.values($binary).filter(f => f.mimeType.startsWith("image/")) }}']
    else:
        shown = []
    if n.has.get("needsFallback"):
        b.say(n, _SECOND)
    return {"task": _problem(n), "system": text(options.get("systemMessage") or ""), "form": _form(n, b), "talk": _talk(n, b),
            "tools": _tools(n, b), "shown": shown, **({"turns": text(most)} if most not in (None, "") else {})}


_SECOND = "there a second model answers when the first one fails; here the settings say which models there are"


def _has_pictures(n: Node, b: Laying) -> bool:
    """Whether what comes right before a node brings files: an agent there is shown the pictures among them."""
    board = b.book.board
    return any(_gives_files(board.nodes[l.src]) for l in board.into(n.name) if l.src in board.nodes)


def _gives_files(n: Node) -> bool:
    has, options = n.has, n.has.get("options") or {}
    if n.type == "httpRequest":
        return (options.get("response") or {}).get("response", {}).get("responseFormat") == "file" or has.get("responseFormat") == "file"
    if n.type == "formTrigger":
        return any(f.get("fieldType") == "file" for f in group(has.get("formFields"), "values"))
    if n.type == "telegramTrigger":
        return bool((has.get("additionalFields") or {}).get("download"))
    what = str(has.get("operation") or "")
    return n.type == _CHAT and bool(options.get("allowFileUploads")) or n.type == "editImage" or n.type == "readWriteFile" and \
        what in ("", "read") or n.type == "telegram" and has.get("resource") == "file" or n.type in ("googleDrive", "dropbox", "awsS3",
                                                                                                     "ftp") and what == "download"


# -- its tools ------------------------------------------------------------------------------------------------------------------
TOOLS: dict[str, Callable[[Node, Laying], Any]] = {}  # what a node becomes that only an agent can use, by its type


def tool(*types: str) -> Callable[[Callable[[Node, Laying], Any]], Callable[[Node, Laying], Any]]:
    def kept(f: Callable[[Node, Laying], Any]) -> Callable[[Node, Laying], Any]:
        TOOLS.update(dict.fromkeys(types, f))
        return f
    return kept


def _tools(n: Node, b: Laying) -> list[Any]:
    """What an agent may call: the names of our own tools, and steps with what the model fills in left open. One that
    cannot be a step yet stays among them and says so when it is called."""
    out: list[Any] = []
    called: set[str] = set(LOOP_CALLS)
    for t in b.part(n, "tool"):
        b.book.tell(t)
        if t.off:
            b.book.tell(t, LEFT_OUT, "it is switched off there")
            continue
        outer = texts.UNREAD.get()
        texts.UNREAD.set(unread := [])
        try:
            made = (TOOLS.get(t.type) or _as_step)(t, b)
            if unread:
                b.book.tell(t, FINISH, "write in what is meant: " + ", ".join(clip(u, 60) for u in dict.fromkeys(unread)))
        except CannotBe as exc:
            b.book.tell(t, FINISH, str(exc))
            made = {"kind": "code", "code": "fail", "args": {"message": f"{t.name} is not finished yet, it cannot be used"},
                    "meta": {"was": {"type": t.type, "settings": t.has}}}
        finally:
            texts.UNREAD.set(outer)
        for one in made if isinstance(made, list) else [made]:
            if isinstance(one, dict):
                one = {"name": _tool_name(t, called), "about": _about(t), **one}
                called.add(one["name"])
            if one and one not in out:
                out.append(one)
    return out


def _tool_name(t: Node, called: set[str]) -> str:
    """The name the agent calls a tool by: as there, since what the agent is told often names it."""
    given = t.has.get("name") if t.type in ("toolWorkflow", "toolCode", "toolVectorStore") else ""
    plain = re.sub(r"[^A-Za-z0-9_-]+", "_", str(given if given and not is_counted(given) else t.name)).strip("_-")[:60]
    word = plain if re.search("[A-Za-z]", plain) else slug(t.name, "tool")
    word = f"{word}_tool" if word in LOOP_CALLS or word.startswith("skill__") else word
    made, k = word, 1
    while made in called:
        k += 1
        made = f"{word}_{k}"
    return made


def _about(t: Node) -> Any:
    said = text(t.has.get("toolDescription") or t.has.get("description") or "")
    return said if str(said).strip() else t.note or t.name


def _as_step(t: Node, b: Laying) -> Any:
    """A node of a service used as a tool (``gmailTool``): the step that the node is (``gmail``), and what the agent is to
    fill in stands in it as it does there. Several steps are a group."""
    kind = t.type.removesuffix("Tool")
    if kind not in MAKERS:
        raise CannotBe(f"there is no step for the node {t.type!r} yet")
    node = replace(t, type=kind, settings={})
    one = Laying(Canvas(nodes={t.name: node}), b.book)
    MAKERS[kind](node, one)
    if len(one.steps) == 1:
        return {k: v for k, v in one.steps[0].items() if k in ("kind", "tool", "code", "args", "graph", "inputs", "system", "prompt", "task",
                                                                "form", "pictures")}
    begin = {"id": one.free("asked"), "kind": "code", "code": "start"}
    return {"kind": "skill", "graph": {"steps": [begin, {**one.steps[0], "after": begin["id"]}, *one.steps[1:]],
                                       "output": one.steps[-1]["id"]}}


def _fill(name: str, about: str = "", kind: str = "string", *, needed: bool = True) -> str:
    """What the model is to fill in, as a part of a formula."""
    said = [name, about, {"integer": "number", "array": "json", "object": "json"}.get(kind, kind)]
    return f"$fromAI({', '.join(json.dumps(s, ensure_ascii=False) for s in said)}{'' if needed else ', null'})"


def _asked_for(t: Node, b: Laying) -> list[tuple[str, str]]:
    """What a model fills in of a tool that has a schema there: each field, and the formula that asks for it."""
    if not t.has.get("specifyInputSchema"):
        return []
    value = t.has.get("inputSchema") if t.has.get("schemaType") == "manual" else t.has.get("jsonSchemaExample")
    if is_counted(value) or not value:
        raise CannotBe("what the model is to fill in is counted there: write it out" if value else
                       "it does not say what the model is to fill in")
    schema = schema_of(_as_form(value, t, b))
    needed = set(schema.get("required") or [])
    return [(str(name), _fill(re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)), str((said or {}).get("description") or ""),
                              str((said or {}).get("type") or "string"), needed=name in needed))
            for name, said in (schema.get("properties") or {}).items() if isinstance(said, dict)]


@tool("toolWorkflow")
def _workflow_tool(t: Node, b: Laying) -> Any:
    """A part of the workflow that the agent runs: a group."""
    if not calls_itself(t):
        raise CannotBe("it holds a workflow of its own: bring that one over as a process by itself" if t.has.get("source") == "parameter"
                       else "it calls another workflow: bring that one over too, and use its steps here")
    return {"kind": "skill", "inputs": _given(t, b), "graph": part_called(b)}


def _given(t: Node, b: Laying) -> dict[str, Any]:
    """The row that a workflow used as a tool begins with."""
    said = t.has.get("workflowInputs")
    if t.version >= 2 and isinstance(said, dict) and (said.get("schema") or said.get("value")):
        value = said.get("value")
        return {str(k): text(v) for k, v in value.items() if v is not None} if isinstance(value, dict) else {}
    fields = _asked_for(t, b)
    made: dict[str, Any] = {"query": {name: formula(code) for name, code in fields} if fields else
                            formula(_fill("query", "what it is to look for or to do, in words"))}
    for f in group(t.has.get("fields"), "values"):
        if f.get("name"):
            made[str(f["name"])] = text(f.get(str(f.get("type") or "stringValue"), ""))
    return made


@tool("toolCode")
def _program_tool(t: Node, b: Laying) -> Any:
    if str(t.has.get("language") or "javaScript") != "javaScript":
        raise CannotBe("its program is in Python; a program here is in the everyday part of JavaScript")
    program = str(t.has.get("jsCode") or "")
    names = readable(program)
    if "query" in names:  # what the model said, by the name it has there
        fields = _asked_for(t, b)
        said = "{" + ", ".join(f"{json.dumps(name, ensure_ascii=False)}: {code}" for name, code in fields) + "}" if fields else \
            _fill("query", "what it is to work on")
        program = f"const query = {said};\n{program}"
    return {"kind": "code", "code": "script", "args": {"program": program}}


@tool("agentTool")
def _agent_tool(t: Node, b: Laying) -> Any:
    said = _agent(t, b)
    form, tools, shown = said.pop("form"), said.pop("tools"), said.pop("shown")
    task = said.pop("task")
    if not str(task).strip():
        raise CannotBe("it does not say what the agent works on")
    said.update({"pictures": shown[0] if shown else None, "form": form, **({"tools": tools} if tools else {})})
    if not tools:
        said.pop("turns", None)
    return {"kind": "agent" if tools else "llm", "task" if tools else "prompt": task,
            **{k: v for k, v in said.items() if v not in (None, "", [])}}


@tool("toolCalculator")
def _calculator(t: Node, b: Laying) -> Any:
    return "calc"


@tool("toolThink")
def _think(t: Node, b: Laying) -> Any:
    """A place to think in: it gives back what the agent wrote. Only one that says how to think is worth a tool."""
    if not str(t.has.get("description") or "").strip("= \n"):
        b.book.tell(t, LEFT_OUT, "an agent here thinks before it calls a tool; it needs none for that")
        return None
    return {"kind": "code", "code": "script", "args": {"program": f"return {_fill('thought', 'what you think')};"}}


@tool("toolSerpApi")
def _search(t: Node, b: Laying) -> Any:
    more = {k: text(v) for k, v in (t.has.get("options") or {}).items() if k in ("gl", "hl", "location", "google_domain") and v}
    return {"about": "Looks something up with Google", "kind": "tool", "tool": "http_request",
            "args": {"url": "https://serpapi.com/search.json", "query": {"q": formula(_fill("query", "what to look for")), **more},
                     "connection": b.book.need(t, "serpapi", "query", "serpapi.com", next(iter(t.sign.values()), ""))}}


@tool("toolWikipedia")
def _wikipedia(t: Node, b: Laying) -> Any:
    """What the first pages say that it finds: Wikipedia answers without a key."""
    return {"about": "Looks something up in Wikipedia: the beginning of the first pages found", "kind": "tool", "tool": "http_request",
            "args": {"url": "https://en.wikipedia.org/w/api.php",
                     "query": {"action": "query", "format": "json", "generator": "search", "gsrlimit": 3, "prop": "extracts", "exintro": 1,
                               "explaintext": 1, "gsrsearch": formula(_fill("query", "what to look for, in a few words"))}}}


@tool("mcpClientTool")
def _server(t: Node, b: Laying) -> Any:
    """The tools of a server (MCP): all of them, or the ones that were chosen."""
    name = _connected(t, b)
    chosen = t.has.get("includeTools") if t.has.get("include") == "selected" else None
    if t.has.get("include") == "except" and t.has.get("excludeTools"):
        b.book.tell(t, "", "there the agent may not use " + ", ".join(map(str, t.has["excludeTools"])) + ": forbid them in the rules (permissions)")
    return [f"mcp__{name}__{re.sub(r'[^A-Za-z0-9_-]', '_', str(c))}" for c in chosen] if isinstance(chosen, list) and chosen else \
        [f"mcp__{name}__*"]


def _connected(n: Node, b: Laying) -> str:
    """The name of a server of tools, which is to be added to the settings."""
    url = n.has.get("endpointUrl") or n.has.get("sseEndpoint") or ""
    name = b.book.need(n, n.name, "mcp", host_of(url), str(url).removeprefix("="))
    b.book.tell(n, "", f"add the server {name!r} to the settings (mcp_servers)" + ("" if url else ": the file does not say its address"))
    return name


@maker("mcpClient")
def server(n: Node, b: Laying) -> None:
    """One tool of such a server, called by a step."""
    has = n.has
    named = has.get("tool", has.get("toolName"))
    named = named.get("value") if isinstance(named, dict) else named
    if not named or is_counted(named) or has.get("operation") not in (None, "executeTool"):
        raise CannotBe("it does not say by itself which tool of the server it calls")
    name = re.sub(r"[^A-Za-z0-9_-]", "_", str(named))
    given = has.get("parameters", has.get("toolParameters", has.get("jsonInput")))
    value = given.get("value") if isinstance(given, dict) and "value" in given else given
    args = text(value) if isinstance(value, dict) else {}
    if value and not isinstance(value, dict):
        raise CannotBe("what it calls the tool with is one text there: write its arguments out")
    b.tool(n, f"mcp__{_connected(n, b)}__{name}", args)


# -- one question --------------------------------------------------------------------------------------------------------------------
@maker("chainLlm")
def chain(n: Node, b: Laying) -> None:
    said: list[tuple[str, Any]] = []
    shown: list[str] = []
    urls: list[Any] = []
    for m in group(n.has.get("messages"), "messageValues"):
        who, kind = _WHO.get(str(m.get("type") or "SystemMessagePromptTemplate"), PERSON), str(m.get("messageType") or "text")
        if who == PERSON and kind == "imageBinary":
            shown.append(_picture(m.get("binaryImageDataKey")))
        elif who == PERSON and kind == "imageUrl":
            urls.append(m.get("imageUrl"))
        else:
            said.append((who, text(m.get("message") or "")))
    system, prompt = _words([*said, (PERSON, _problem(n))])
    form = _form(n, b)
    if n.has.get("needsFallback"):
        b.say(n, _SECOND)
    listed = isinstance(form, dict) and form.get("type") == "array" and any(p.type == "outputParserItemList" for p in b.part(n, "outputParser"))
    _ask(n, b, prompt, "output" if form is not None and not listed else "text", system=system, form=form, shown=shown, urls=urls,
         **_pace(n.has))
    if listed:  # each of the things it names is a row
        b.rows(n, "rows.spread", {"field": "text", "keep": "none"})


# -- the nodes of those who make models ------------------------------------------------------------------------------------------------
_ANY = {"type": "object"}  # an answer that is to be a record, whatever its fields


@maker("openAi")
def openai(n: Node, b: Laying) -> None:
    has, options, old = n.has, n.has.get("options") or {}, n.version < 2
    if n.package == "n8n-nodes-base":
        _openai_first(n, b)
        return
    resource = str(has.get("resource") or "text")
    what = str(has.get("operation") or {"text": "message", "assistant": "message", "file": "upload"}.get(resource, "generate"))
    if resource == "image" and what == "analyze":
        gives = ("content" if has.get("simplify") is not False else "choices.0.message.content") if old else \
            ("0.content.0.text" if has.get("simplify") is not False else "output.0.content.0.text")
        _look(n, b, gives, has.get("imageUrls"), has.get("binaryPropertyName"))
    elif resource == "audio" and what in ("transcribe", "translate"):
        _listen(n, b, what, "text")
    elif resource == "text" and what in ("message", "response"):
        form = _ANY if has.get("jsonOutput") else _asked_form(options, n, b)
        gives = "output.0.content.0.text" if not old else "message.content" if has.get("simplify") is not False else "choices.0.message.content"
        _chat(n, b, gives, group(has.get("responses" if not old else "messages") or has.get("messages"), "values"), form,
              str(options.get("instructions") or ""))
    else:
        raise CannotBe(f"there is no step yet for what it does ({resource}: {what})")


def _asked_form(options: dict[str, Any], n: Node, b: Laying) -> Any:
    said = (options.get("textFormat") or {}).get("textOptions") if isinstance(options.get("textFormat"), dict) else None
    said = said[0] if isinstance(said, list) and said else said
    if not isinstance(said, dict) or said.get("type") in (None, "text"):
        return None
    return _as_form(said["schema"], n, b) if said.get("type") == "json_schema" and said.get("schema") else _ANY


def _openai_first(n: Node, b: Laying) -> None:
    """The first node of that name, which is still in many workflows."""
    has = n.has
    if str(has.get("resource") or "text") == "chat":
        _chat(n, b, "message.content" if has.get("simplifyOutput") is not False else "choices.0.message.content",
              group(has.get("prompt"), "messages"))
    elif str(has.get("resource") or "text") == "text" and str(has.get("operation") or "complete") == "complete":
        _ask(n, b, text(has.get("prompt") or ""), "text" if has.get("simplifyOutput") is not False else "choices.0.text")
    else:
        raise CannotBe(f"there is no step yet for what it does ({has.get('resource')}: {has.get('operation')})")


@maker("googleGemini")
def gemini(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    resource = str(has.get("resource") or "text")
    what = str(has.get("operation") or {"text": "message", "audio": "transcribe", "document": "analyze"}.get(resource, "generate"))
    gives = ("" if has.get("simplify") is not False else "candidates.0.") + "content.parts.0.text"
    if resource == "image" and what == "analyze":
        _look(n, b, gives, has.get("imageUrls"), has.get("binaryPropertyName"))
    elif resource == "audio" and what == "transcribe":
        _listen(n, b, what, gives)
    elif resource == "text" and what == "message":
        if any((has.get("builtInTools") or {}).values()):
            b.say(n, "there it can look things up on the web by itself; here use an agent with the tool web_search")
        _chat(n, b, gives, group(has.get("messages"), "values"), _ANY if has.get("jsonOutput") else None,
              str(options.get("systemMessage") or ""))
    else:
        raise CannotBe(f"there is no step yet for what it does ({resource}: {what})")


@maker("anthropic")
def anthropic(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    resource = str(has.get("resource") or "text")
    what = str(has.get("operation") or {"text": "message", "image": "analyze", "document": "analyze"}.get(resource, "upload"))
    if resource == "image" and what == "analyze":
        _look(n, b, "content.0.text", has.get("imageUrls"), has.get("binaryPropertyName"))
    elif resource == "text" and what == "message":
        _chat(n, b, "content.0.text", group(has.get("messages"), "values"), None, str(options.get("system") or ""))
    else:
        raise CannotBe(f"there is no step yet for what it does ({resource}: {what})")


def _chat(n: Node, b: Laying, gives: str, messages: list[dict[str, Any]], form: Any = None, system: str = "") -> None:
    """The messages a model is sent, one after another; with tools plugged in it is an agent."""
    said = [(_WHO.get(str(m.get("role") or "user"), PERSON), text(m.get("content") or "")) for m in messages]
    told, prompt = _words([(SYSTEM, text(system)), *said])
    tools, talk = _tools(n, b), _talk(n, b)
    if form is _ANY and gives.startswith("content.parts"):  # there the answer stays a text, whatever is in it
        form = None
        prompt += "\n\nAnswer with JSON alone."
    _ask(n, b, prompt, gives, kind="agent" if tools else "llm", system=told, form=form, talk=talk, tools=tools)


def _look(n: Node, b: Laying, gives: str, urls: Any, file: Any) -> None:
    """A question about pictures."""
    prompt = text(n.has.get("text") or "What's in this image?")
    if n.has.get("inputType") in ("base64", "binary"):
        _ask(n, b, prompt, gives, shown=[_picture(name) for name in _split(file or "data")])
        return
    if not str(urls or "").strip("= \n"):
        raise CannotBe("it does not say which picture it looks at")
    _ask(n, b, prompt, gives, urls=_split(urls))


def _split(value: Any) -> list[Any]:
    """Several names or addresses with commas between them, when they are written out."""
    return [value] if is_counted(value) or not isinstance(value, str) else [v.strip() for v in value.removeprefix("=").split(",") if v.strip()]


def _listen(n: Node, b: Laying, what: str, gives: str) -> None:
    """The words of a recording."""
    has = n.has
    if has.get("inputType") == "url" or has.get("audioUrls"):
        raise CannotBe("it takes the recording from an address: fetch it with a step http_request, and give this one the file")
    b.tool(n, "listen", {"file": _picture(has.get("binaryPropertyName")),
                         **({"language": text(has["options"]["language"])} if (has.get("options") or {}).get("language") else {})}, gives=gives)
    if what == "translate":
        b.say(n, "there the words are given in English; here in the language they were said in")


# -- questions that have a node of their own ----------------------------------------------------------------------------------------------
@maker("informationExtractor")
def extract(n: Node, b: Laying) -> None:
    has, options = n.has, n.has.get("options") or {}
    how = str(has.get("schemaType") or "fromAttributes")
    if how == "fromAttributes":
        form = _of_fields(group(has.get("attributes"), "attributes"))
    else:
        form = _as_form(has.get("inputSchema" if how == "manual" else "jsonSchemaExample") or _USUAL, n, b)
    system = text(options.get("systemPromptTemplate") or "Take from the text what is asked for, as the text says it. Leave out what it does not say.")
    _ask(n, b, text(has.get("text") or ""), "output", system=system, form=form, **_pace(options))


def _of_fields(fields: list[dict[str, Any]]) -> Any:
    """The things to be found in a text, as the form of an answer."""
    kinds = {"string": {"type": "string"}, "number": {"type": "number"}, "boolean": {"type": "boolean"},
             "date": {"type": "string", "format": "date"}}
    fields = [f for f in fields if str(f.get("name") or "").strip()]
    if not fields:
        raise CannotBe("it does not say what it is to find in the text")
    asked = [(f["name"], {**kinds.get(str(f.get("type") or "string"), {}), "description": text(f.get("description") or "")}, bool(f.get("required")))
             for f in fields]
    if any(is_counted(name) for name, _, _ in asked):  # their names are counted: the whole of it is one formula
        code = ", ".join(f"[{texts.as_code(f['name'])}]: {{...{json.dumps(kinds.get(str(f.get('type') or 'string'), {}))}, description: "
                         f"{texts.as_code(f.get('description') or '')}}}" for f in fields)
        needed = ", ".join(texts.as_code(name) for name, _, need in asked if need)
        return formula(f'({{type: "object", properties: {{{code}}}, required: [{needed}]}})')
    return {"type": "object", "properties": {str(name): said for name, said, _ in asked}, "required": [str(name) for name, _, need in asked if need]}


NONE = "none of these"  # what a model answers when a text is of no kind


@maker("textClassifier")
def classify(n: Node, b: Laying) -> None:
    """A model says of which kind a text is; the rows then go on by an exit for each kind."""
    has, options = n.has, n.has.get("options") or {}
    kinds = [(str(text(c.get("category") or "")).strip(), text(c.get("description") or "")) for c in group(has.get("categories"), "categories")]
    if not kinds or any(not name or "{{" in name for name, _ in kinds):
        raise CannotBe("it does not say of which kinds a text can be" if not kinds or any(not k for k, _ in kinds) else
                       "the names of its kinds are counted: here they are written out")
    names, many = [k for k, _ in kinds], bool(options.get("multiClass"))
    other = options.get("fallback") == "other"
    word = {"type": "string", "enum": [*names, NONE]}
    form = {"type": "object", "properties": {"kinds": {"type": "array", "items": word}} if many else {"kind": word},
            "required": ["kinds" if many else "kind"]}
    listed = "\n".join(f"- {name}" + (f": {said}" if str(said).strip() else "") for name, said in kinds)
    system = str(text(options.get("systemPromptTemplate") or
                      f"Say of which of these kinds the text is{': it can be of several' if many else ''}. When it is clearly of none, say {NONE!r}."))
    system = re.sub(r"\{\{?\s*categories\s*\}?\}", ", ".join(names), system.replace('{{= "{{" }}', "{{"))
    _ask(n, b, text(has.get("inputText") or ""), "", system=f"{system}\n\n{listed}", form=form, **_pace(options))
    _by_kind(n, b, names, _named(n, 1, "json." + ("kinds" if many else "kind")), "other" if other else "", many)


def _by_kind(n: Node, b: Laying, names: list[str], said: str, rest: str, many: bool = False, after: list[str] | None = None) -> None:
    """The rows that came, sorted by what the model said of each. An exit is called as the kind is, unless a name cannot be
    one."""
    exits, taken = [], {rest} if rest else set()
    for name in names:
        word = clip(re.sub(r"[.\s{}]+", " ", name).strip(), 40) or "kind"
        while word in taken or word == "error":
            word += " (2)"
        taken.add(word)
        exits.append(word)
    after = b.came(n) if after is None else after
    if many:
        args: dict[str, Any] = {"exits": [{"name": e, "where": {"left": "{{= " + said + " }}", "is": "has", "right": name}}
                                          for e, name in zip(exits, names, strict=True)], "every": True}
    else:
        by = said if exits == names else f"{json.dumps(names, ensure_ascii=False)}.indexOf({said})"
        args = {"exits": [{"name": e} for e in exits], "by": "{{= " + by + " }}"}
    b.rows(n, "rows.split", {**args, "else": rest}, after=after)
    b.leaves(n, [*exits, *([rest] if rest else [])])


@maker("sentimentAnalysis")
def feeling(n: Node, b: Laying) -> None:
    """How a text sounds; the rows go on by an exit for each feeling, and say it."""
    has, options = n.has, n.has.get("options") or {}
    names = [k.strip() for k in str(options.get("categories") or "Positive, Neutral, Negative").removeprefix("=").split(",") if k.strip()]
    if not names or any("{{" in k for k in names):
        raise CannotBe("the feelings it tells apart are counted: here they are written out")
    detailed = bool(options.get("includeDetailedResults"))
    form = {"type": "object", "properties": {"category": {"type": "string", "enum": names}, **({
        "strength": {"type": "number", "description": "how strong the feeling is, from 0 to 1"},
        "confidence": {"type": "number", "description": "how sure you are, from 0 to 1"}} if detailed else {})},
        "required": ["category", *(["strength", "confidence"] if detailed else [])]}
    system = str(text(options.get("systemPromptTemplate") or f"Say how the text sounds: {', '.join(names)}."))
    system = re.sub(r"\{\{?\s*categories\s*\}?\}", ", ".join(names), system.replace('{{= "{{" }}', "{{"))
    _ask(n, b, text(has.get("inputText") or ""), "", system=system, form=form, **_pace(options))
    b.rows(n, "rows.set", {"fields": [{"name": "sentimentAnalysis", "value": "{{= " + _named(n, 1, "json") + " }}"}], "keep": "all"}, after=b.came(n))
    _by_kind(n, b, names, "$json.sentimentAnalysis.category", "", after=[b.mine[n.name][-1]["id"]])


@maker("chainSummarization")
def sum_up(n: Node, b: Laying) -> None:
    """What a text comes to, in one call."""
    has, options = n.has, n.has.get("options") or {}
    said = (options.get("summarizationMethodAndPrompts") or {}).get("values") or {}
    how = str(has.get("operationMode") or "nodeInputJson")
    gives = "output.text" if n.version >= 2.1 else "response.text"
    words = "{{= JSON.stringify($json) }}"
    if how == "documentLoader":
        loader = next(iter(b.part(n, "document")), None)
        given = loader.has if loader else {}
        if loader and given.get("dataType") != "binary" and given.get("jsonMode") == "expressionData":
            words = str(text(given.get("jsonData") or ""))
        elif loader and given.get("dataType") == "binary":
            how = "nodeInputBinary"
        elif not loader:
            raise CannotBe("it does not say which text it sums up")
    if how == "nodeInputBinary":
        name = str(options.get("binaryDataKey") or "data")
        b.rows(n, "file.read", {"file": "data" if is_counted(name) else name, "as": "text", "into": "text", "keep": "all"})
        words = "{{= $json.text }}"
    asked = said.get("prompt") or said.get("refineQuestionPrompt") or 'Sum up what follows in a few sentences:\n\n"{text}"'
    prompt = text(asked)
    b.say(n, "there a long text is summed up piece by piece; here in one go, so one that is longer than the model reads fails the step")
    _ask(n, b, prompt.replace("{text}", words) if "{text}" in str(prompt) else f"{prompt}\n\n{words}", gives, **_pace(options))


# -- which models it asked ------------------------------------------------------------------------------------------------------------------
def models(board: Canvas) -> str:
    """What is to be said of the models that a workflow asked: the steps ask the ones of the settings."""
    asked: Counter[str] = Counter()
    plugged = {m for kinds in board.parts.values() for m in kinds.get("languageModel", [])}
    set_, seen = False, False
    for n in board.nodes.values():
        if n.name not in plugged and n.type not in ("openAi", "googleGemini", "anthropic"):
            continue
        seen = True
        options = n.has.get("options") or {}
        name = n.has.get("model") or n.has.get("modelId") or n.has.get("modelName") or ""
        name = name.get("value") if isinstance(name, dict) else name
        if isinstance(name, str) and name and not is_counted(name):
            asked[name.removeprefix("=").removeprefix("models/")] += 1
        set_ = set_ or any(k in options for k in ("temperature", "topP", "maxTokens", "maxTokensToSample", "maxOutputTokens"))
    if not seen:
        return ""
    names = ", ".join(asked)
    return "its steps ask the models of your settings" + (f"; there they asked {names}" if names else "") + \
        (". How a model was set there (its temperature, how long an answer may be) is not taken over" if set_ else "")
