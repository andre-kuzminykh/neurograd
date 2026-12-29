"""A step that asks a model, in a process that a person laid out (NG-1703).

It is told what its person wrote for it, and what a step of a process is; and nothing of what the engine adds to a task of
its own: no lessons, no similar tasks, nothing of its memory (what one customer said must not reach another), no word on
what else could be done. Nobody judges its answer, unless the step says what is to be checked.

* ``system``: its standing instructions; ``prompt`` (of an ``agent``: ``task``) is what it works on this time.
* ``talk``: the conversation it goes on with, by a key that tells one from another (``skills.remembered``).
* ``pictures``: files with pictures, which it is shown.
* ``tools`` of an agent: names of tools, and **steps it may use as tools**: a request with everything filled in but the
  number of an order, a program, steps that belong together, another agent. What is left to the model stands in them as
  ``$fromAI('number', 'the number of the order')``: that, and what the tool is ``about``, is all the model is shown.

An agent works in the tool loop, turn by turn; with ``mode: "plan"`` it lays out a graph of its own first, as the engine
does with a task it is given.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..attached import cards, open_card
from ..caller import RunTools
from ..models.base import MAX_IMAGE_BYTES, Image, Message, ToolCall, image_of
from ..script.world import is_card
from ..skills.expr import StepError, render
from ..skills.flow import Rows
from ..skills.form import mended
from ..skills.ir import OF_SERVER, Op
from ..skills.remembered import TALK, place, who
from ..skills.runtime import OpError
from ..tools.base import Tool, ToolCtx, ToolError
from ..util import as_text, canonical_json, clip, head_tail

if TYPE_CHECKING:  # pragma: no cover
    from ..runctx import Ctx
    from .recursive import Agent

RISKS = {"skill": "exec", "agent": "exec", "human": "internal"}  # of a step used as a tool; those in it ask for themselves
WHERE = ("shell", "python")  # the tools, beside those on files, that work in a folder: the agent is told which
TALK_CHARS = 24_000  # of a conversation, what a step reads of it
OUT_CHARS = 50_000  # of what a step used as a tool gave, what the agent reads
_TYPES = {"number": "number", "boolean": "boolean", "json": "object"}


def laid_out(env: dict[str, Any]) -> bool:
    """Whether a step stands in a graph that a person laid out."""
    return bool(getattr(getattr(env.get("$"), "graph", None), "by_hand", False))


def asked(agent: "Agent", op: Op, env: dict[str, Any], ctx: "Ctx") -> Any:
    """What a step that asks a model gives: one answer (``llm``), or what an agent came to with its tools."""
    problem = agent.bounded(op.task if op.kind == "agent" else op.prompt, env, op, ctx).strip()
    shown = pictures(op, env, ctx, "loop" if op.kind == "agent" else "thought.direct")
    if not problem and not shown:
        raise OpError("there is nothing to ask the model: what it is to work on came out empty")
    system, talk = agent.bounded(op.system, env, op, ctx).strip(), Talk(op, env, ctx)
    before = talk.before()
    if op.meta.get("role") and op.kind == "llm":
        ctx = replace(ctx, harness={**ctx.harness, "_role": str(op.meta["role"])})

    def ask(text: str, strategy: str = "direct") -> str:
        return ctx.engine.reasoner.solve(prompts.in_talk(before, text), ctx, strategy, int(ctx.h("k", 3)),
                                         system=system_of(system, ctx), images=shown)[0]

    def answer(text: str) -> Any:
        return ask(text, op.strategy or "direct") if op.kind == "llm" else \
            work(agent, op, env, ctx, text, Told(system, before, shown))
    # one that answered in another form than it was to is asked for the form alone: an agent is not sent to work again
    made = answer(problem) if op.form is None else agent.formed(op, problem, ctx, answer, ask)
    talk.add(problem, made)
    return made


def work(agent: "Agent", op: Op, env: dict[str, Any], ctx: "Ctx", task: str, told: "Told") -> Any:
    """What an agent came to: a run of its own, one level deeper, with the tools it was given and no others."""
    def text(key: str) -> str:
        return as_text(render(op.meta.get(key) or "", env)).strip()
    names, at = tools_of(op, env, ctx, agent, task)
    check, mode, turns = text("check"), text("mode") or "loop", text("turns")
    told = replace(told, system="\n\n".join(p for p in (told.system, text("context")) if p))
    own: dict[str, Any] = {"_exact": True, "_tools": names, "_preferences": ctx.wishes, "verify": bool(check), "refine": False,
                           "check_rounds": max(1, int(ctx.h("check_rounds", 0) or 0)) if check else 0}
    if turns:
        try:
            own["max_turns"] = max(1, int(float(turns)))
        except ValueError:
            raise OpError(f"how many turns the agent may take is no number: {clip(turns, 60)!r}") from None
    if "delegate" in names:  # who laid the process out lets it hand parts of its work on, however deep it stands itself
        own["max_depth"] = ctx.depth + 1 + max(1, int(ctx.h("max_depth", 1)))
    if mode == "loop":
        own["_step"] = told
    elif told.pictures:
        raise OpError("an agent that is shown pictures works in mode loop")
    else:
        own.update({"_context": told.system, "_context_title": "Your instructions"} if told.system else {})
        task = prompts.in_talk(told.talk, task)
    result = agent.run_child(task, at, check=check, role=op.meta.get("role"), mode=mode, sub=agent.sub_of(ctx), own=own)
    if not result.ok:
        raise OpError(f"the agent did not finish: {result.error or 'no result'}")
    if check and result.score is not None and result.score < 0.5:
        raise OpError("what the agent made failed its check: " + "; ".join(result.issues[:3]))
    return result.output


def system_of(system: str, ctx: "Ctx", **can: Any) -> str:
    """The system message of a step: what such a step is, and what its person wrote for it (``prompts.step_system``)."""
    return prompts.step_system(system, rules=prompts.caller_instructions(str(ctx.harness.get("_instructions") or "")),
                               date=ctx.engine.agent.today(ctx).strip(), wishes=prompts.person_preferences(ctx.wishes), **can)


@dataclass(frozen=True)
class Told:
    """What an agent of a process is told in its tool loop, in place of what the loop tells one of the engine's own."""

    system: str = ""
    talk: str = ""
    pictures: list[Image] = field(default_factory=list)

    def messages(self, task: str, ctx: "Ctx", tools: list[str], where: str, **can: Any) -> list[Message]:
        """The conversation its loop begins with. ``where``: the folder and the system it works in, for one whose
        ``tools`` work there."""
        told = prompts.in_talk(self.talk, task)
        if where and any(t in WHERE or t.startswith("fs_") for t in tools):
            told = f"{where}\n\n{told}"
        return [Message("system", system_of(self.system, ctx, tools=bool(tools), **can)),
                Message("user", told, images=list(self.pictures))]


# -- steps it uses as tools ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Own:
    """A step that an agent uses as a tool: what it is, the names it reads (``env``) and the run it stands in (``ctx``), as
    they were at the step of the agent."""

    op: Op
    env: dict[str, Any]
    ctx: "Ctx"

    @property
    def calls(self) -> bool:
        """Whether it is a call of a tool with some of its arguments filled in: the rules, a person who is asked and the
        run's records see that tool, and what it was called with."""
        return self.op.kind == "tool"

    @property
    def opens(self) -> bool:
        """Whether it is worked on in a run of its own, which goes on after a stop."""
        return self.op.kind in ("skill", "agent")

    def form(self) -> dict[str, Any]:
        """What the model is to fill in, as the schema of the tool's arguments."""
        asks = self.op.asks()
        props = {a["name"]: {"type": _TYPES.get(str(a["type"]).lower(), "string"),
                             **({"description": a["about"]} if a["about"] else {}),
                             **({"default": a["default"]} if a.get("default") is not None else {})} for a in asks}
        return {"type": "object", "properties": props, "required": [a["name"] for a in asks if "default" not in a]}

    def reads(self, args: dict[str, Any]) -> dict[str, Any]:
        """The names the step reads when the model gave it ``args``: those of the agent's step, at the row it works on."""
        env, form = dict(self.env), self.form()
        flow = env["$"].over(env["$"].items, env["$"].offset)
        outer = flow.graph.op(flow.op)
        if "item" in env and not (outer is not None and outer.batch):
            flow, env["index"] = flow.over([env["item"]], flow.offset + int(env.get("index") or 0)), 0
        flow.about = {**flow.about, "ai": mended(dict(args), form, form)}
        env["$"] = flow
        if self.op.graph and (self.op.inputs or form["properties"]):  # its steps begin with one row
            row = render(self.op.inputs, env) if self.op.inputs else dict(flow.about["ai"])
            env["$"] = flow.over([row], flow.offset)
        return env

    def called(self, call: ToolCall, args: dict[str, Any]) -> ToolCall:
        """The call of the tool that stands behind the step."""
        made = render(self.op.args, self.reads(args))
        return ToolCall(call.id, self.op.tool, made if isinstance(made, dict) else {})

    def lacks(self, args: dict[str, Any]) -> str:
        """Which of what the model is to fill in it did not."""
        return ", ".join(k for k in self.form()["required"] if k not in args)

    def made(self, agent: "Agent", args: dict[str, Any], ctx: "Ctx", *, again: str = "") -> str:
        """What the step gives when the agent calls it, as the agent reads it. ``ctx``: the agent's run, at the call;
        ``again``: the run stopped in it, and it goes on."""
        if lacks := self.lacks(args):
            raise OpError(f"missing argument(s) {lacks}")
        at = replace(self.ctx, run_id=ctx.run_id, node=ctx.node, depth=ctx.depth, item=-1, again=again, acting=ctx.acting,
                     final=False, harness={**self.ctx.harness, "_place": f"{place(self.ctx)}/{self.op.id}"})
        out = agent.execute(self.op, self.reads(args), at, counted=True)
        if isinstance(out, Rows) and len(out) == 1:  # one row is that row
            out = out[0]
        return head_tail(as_text(out), OUT_CHARS)

    def tool(self) -> Tool:
        """The step as the model is offered it."""
        op, real = self.op, self.ctx.tools.get(self.op.tool) if self.calls else None
        about = as_text(render(op.meta.get("about") or "", self.env)).strip()

        def never(_args: dict[str, Any], _t: ToolCtx) -> Any:  # pragma: no cover - the agent carries it out (``made``)
            raise ToolError(f"{op.id} is a step that only its agent uses")
        if real is None:
            return Tool(op.id, about or clip(op.prompt or op.task or op.label(), 300), self.form(), never,
                        RISKS.get(op.kind, "read"), source="step", meta={"step": self})

        def risk_of(args: dict[str, Any]) -> str:
            try:
                return real.risk_of(self.called(ToolCall("", ""), args).arguments)
            except (StepError, ToolError):  # it cannot be filled in: nothing is called then
                return real.risk
        return Tool(op.id, about or real.description, self.form(), never, real.risk, source="step",
                    meta={"step": self, **({"sensitive": True} if real.meta.get("sensitive") else {})},
                    risk_for=risk_of if real.risk_for is not None else None)

    def as_made(self, oid: str, args: dict[str, Any]) -> Op:
        """The step as one of those the agent made, for the graph of its run: with what the model filled in."""
        op, said = self.op, canonical_json(args) if args else ""
        return Op(oid, op.kind, name=op.name or op.id, tool=op.tool, code=op.code, skill=op.skill, graph=op.graph,
                  args=dict(args) if op.kind in ("tool", "code") else {}, inputs=dict(args) if op.kind == "skill" else {},
                  prompt=said if op.kind in ("llm", "human") else "", task=said if op.kind == "agent" else "")


def own_of(name: str, ctx: "Ctx") -> Own | None:
    """The step a name of a tool stands for in this run; None: it is a tool, or nothing."""
    tool = ctx.registry.get(name) if ctx.registry is not None else None
    return tool.meta.get("step") if tool is not None else None


def tools_of(op: Op, env: dict[str, Any], ctx: "Ctx", agent: "Agent", task: str) -> tuple[list[str], "Ctx"]:
    """What an agent of a process may call: the tools it was given by name, and the run's context with the steps it uses as
    tools in it. One that was given no list may call what any agent of the engine may, but for the tools that read the
    engine's own memory. A tool that this run may not use is left out."""
    given = op.meta.get("tools")
    if not isinstance(given, list):
        memory = agent.memory_tools()
        return [t.name for t in agent.tools_for(task, ctx) if t.name not in memory] + ["steps"], ctx
    names, own = [], []
    for name in (n for t in given if not isinstance(t, dict) for n in of_server(str(t), ctx)):
        if why := agent.blocked(name, ctx):
            ctx.emit("tool.denied", tool=name, reason=why)
        else:
            names.append(name)
    for tool in op.held():
        if tool.kind == "tool" and (why := agent.blocked(tool.tool, ctx)):
            ctx.emit("tool.denied", tool=tool.tool, reason=why)
        else:
            own.append(Own(tool, env, ctx).tool())
    return names + [t.name for t in own], replace(ctx, registry=RunTools(ctx.tools, own)) if own else ctx


def of_server(name: str, ctx: "Ctx") -> list[str]:
    """The tools a name stands for: itself, or those of a server (``mcp__crm__*``). A server may be connected after the
    process was laid out; when the step is made its tools must be there, for an agent without them would answer as if it
    had looked."""
    if not name.startswith(OF_SERVER):
        return [name]
    found = [t.name for t in ctx.tools.list() if fnmatchcase(t.name, name)]
    if not found:
        raise OpError(f"there is no tool {name}: its server is not connected (mcp_servers in the settings)")
    return found


# -- the conversation it goes on with -----------------------------------------------------------------------------------
class Talk:
    """The conversation of a step (``Op.talk``): what was said before, and where the new exchange is written. In a run that
    is of no process there is none before, and nothing is kept."""

    def __init__(self, op: Op, env: dict[str, Any], ctx: "Ctx") -> None:
        self.ctx, self.key, self.last = ctx, "", TALK
        self.of = who(ctx) if op.talk is not None else None
        if op.talk is None:
            return
        self.key = as_text(render(op.talk.get("key", ""), env)).strip()
        if not self.key:
            raise OpError("whose conversation this is cannot be told: its key came out empty")
        last = op.talk.get("last")
        try:
            self.last = TALK if last in (None, "") else max(0, int(float(as_text(render(last, env)))))
        except ValueError:
            raise OpError(f"how many exchanges of the conversation it reads is no number: {last!r}") from None

    def before(self) -> str:
        if self.of is None:
            return ""
        return prompts.talk_so_far(self.ctx.engine.processes.remembered.talk(self.of, self.key, self.last), TALK_CHARS)

    def add(self, said: str, answered: Any) -> None:
        if self.of is not None:
            self.ctx.engine.processes.remembered.told(self.of, self.key, said, as_text(answered), self.ctx.run_id)


# -- the pictures it is shown -------------------------------------------------------------------------------------------
def pictures(op: Op, env: dict[str, Any], ctx: "Ctx", purpose: str) -> list[Image]:
    """The pictures a step is shown (``Op.pictures``): of a file, of several, of all the files of a row. One that is no
    picture, and a model that sees none, fail the step: an answer about a picture nobody looked at is made up."""
    if op.pictures is None:
        return []
    value = render(op.pictures, env)
    found = [c for v in (value if isinstance(value, list) else [value])
             for c in ([v] if is_card(v) else cards(v).values() if isinstance(v, dict) else [])]
    if not found:
        if isinstance(op.pictures, str) and op.pictures.lstrip().startswith("{{=?"):  # (there need not be one)
            return []
        raise OpError(f"there is no picture to look at: {clip(as_text(op.pictures), 120)} gave no file")
    if not ctx.engine.router.vision(ctx.role_for(purpose, op.meta.get("role")), ctx.preset):
        raise OpError("the model of this step sees no pictures; one that does has vision: true in the config")
    out = []
    for card in found:
        try:
            data = open_card(ToolCtx(ctx.tools.root, ctx), card)
        except ToolError as exc:
            raise OpError(str(exc)) from None
        name = str(card.get("name") or "picture")
        image = image_of(data, name)
        if image is None:
            raise OpError(f"{name} is no picture that a model can be shown (PNG, JPEG, GIF, WebP)")
        if len(data) > MAX_IMAGE_BYTES:
            raise OpError(f"{name} is larger than a picture may be ({MAX_IMAGE_BYTES // 1_000_000} MB)")
        out.append(image)
    return out
