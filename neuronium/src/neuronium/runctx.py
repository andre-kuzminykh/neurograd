"""The context every component works in: which run, how deep in the recursion, what budget remains.

``Ctx.call`` is the ONE way the engine reaches a model: it charges the shared budget, traces the call
with its purpose, and adds the tokens to the run. Components ask ``ctx.offline(purpose)`` to decide
between a model and their stated heuristic.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from . import prompts
from .events import Budget, BudgetExceeded
from .models.base import Image, Message, ModelError, ModelRequest, ModelResponse, ToolSpec, Truncated
from .models.router import role_of
from .util import canonical_json, clip, extract_json, kept, short_hash

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine


CONTEXT_TOKENS = 24000  # tokens a context is kept to when harness.context_tokens is not set
RESULT_CHARS = 12_000  # characters of a result its judge is shown at the least, however small its window


@dataclass
class Ctx:
    engine: "Engine"
    run_id: str
    depth: int = 0
    budget: Budget = field(default_factory=Budget)
    harness: dict[str, Any] = field(default_factory=dict)
    node: str | None = None
    skills: tuple[str, ...] = ()  # the skills being executed above this point (stops a skill calling itself)
    record: bool = True  # False for evaluation runs: no cases, stats, rewards or new skills from them
    # the calls of the run's tools that worked, {"tool", "args", "result"}, oldest first, kept while
    # harness.guard_code is on: the records a rule's test reads (agent/rulecode.py); shared with the run's nodes
    reads: list[dict[str, Any]] = field(default_factory=list)
    # what a run of the tool loop has read of each file (tools.builtin.FileLedger, NG-302): a change of a file that
    # exists needs a read first; None outside the loop (a plan's steps write as planned) or when it is off
    files: Any = None
    # whether the model of this run's tool loop sees pictures (NG-905): ``fs_read`` then shows an image file to it;
    # False outside the loop (a plan's steps read text)
    vision: bool = False
    # the questions a run of the tool loop asked a person and still waits on (agent.questions.Questions, NG-803):
    # their late answers reach its next turn; None outside the loop
    questions: Any = None
    # the list of steps a run of the tool loop works by (agent.steps.Steps, NG-704); None outside the loop, and in one
    # that is offered no list
    steps: Any = None
    # what the run tree changes in the working folder (changes.Changes, NG-306), shared by every run in the tree;
    # None when it is not kept
    changes: Any = None
    # the transcript a run of the tool loop writes before each request, and its calls that act
    # (transcript.Transcript, NG-501…504); None outside the loop or when it is not kept
    transcript: Any = None
    # the tools this run tree sees when its caller brought its own (caller.RunTools, NG-1201), shared by every
    # run in the tree; None: the workspace's
    registry: Any = None
    # whether what is written here is the run's answer, for the person who reads it, and not a step on the way to it
    # (``wishes``, NG-1341)
    final: bool = True
    # the task as its person asked it, before what they added while it ran (``amended``); "" below the top run
    asked: str = ""
    # where a step of a graph is (NG-1501): the item of its list it is at (-1: it goes over none), what it was when the
    # run stopped, if it goes on from there (``running``, ``acting``, ``failed``: a sub-run it was in goes on), and what
    # is told just before a call that acts is made
    item: int = -1
    again: str = ""
    acting: Any = None
    # what the tool loop's own check said of its last answer (agent.recursive.Judged, NG-1207): the run is judged by
    # it, and the answer is not checked twice; None when the loop checked nothing (``harness.check_rounds`` 0)
    judged: Any = None

    @property
    def tools(self) -> Any:
        """The tools of this run: the workspace's, or, where its caller brought its own, those over them."""
        return self.registry if self.registry is not None else self.engine.tools

    # -- tracing ---------------------------------------------------------------------------------
    def emit(self, type: str, **data: Any) -> dict[str, Any]:
        data.setdefault("depth", self.depth)
        return self.engine.events.emit(self.run_id, type, self.node, **data)

    def with_node(self, node: str | None, *, final: bool = True) -> "Ctx":
        return dataclasses.replace(self, node=node, final=self.final and final)

    def at(self, **place: Any) -> "Ctx":
        """This context at a place of a step: the ``item`` of its list, what it was when the run stopped (``again``), what
        is told before a call that ``acting``."""
        return dataclasses.replace(self, **place)

    def child(self, run_id: str, depth: int | None = None, harness: dict[str, Any] | None = None) -> "Ctx":
        return dataclasses.replace(self, run_id=run_id, depth=self.depth if depth is None else depth,
                                   node=None, harness=harness if harness is not None else self.harness,
                                   vision=False,  # a run's own loop says whether its model sees
                                   asked="", item=-1, again="", acting=None)

    def amended(self) -> None:
        """Keeps the top run's task with what the person added that the run has read: a later part of its plan is planned
        for it, and a run that stops goes on with it."""
        if self.record and self.depth == 0 and self.asked:
            added = self.budget.additions(heard=True)
            self.engine.runs.set(self.run_id, task=prompts.task_with(self.asked, added) if added else self.asked)

    @property
    def wishes(self) -> list[str]:
        """How the person who reads the answer likes answers (``harness._preferences``, NG-1341), where the answer is
        written, planned or checked; nothing for a step on the way to it: what that writes (a letter it is to save, say)
        may be for somebody else."""
        return [str(w) for w in self.harness.get("_preferences") or ()] if self.final else []

    def h(self, key: str, default: Any = None) -> Any:
        """A harness setting for this run (the run's arm over the workspace defaults)."""
        if key in self.harness:
            return self.harness[key]
        return self.engine.workspace.config["harness"].get(key, default)

    def context_tokens(self) -> int:
        """``harness.context_tokens`` when set, else ``CONTEXT_TOKENS``: the size the plan's prompts, the evidence of
        a check and the context given with a task are kept to. The tool loop's transcript reads the model's window
        when this is not set (``ToolLoop._context_limit``)."""
        return int(self.h("context_tokens", 0) or CONTEXT_TOKENS)

    def window(self, purpose: str) -> int:
        """The context window, in tokens, of the model that serves ``purpose`` (``context_window`` in its model or
        role section); 0 when it is not said."""
        try:
            return max(0, int(self.engine.router.settings(self.role_for(purpose), self.preset).get("context_window")
                              or 0))
        except (TypeError, ValueError):
            return 0

    def result_chars(self, purpose: str) -> int:
        """How many characters of a result its judge (``purpose``) is shown at once (NG-1210): a third of its
        model's window at 2.5 characters a token, the task and the evidence fill the rest; with the window not
        said, or ``harness.context_tokens`` set, what the context given with a task may fill (twice
        ``context_tokens``). Never less than ``RESULT_CHARS``."""
        window = 0 if self.h("context_tokens", 0) else self.window(purpose)
        return max(RESULT_CHARS, window * 5 // 6 if window else 2 * self.context_tokens())

    # -- models ------------------------------------------------------------------------------------
    def offline(self, purpose: str = "answer") -> bool:
        return self.engine.router.for_purpose(purpose, self.preset).offline

    @property
    def preset(self) -> str | None:
        """The model this run chose from the config's ``models`` (``_model``: a chat's /model), None for the
        default."""
        return str(self.harness.get("_model") or "") or None

    def role_for(self, purpose: str, role: str | None = None) -> str:
        """The role a call is made in: the one given, else the purpose's (a sub-agent routed to another model
        keeps that model for its worker calls; a ``roles`` entry named after the purpose serves it alone)."""
        if role:
            return role
        if self.harness.get("_role") and role_of(purpose) == "worker":
            return str(self.harness["_role"])
        return self.engine.router.role_for(purpose)

    def max_tokens_for(self, purpose: str, role: str | None = None) -> int:
        """The output limit a call of this purpose runs under: its role's parameter, else its model's own."""
        role = self.role_for(purpose, role)
        router = self.engine.router
        return int(router.params(role, self.preset).get("max_tokens")
                   or getattr(router.for_role(role, self.preset), "max_tokens", 0) or 2048)

    def call(self, purpose: str, *, system: str | None = None, user: str | None = None,
             messages: list[Message] | None = None, tools: list[ToolSpec] | None = None, json: bool = False,
             role: str | None = None, temperature: float | None = None, max_tokens: int | None = None
             ) -> ModelResponse:
        router = self.engine.router
        role = self.role_for(purpose, role)
        model = router.for_role(role, self.preset)
        params = router.params(role, self.preset)  # the role's own parameters; what the code passes wins
        msgs = list(messages or [])
        if system is not None:
            msgs.insert(0, Message("system", system))
        if user is not None:
            msgs.append(Message("user", user))
        if any(m.images for m in msgs) and not router.vision(role, self.preset):  # NG-905: its name, never the picture
            msgs = [unseen(m) if m.images else m for m in msgs]
        self.budget.charge_llm(0)
        request = ModelRequest(messages=msgs, tools=list(tools or []), json=json,
                               temperature=temperature if temperature is not None else params.get("temperature"),
                               max_tokens=max_tokens or params.get("max_tokens"), purpose=purpose, role=role,
                               top_p=params.get("top_p"), seed=params.get("seed"), stop=params.get("stop"),
                               reasoning_effort=params.get("reasoning_effort"), extra=dict(params.get("extra") or {}),
                               cancel=self.budget.stopped)
        plugins = getattr(self.engine, "plugins", None)
        if plugins is not None and (plugins.loaded or self.harness.get("_artifacts")):
            request = plugins.adapt(request, self)  # an admitted Adapter's artifact (few-shot, prompt pack)
            msgs = request.messages
        full = self.engine.workspace.config.get("trace", {}).get("full", True)
        limit = int(self.engine.workspace.config.get("trace", {}).get("max_chars", 20000))
        call_data: dict[str, Any] = {"purpose": purpose, "role": role, "model": model.name,
                                     "tools": [t.name for t in tools or []],
                                     "prompt": clip(msgs[-1].content if msgs else "", 300),
                                     "prefix_hash": prefix_hash(msgs, request.tools)}
        sent = {k: getattr(request, k) for k in ("temperature", "max_tokens", "top_p", "seed", "stop", "reasoning_effort")
                if getattr(request, k) is not None}
        if sent:  # the parameters this call carries (the role's, or what the code gave): none means the provider's
            call_data["params"] = sent
        tools_reg = self.registry if self.registry is not None else getattr(self.engine, "tools", None)
        hide = (lambda m: m.role == "tool" and tools_reg.sensitive(m.name)) if tools_reg is not None else \
            (lambda m: False)
        if msgs and hide(msgs[-1]):
            call_data["prompt"] = kept(msgs[-1].content)
        if full:
            call_data["messages"] = [_message_dict(m, limit, hidden=hide(m)) for m in msgs]
        self.emit("llm.call", **call_data)
        try:
            response = model.complete(request)
        except ModelError:
            if self.budget.cancelled:  # the cancel ended a wait before a retry: the run stops as at any cancel
                raise BudgetExceeded(self.budget.cancelled) from None
            raise
        tokens = response.usage.total
        self.budget.add_tokens(tokens)
        self.engine.runs.add_usage(self.run_id, tokens)
        result_data: dict[str, Any] = {"purpose": purpose, "role": role, "model": response.model or model.name,
                                       "tokens": tokens, "input": response.usage.input_tokens,
                                       "output": response.usage.output_tokens,
                                       "tool_calls": [{"name": c.name, "arguments": c.arguments}
                                                      for c in response.tool_calls]}
        if response.usage.cached_tokens or response.usage.cache_write_tokens:  # what the prompt cache saved
            result_data["cached"] = response.usage.cached_tokens
            result_data["cache_write"] = response.usage.cache_write_tokens
            if response.usage.input_tokens:  # the share of the prompt read from the cache: a prefix that changes
                result_data["cache_ratio"] = round(response.usage.cached_tokens / response.usage.input_tokens, 3)
        result_data["text"] = clip(response.text, limit if full else 300)
        self.emit("llm.result", **result_data)
        return response

    def text(self, purpose: str, system: str | None, user: str, *, images: list[Image] | None = None, **kw: Any) -> str:
        """A model's text answer, continued where the output limit cut it off (see ``continued``). ``images``: the
        pictures it is shown with the question."""
        messages = ([Message("system", system)] if system is not None else []) + [Message("user", user, images=images or [])]
        return self.continued(purpose, messages, self.call(purpose, messages=messages, **kw), **kw)

    def continued(self, purpose: str, messages: list[Message], response: ModelResponse, **kw: Any) -> str:
        """The text of ``response``. An answer that stopped at the output limit is asked to go on from where it
        stopped, ``max_continues`` times at most; one still cut off after that is returned as it is, and the trace
        says so (``output.truncated``): it is never passed on as if it were whole without a word."""
        text = response.text
        if not response.cut_off:
            return text
        n = max(0, int(self.h("max_continues", 2)))
        for i in range(n):
            follow = list(messages) + [Message("assistant", text), Message("user", prompts.CONTINUE)]
            more = self.call(purpose, messages=follow, **kw)
            text += more.text
            if not more.cut_off:
                self.emit("output.continued", purpose=purpose, continues=i + 1, chars=len(text))
                return text
        self.emit("output.truncated", purpose=purpose, continues=n, chars=len(text))
        return text

    def ask_json(self, purpose: str, system: str | None, user: str, **kw: Any) -> Any:
        """A model's JSON answer. One cut off at the output limit is asked again once with twice the limit (up to
        ``max_tokens_cap``), and raises ``Truncated`` if it is cut off again: half a JSON document is not an
        answer. One that does not parse gets one corrective retry, then ``ValueError``. An empty object, which no
        prompt asks for, is asked for once more in plain text.
        Regression (Qwen3-4B on llama.cpp's server, a live run): held to JSON by the server, the model closed the
        object at once, for the plan, for the corrected plan and for the skill's name: ``{}`` each time."""
        text = self._whole(purpose, system, user, kw).text
        try:
            data = extract_json(text)
        except ValueError:
            fix = (user + "\n\nYour previous answer was not valid JSON:\n" + clip(text, 800)
                   + "\n\nReturn ONLY the JSON.")
            return extract_json(self._whole(purpose, system, fix, kw).text)
        if data == {}:
            self.emit("output.empty", purpose=purpose)
            try:
                return extract_json(self._whole(purpose, system, user, kw, held=False).text)
            except ValueError:
                pass
        return data

    def _whole(self, purpose: str, system: str | None, user: str, kw: dict[str, Any], *, held: bool = True
               ) -> ModelResponse:
        """A JSON call whose answer the output limit did not cut off. ``held``: a provider that can hold the model to
        JSON does."""
        response = self.call(purpose, system=system, user=user, json=held, **kw)
        if not response.cut_off:
            return response
        limit = int(kw.get("max_tokens") or self.max_tokens_for(purpose, kw.get("role")))
        larger = min(2 * limit, max(limit, int(self.h("max_tokens_cap", 8192))))
        if larger > limit:
            self.emit("output.retried", purpose=purpose, max_tokens=limit, retry=larger)
            response = self.call(purpose, system=system, user=user, json=held, **{**kw, "max_tokens": larger})
            if not response.cut_off:
                return response
            limit = larger
        self.emit("output.truncated", purpose=purpose, max_tokens=limit)
        raise Truncated(f"the answer was cut off at the output limit ({limit} tokens)")


def _message_dict(m: Message, limit: int, *, hidden: bool = False) -> dict[str, Any]:
    d: dict[str, Any] = {"role": m.role, "content": kept(m.content) if hidden else clip(m.content, limit)}
    if m.tool_calls:
        d["tool_calls"] = [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls]
    if m.tool_call_id:
        d["tool_call_id"] = m.tool_call_id
    if m.name:
        d["name"] = m.name
    if m.images:  # the trace names the pictures and their size, never their bytes
        d["images"] = [{"name": i.name, "media_type": i.media_type, "width": i.width, "height": i.height}
                       for i in m.images]
    return d


def unseen(m: Message) -> Message:
    """A copy of ``m`` with each picture's name in its text in place of the picture, for a model that does not see
    pictures (NG-905)."""
    notes = "\n".join(prompts.picture_unseen(i.name) for i in m.images)
    return replace(m, content=f"{m.content}\n{notes}" if m.content else notes, images=[])


PREFIX_MESSAGES = 2  # the system message and the task: what a provider's prompt cache serves turn after turn


def prefix_hash(messages: list[Message], tools: list[ToolSpec]) -> str:
    """A short hash of what leads every request of a conversation: the tools offered (they render first) and its
    first ``PREFIX_MESSAGES`` messages. A provider's prompt cache serves a prompt only up to its first change, so
    within a run this stays the same from call to call: what changes during a run (a reminder, the budget left, a
    summary) goes in new messages at the end, never into these (NG-401). ``llm.call`` carries it, beside
    ``cache_ratio`` in ``llm.result``, so a prefix that changes shows in the trace."""
    lead = [[t.name, t.description, t.parameters] for t in tools or []]
    lead += [[m.role, m.content] for m in messages[:PREFIX_MESSAGES]]
    return short_hash(canonical_json(lead), 12)
