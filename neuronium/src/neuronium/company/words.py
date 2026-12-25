"""What the company layer says to a person, in English and Russian: why something was refused, what a right is, how an
employee is shown. Telegram, Slack and the command line say the same things in the same words.

``TEXT`` is a table, a key to a line for each language, like the channels' own: a test keeps the two languages with the
same keys and the same ``{names}``. Prompts are not here: they are in ``prompts.py``.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .access import Decision

LANGUAGES = ("en", "ru")
FIELD = re.compile(r"\{(\w+)\}")

TEXT: dict[str, dict[str, str]] = {
    "en": {
        # why not (Decision.reason)
        "unknown": "I don't know you yet. Send this id to whoever set me up: {detail}. If you have an invitation "
                   "code, send it to me.",
        "inactive": "Your access is switched off. Ask whoever runs the employees here.",
        "no_role": "Your role is gone. Ask whoever runs the employees here to give you another.",
        "no_right": "Your role does not allow this: {right}.",
        "more_than_own": "You cannot give or take rights you do not have: {detail}.",
        "no_such_action": "There is no such action: {detail}.",
        "no_employee": "There is no such employee.",
        "off": "This employee is switched off now.",
        "not_open": "This employee is not open to you.",
        "tool_denied": "This employee is not allowed to do that ({detail}).",
        "tool_not_given": "This employee was not given that tool ({detail}).",
        "read_only": "This employee only reads: it changes nothing ({detail}).",
        "no_approver": "Somebody has to allow this, and there is nobody here who may ({detail}).",
        "second_person": "Somebody else has to allow this, not the one who asked for it.",
        "not_approver": "You are not among those who allow this employee's actions.",
        "limit_runs": "That is all for today: {detail} tasks a day. It starts afresh at midnight.",
        "limit_tokens": "That is all for today: the day's limit of {detail} tokens is used up. It starts afresh at "
                        "midnight.",
        # rights
        "right.talk": "talking to the employees",
        "right.act": "causing an action (a file, a message, another system)",
        "right.code": "running commands and programs",
        "right.approve_own": "allowing an action you asked for",
        "right.approve": "allowing an action somebody else asked for",
        "right.teach": "teaching an employee for everybody",
        "right.employees": "making and changing employees",
        "right.people": "adding people and giving roles",
        "right.tokens": "making tokens for the API",
        "right.audit": "reading the record of access",
        "right.runs": "reading other people's work",
        "right.export": "taking work out as training data",
        "right.workspace": "the workspace's own agent and settings",
        # an employee, shown to a person
        "own_agent": "My own agent",
        "own_agent.does": "the workspace's agent: everything on this computer that you allow",
        "card.does": "Does: {does}",
        "card.reads": "Knows: {reads}",
        "card.tools": "Can: {tools}",
        "card.tools.none": "Can: talk, and nothing else",
        "card.deny": "Never: {deny}",
        "card.model": "Model: {model}",
        "card.model.main": "the company's usual one",
        "card.talk": "Open to: {talk}",
        "card.approvers": "Allows its actions: {approvers}",
        "card.approvers.own": "the person who asked",
        "card.second": "never the person who asked",
        "card.off": "Switched off.",
        "mode.ask": "Asks before it changes anything.",
        "mode.auto": "Acts without asking.",
        "mode.read-only": "Only reads, changes nothing.",
        "who.everyone": "everyone here",
        "who.role": "role “{value}”",
        "who.group": "group “{value}”",
        "who.person": "{value}",
        "who.asker": "the person who asked",
        "reads.folder": "its folder {folder}",
        "reads.company": "the company's documents",
        "reads.company.folder": "the company's documents in {folder}",
        "reads.records": "the company's records",
        "reads.employee": "the documents of {name}",
        # groups of tools, as a person would say them (channels.common.tool_group)
        "tools.files": "work with files",
        "tools.files.read": "read files",
        "tools.web": "look things up on the web",
        "tools.memory": "remember and recall",
        "tools.company": "look in the company's documents",
        "tools.records": "work with the records",
        "tools.skills": "use learned skills",
        "tools.exec": "run commands and programs",
        "tools.send": "send files",
        "tools.calc": "calculate",
        "tools.agents": "hand work to coding agents",
        "tools.desktop": "use the desktop",
        "tools.other": "{name}",
    },
    "ru": {
        "unknown": "Мы ещё не знакомы. Передайте тому, кто меня настроил, ваш id: {detail}. Если у вас есть код "
                   "приглашения, пришлите его мне.",
        "inactive": "Ваш доступ выключен. Обратитесь к тому, кто здесь управляет сотрудниками.",
        "no_role": "Вашей роли больше нет. Попросите того, кто здесь управляет сотрудниками, дать вам другую.",
        "no_right": "Ваша роль этого не разрешает: {right}.",
        "more_than_own": "Нельзя дать или забрать права, которых нет у вас: {detail}.",
        "no_such_action": "Такого действия нет: {detail}.",
        "no_employee": "Такого сотрудника нет.",
        "off": "Этот сотрудник сейчас выключен.",
        "not_open": "Этот сотрудник вам не открыт.",
        "tool_denied": "Этому сотруднику это запрещено ({detail}).",
        "tool_not_given": "Этому сотруднику такой инструмент не дали ({detail}).",
        "read_only": "Этот сотрудник только читает и ничего не меняет ({detail}).",
        "no_approver": "Это должен кто-то разрешить, а разрешить здесь некому ({detail}).",
        "second_person": "Это должен разрешить кто-то другой, а не тот, кто попросил.",
        "not_approver": "Вы не из тех, кто разрешает действия этого сотрудника.",
        "limit_runs": "На сегодня всё: {detail} задач в день. В полночь счёт начнётся заново.",
        "limit_tokens": "На сегодня всё: дневной предел в {detail} токенов исчерпан. В полночь счёт начнётся "
                        "заново.",
        "right.talk": "говорить с сотрудниками",
        "right.act": "вызывать действия (файл, сообщение, другая система)",
        "right.code": "запускать команды и программы",
        "right.approve_own": "разрешать действия, о которых попросили вы сами",
        "right.approve": "разрешать действия, о которых попросили другие",
        "right.teach": "учить сотрудника для всех",
        "right.employees": "создавать и менять сотрудников",
        "right.people": "добавлять людей и давать роли",
        "right.tokens": "создавать токены для API",
        "right.audit": "читать журнал доступа",
        "right.runs": "читать чужую работу",
        "right.export": "выгружать работу для обучения",
        "right.workspace": "собственный агент рабочей папки и её настройки",
        "own_agent": "Мой собственный агент",
        "own_agent.does": "агент рабочей папки: всё на этом компьютере, что вы разрешите",
        "card.does": "Делает: {does}",
        "card.reads": "Знает: {reads}",
        "card.tools": "Может: {tools}",
        "card.tools.none": "Может: разговаривать, и больше ничего",
        "card.deny": "Никогда: {deny}",
        "card.model": "Модель: {model}",
        "card.model.main": "обычная для компании",
        "card.talk": "Открыт для: {talk}",
        "card.approvers": "Разрешает его действия: {approvers}",
        "card.approvers.own": "тот, кто попросил",
        "card.second": "никогда не тот, кто попросил",
        "card.off": "Выключен.",
        "mode.ask": "Спрашивает, прежде чем что-то изменить.",
        "mode.auto": "Действует без вопросов.",
        "mode.read-only": "Только читает, ничего не меняет.",
        "who.everyone": "все, кого здесь знают",
        "who.role": "роль «{value}»",
        "who.group": "группа «{value}»",
        "who.person": "{value}",
        "who.asker": "тот, кто попросил",
        "reads.folder": "свою папку {folder}",
        "reads.company": "документы компании",
        "reads.company.folder": "документы компании в {folder}",
        "reads.records": "записи компании",
        "reads.employee": "документы сотрудника {name}",
        "tools.files": "работать с файлами",
        "tools.files.read": "читать файлы",
        "tools.web": "искать в интернете",
        "tools.memory": "запоминать и вспоминать",
        "tools.company": "искать в документах компании",
        "tools.records": "работать с записями",
        "tools.skills": "пользоваться выученными навыками",
        "tools.exec": "запускать команды и программы",
        "tools.send": "присылать файлы",
        "tools.calc": "считать",
        "tools.agents": "поручать работу агентам-программистам",
        "tools.desktop": "работать на компьютере",
        "tools.other": "{name}",
    },
}


def lang(value: str | None) -> str:
    """A language this table has: ``ru`` for anything that starts so, else ``en``."""
    return "ru" if str(value or "").strip().lower().startswith("ru") else "en"


def say(language: str | None, key: str, **fields: Any) -> str:
    """The line of ``key``, with ``{names}`` filled in as they are, all at once: a value with braces stays as it is."""
    line = TEXT[lang(language)].get(key) or TEXT["en"].get(key) or key
    return FIELD.sub(lambda m: str(fields[m.group(1)]) if m.group(1) in fields else m.group(0), line)


def reason(language: str | None, decision: "Decision") -> str:
    """Why something was refused, said to a person."""
    right = f"right.{decision.detail}"
    return say(language, decision.reason, detail=decision.detail,
               right=say(language, right) if right in TEXT["en"] else decision.detail)
