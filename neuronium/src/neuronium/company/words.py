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
        "more_than_own": "You cannot give or take rights you do not have: {right}.",
        "acts_alone": "This employee acts without asking, and may do what your role does not allow: {right}. You can "
                      "switch it off or remove it; to change it or switch it on takes somebody who may do the same.",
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
        "card.unshared": "Not shared with it yet (an owner can do that): {what}",
        "card.deny": "Never: {deny}",
        "card.not_here": "Not found here, a typo or a server that is not connected: {tools}",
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
        "who.everyone": "everyone here, guests too",
        "who.team": "everyone here but guests",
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
        # in a messenger (channels.office)
        "chat.help": "I am the way to the company's AI employees. Write what you need in your own words. Files and "
                     "voice messages work too.\n\n"
                     "**Words I know**\n"
                     "• **employees**: who works here and who answers you\n"
                     "• **new**: start the conversation afresh\n"
                     "• **stop**: stop the task that runs now\n"
                     "• **status**: what is going on\n"
                     "• **preferences**: how you like answers\n"
                     "• **forget me**: delete what is kept of you\n\n"
                     "Begin with a name to choose who answers: “Suppliers: where is order 17?”",
        "chat.help.one": "I am {name}. {does}\n\nWrite what you need in your own words. Files and voice messages work "
                         "too.\n\n"
                         "**Words I know**\n"
                         "• **new**: start the conversation afresh\n"
                         "• **stop**: stop the task that runs now\n"
                         "• **status**: what is going on\n"
                         "• **preferences**: how you like answers\n"
                         "• **forget me**: delete what is kept of you",
        "chat.help.manage": "**For you, as somebody who manages here**\n"
                            "• **hire** and whom you need: I draft an employee, you say yes\n"
                            "• **invite**: a code that lets one person in",
        "chat.welcome": "Welcome! Your role here: {role}.",
        "chat.bad_code": "This code opens nothing: it was used, or its time is over. Ask for a new one.",
        "chat.nobody": "There is no employee here for you to talk to yet.",
        "chat.nobody.manage": "There are no employees yet. Tell me whom you need, for example: “hire someone who answers "
                              "suppliers about their orders”.",
        "chat.who": "Who should answer?",
        "chat.who.about": "Who should answer this: “{text}”?",
        "chat.who.name": "Who should answer? Begin with a name (“Suppliers: …”). Write “employees” to me in a private "
                         "chat to see who is there.",
        "chat.now": "**{name}** answers here now.",
        "chat.list": "**Who works here**",
        "chat.list.one": "• **{name}**: {does}",
        "chat.list.now": "• **{name}** (answers here now): {does}",
        "chat.queued": "Got it. I do this next.",
        "chat.stopping": "Stopping…",
        "chat.idle": "Nothing is running now.",
        "chat.stopped": "⏹ Stopped. Done so far:\n{done}",
        "chat.stopped.nothing": "⏹ Stopped before anything was done.",
        "chat.failed": "This did not work out: {why}",
        "chat.empty": "(no answer)",
        "chat.not_passed": "⚠️ My check of this answer did not pass: {why}",
        "chat.gave_up": "Twice my program ended while I worked on this, so I leave it. Send it again if you still need it.",
        "chat.too_long": "This message is too long for me. Send it as a file.",
        "chat.no_text": "I see no text here. Write what I should do.",
        "chat.file": "Saved: {names}. Now write what to do with it.",
        "chat.file.big": "{name} is too big for me ({size} at most).",
        "chat.file.failed": "I could not get the file: {why}",
        "chat.voice.failed": "I could not make out the voice message: {why}",
        "chat.status": "Answers here: {name}\nNow: {now}\nWaiting: {waiting}\nYour tasks today: {runs}",
        "chat.status.runs": "at work for {minutes} min",
        "chat.status.of": "{n} of {limit}",
        "chat.new": "A new conversation. What was said before is not read any more.",
        "chat.steer": "➕ Added to the task that runs.",
        "chat.steer.late": "The task ended before it could take this, so I do it next.",
        "chat.steer.apart": "I do this next, on its own.",
        "chat.steer.over": "That task is over.",
        "chat.fix": "What was wrong? Write it in one message.",
        "chat.fix.thanks": "Thank you, noted.",
        "chat.fix.whole": "Write the whole answer as it should have been, in one message.",
        "chat.fix.right": "Thank you, kept as the right answer.",
        "chat.fix.skipped": "Noted 👎.",
        "chat.rated": "Noted 👍",
        "chat.old": "This answer is no longer in the conversation.",
        "chat.not_yours": "This was for somebody else.",
        "chat.gone": "This button is no longer of use.",
        "chat.cannot_continue": "There is nothing to go on from: start it again.",
        "chat.redo": "{question}\n\nThe last answer was not right: {comment}. Do it again with this in mind.",
        "chat.ask": "✋ **{name}** asks for a yes: {what}",
        "chat.ask.by": "The task is from {name}.",
        "chat.ask.waits": "✋ {name} needs a yes for this: {what}. Waiting for: {people}.",
        "chat.allowed": "✅ Allowed by {name}.",
        "chat.denied": "✖️ Not allowed by {name}.",
        "chat.expired": "⌛ Nobody answered in time, so it was not done.",
        "chat.withdrawn": "The task no longer waits for this.",
        "chat.answered": "Answered already.",
        "chat.question": "❓ {question}",
        "chat.by_name": "(Here I see only messages that name me.)",
        "chat.kept": "📌 From now on, in every answer to you: “{text}”",
        "chat.kept.quiet": "📌 Kept for every answer to you. Write “preferences” to me in a private chat to see it or take it "
                           "back.",
        "chat.taken_back": "↩️ Taken back: “{text}”",
        "chat.prefs": "**How you like answers** (only you see this)",
        "chat.prefs.none": "Nothing is kept yet. Say it in your own words: “always give me prices with VAT”, “answer me "
                           "shorter”.",
        "chat.prefs.more": "To add one, say it in your own words.",
        "chat.propose": "You have said more than once: {said}. Shall I keep to this in every answer to you: “{text}”?",
        "chat.propose.no": "All right, not kept.",
        "chat.forget": "This deletes what I keep of you: how you like answers, our conversations, the tasks you gave, the "
                       "files you sent. The record of who did what stays, without your words, and so does your access. "
                       "What stands here in the chat you delete yourself. Go on?",
        "chat.forget.done": "Done. Deleted: wishes {preferences}, tasks {runs}, files {files}.",
        "chat.forget.no": "All right, nothing was deleted.",
        "chat.drafting": "Drafting…",
        "chat.draft": "**A draft of a new employee**",
        "chat.draft.change": "**How {name} would be**",
        "chat.draft.how": "**What it is told**",
        "chat.draft.what": "What should be different? Write it in one message.",
        "chat.draft.gone": "This draft is gone. Say again whom you need.",
        "chat.draft.no": "All right, nothing was made.",
        "chat.hire.how": "Write whom you need after the word, for example: “hire someone who answers suppliers about their "
                         "orders”.",
        "chat.hire.offer": "Shall I draft a new employee for this?",
        "chat.hired": "✅ **{name}** works here now. Put documents it should know into the folder {folder}, then run "
                      "`neuronium employee read {id}`.",
        "chat.changed": "✅ Saved.",
        "chat.remove": "Remove {name}? Its memory is put aside, its folder stays.",
        "chat.removed": "{name} no longer works here.",
        "chat.private": "Write this to me in a private chat.",
        "chat.invite": "Which role should the person get?",
        "chat.invited": "Send this code to one person. They write it to me here, in a private chat:\n\n**{code}**\n\nIt "
                        "works once, for {days} days, and gives the role “{role}”.",
        "chat.invited.link": "Or send them this link: {link}",
        "chat.help.company": "AI employees: /hire and whom you need (I draft one, you say yes); /employees shows them and "
                             "lets you choose who answers here; /invite lets a person in. /preferences: how you like "
                             "answers.",
        # the menu of the bot's words
        "menu.employees": "who works here, and who answers you",
        "menu.new": "start the conversation afresh",
        "menu.stop": "stop the task that runs now",
        "menu.status": "what is going on",
        "menu.preferences": "how you like answers",
        "menu.forget_me": "delete what is kept of you",
        "menu.help": "what I do, and the words I know",
        "menu.hire": "a new AI employee, from your own words",
        "menu.invite": "a code that lets one person in",
        # buttons
        "b.stop": "⏹ Stop", "b.continue": "▶️ Continue", "b.again": "🔁 Try again", "b.redo": "🔁 Redo with this",
        "b.skip": "Skip", "b.right": "✍️ Give the right answer", "b.undo": "↩️ Undo", "b.yes": "✅ Yes", "b.no": "✖️ No", "b.allow": "✅ Allow",
        "b.deny": "✖️ Don't allow", "b.always": "✅ Always allow this", "b.create": "✅ Create", "b.save": "✅ Save",
        "b.change": "✏️ Change", "b.apart": "⏭ Separately", "b.on": "▶️ Switch on", "b.off": "⏸ Switch off",
        "b.remove": "🗑 Remove", "b.manage": "⚙️ {name}", "b.answer": "No, just answer", "b.talk": "💬 Talk to {name}",
    },
    "ru": {
        "unknown": "Мы ещё не знакомы. Передайте тому, кто меня настроил, ваш id: {detail}. Если у вас есть код "
                   "приглашения, пришлите его мне.",
        "inactive": "Ваш доступ выключен. Обратитесь к тому, кто здесь управляет сотрудниками.",
        "no_role": "Вашей роли больше нет. Попросите того, кто здесь управляет сотрудниками, дать вам другую.",
        "no_right": "Ваша роль этого не разрешает: {right}.",
        "more_than_own": "Нельзя дать или забрать права, которых нет у вас: {right}.",
        "acts_alone": "Этот сотрудник действует без спроса и может то, чего ваша роль не разрешает: {right}. Вы можете "
                      "выключить его или убрать; изменить или включить его может тот, кому это тоже разрешено.",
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
        "card.unshared": "Ещё не открыты ему (это может владелец): {what}",
        "card.deny": "Никогда: {deny}",
        "card.not_here": "Здесь такого нет, опечатка или сервер не подключён: {tools}",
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
        "who.everyone": "все, кого здесь знают, и гости",
        "who.team": "все, кого здесь знают, кроме гостей",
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
        "chat.help": "Через меня можно говорить с ИИ-сотрудниками компании. Напишите своими словами, что нужно. Файлы и "
                     "голосовые я тоже понимаю.\n\n"
                     "**Слова, которые я знаю**\n"
                     "• **сотрудники**: кто здесь работает и кто вам отвечает\n"
                     "• **новый**: начать разговор заново\n"
                     "• **стоп**: остановить задачу, которая идёт\n"
                     "• **статус**: что сейчас происходит\n"
                     "• **предпочтения**: какие ответы вам удобны\n"
                     "• **забудь меня**: удалить то, что о вас хранится\n\n"
                     "Начните с имени, чтобы выбрать, кто ответит: «Снабжение: где заказ 17?»",
        "chat.help.one": "Я {name}. {does}\n\nНапишите своими словами, что нужно. Файлы и голосовые я тоже "
                         "понимаю.\n\n"
                         "**Слова, которые я знаю**\n"
                         "• **новый**: начать разговор заново\n"
                         "• **стоп**: остановить задачу, которая идёт\n"
                         "• **статус**: что сейчас происходит\n"
                         "• **предпочтения**: какие ответы вам удобны\n"
                         "• **забудь меня**: удалить то, что о вас хранится",
        "chat.help.manage": "**Для вас, раз вы здесь управляете**\n"
                            "• **нанять** и кто вам нужен: я составлю черновик сотрудника, вы скажете «да»\n"
                            "• **пригласить**: код, который впустит одного человека",
        "chat.welcome": "Добро пожаловать! Ваша роль здесь: {role}.",
        "chat.bad_code": "Этот код ничего не открывает: им уже воспользовались или срок вышел. Попросите новый.",
        "chat.nobody": "Здесь пока нет сотрудника, с которым вы можете говорить.",
        "chat.nobody.manage": "Сотрудников пока нет. Скажите, кто вам нужен, например: «нанять того, кто отвечает "
                              "поставщикам про их заказы».",
        "chat.who": "Кто должен ответить?",
        "chat.who.about": "Кто должен ответить на это: «{text}»?",
        "chat.who.name": "Кто должен ответить? Начните с имени («Снабжение: …»). Напишите мне «сотрудники» в личном чате, "
                         "чтобы увидеть, кто есть.",
        "chat.now": "Теперь здесь отвечает **{name}**.",
        "chat.list": "**Кто здесь работает**",
        "chat.list.one": "• **{name}**: {does}",
        "chat.list.now": "• **{name}** (сейчас отвечает здесь): {does}",
        "chat.queued": "Принял. Сделаю это следующим.",
        "chat.stopping": "Останавливаю…",
        "chat.idle": "Сейчас ничего не выполняется.",
        "chat.stopped": "⏹ Остановлено. Успел:\n{done}",
        "chat.stopped.nothing": "⏹ Остановлено до того, как что-то было сделано.",
        "chat.failed": "Не получилось: {why}",
        "chat.empty": "(нет ответа)",
        "chat.not_passed": "⚠️ Моя проверка этого ответа не прошла: {why}",
        "chat.gave_up": "Пока я над этим работал, программа дважды завершилась, поэтому я это оставляю. Пришлите ещё раз, "
                        "если это всё ещё нужно.",
        "chat.too_long": "Это сообщение слишком длинное для меня. Пришлите его файлом.",
        "chat.no_text": "Я не вижу здесь текста. Напишите, что сделать.",
        "chat.file": "Сохранил: {names}. Теперь напишите, что с этим сделать.",
        "chat.file.big": "{name} слишком большой для меня (не больше {size}).",
        "chat.file.failed": "Не смог получить файл: {why}",
        "chat.voice.failed": "Не разобрал голосовое сообщение: {why}",
        "chat.status": "Здесь отвечает: {name}\nСейчас: {now}\nВ очереди: {waiting}\nВаших задач сегодня: {runs}",
        "chat.status.runs": "работает уже {minutes} мин",
        "chat.status.of": "{n} из {limit}",
        "chat.new": "Новый разговор. Сказанное раньше больше не читается.",
        "chat.steer": "➕ Добавил к задаче, которая идёт.",
        "chat.steer.late": "Задача закончилась раньше, чем успела это учесть, поэтому сделаю следующим.",
        "chat.steer.apart": "Сделаю это следующим, отдельно.",
        "chat.steer.over": "Та задача уже закончилась.",
        "chat.fix": "Что не так? Напишите одним сообщением.",
        "chat.fix.thanks": "Спасибо, учёл.",
        "chat.fix.whole": "Напишите ответ целиком, каким он должен был быть, одним сообщением.",
        "chat.fix.right": "Спасибо, сохранил как правильный ответ.",
        "chat.fix.skipped": "Учёл 👎.",
        "chat.rated": "Учёл 👍",
        "chat.old": "Этого ответа больше нет в разговоре.",
        "chat.not_yours": "Это было не для вас.",
        "chat.gone": "Эта кнопка больше не действует.",
        "chat.cannot_continue": "Продолжать не с чего: начните заново.",
        "chat.redo": "{question}\n\nПрошлый ответ не подошёл: {comment}. Сделай заново с учётом этого.",
        "chat.ask": "✋ **{name}** просит разрешения: {what}",
        "chat.ask.by": "Задачу дал(а) {name}.",
        "chat.ask.waits": "✋ {name} ждёт разрешения: {what}. Разрешить могут: {people}.",
        "chat.allowed": "✅ Разрешил(а) {name}.",
        "chat.denied": "✖️ Не разрешил(а) {name}.",
        "chat.expired": "⌛ Вовремя никто не ответил, поэтому это не сделано.",
        "chat.withdrawn": "Задача этого больше не ждёт.",
        "chat.answered": "На это уже ответили.",
        "chat.question": "❓ {question}",
        "chat.by_name": "(Здесь я вижу только сообщения, где меня назвали.)",
        "chat.kept": "📌 Теперь в каждом ответе вам: «{text}»",
        "chat.kept.quiet": "📌 Запомнил для всех ответов вам. Напишите мне «предпочтения» в личном чате, чтобы посмотреть "
                           "или отменить.",
        "chat.taken_back": "↩️ Отменил: «{text}»",
        "chat.prefs": "**Какие ответы вам удобны** (это видите только вы)",
        "chat.prefs.none": "Пока ничего не записано. Скажите своими словами: «всегда давай мне цены с НДС», «отвечай "
                           "короче».",
        "chat.prefs.more": "Чтобы добавить, скажите своими словами.",
        "chat.propose": "Вы говорили это не один раз: {said}. Учитывать в каждом ответе вам: «{text}»?",
        "chat.propose.no": "Хорошо, не запоминаю.",
        "chat.forget": "Будет удалено то, что я о вас храню: какие ответы вам удобны, наши разговоры, ваши задачи и файлы, "
                       "которые вы присылали. Запись о том, кто что делал, останется, но без ваших слов; доступ тоже "
                       "останется. Сообщения здесь, в чате, удалите сами. Продолжить?",
        "chat.forget.done": "Готово. Удалено: пожеланий {preferences}, задач {runs}, файлов {files}.",
        "chat.forget.no": "Хорошо, ничего не удалено.",
        "chat.drafting": "Составляю черновик…",
        "chat.draft": "**Черновик нового сотрудника**",
        "chat.draft.change": "**Каким станет {name}**",
        "chat.draft.how": "**Что ему сказано**",
        "chat.draft.what": "Что сделать иначе? Напишите одним сообщением.",
        "chat.draft.gone": "Этого черновика больше нет. Скажите ещё раз, кто вам нужен.",
        "chat.draft.no": "Хорошо, никого не создаю.",
        "chat.hire.how": "Напишите после этого слова, кто вам нужен, например: «нанять того, кто отвечает поставщикам про их "
                         "заказы».",
        "chat.hire.offer": "Составить для этого черновик нового сотрудника?",
        "chat.hired": "✅ **{name}** теперь здесь работает. Документы, которые он должен знать, положите в папку {folder} и "
                      "выполните `neuronium employee read {id}`.",
        "chat.changed": "✅ Сохранил.",
        "chat.remove": "Убрать сотрудника {name}? Его память отложится в сторону, папка останется.",
        "chat.removed": "{name} здесь больше не работает.",
        "chat.private": "Напишите это мне в личном чате.",
        "chat.invite": "Какую роль дать человеку?",
        "chat.invited": "Отправьте этот код одному человеку. Пусть напишет его мне сюда, в личный чат:\n\n**{code}**\n\n"
                        "Код сработает один раз, действует {days} дн. и даёт роль «{role}».",
        "chat.invited.link": "Или отправьте эту ссылку: {link}",
        "chat.help.company": "ИИ-сотрудники: /hire и кто вам нужен (я составлю черновик, вы скажете «да»); /employees "
                             "покажет, кто здесь работает, и даст выбрать, кто отвечает; /invite впустит человека. "
                             "/preferences: какие ответы вы любите.",
        "menu.employees": "кто здесь работает и кто вам отвечает",
        "menu.new": "начать разговор заново",
        "menu.stop": "остановить задачу, которая идёт",
        "menu.status": "что сейчас происходит",
        "menu.preferences": "какие ответы вы любите",
        "menu.forget_me": "удалить всё, что о вас хранится",
        "menu.help": "что я умею и какие слова знаю",
        "menu.hire": "новый ИИ-сотрудник, вашими словами",
        "menu.invite": "код, который впустит одного человека",
        "b.stop": "⏹ Остановить", "b.continue": "▶️ Продолжить", "b.again": "🔁 Ещё раз", "b.redo": "🔁 Переделать с учётом",
        "b.skip": "Пропустить", "b.right": "✍️ Дать правильный ответ", "b.undo": "↩️ Отменить", "b.yes": "✅ Да", "b.no": "✖️ Нет", "b.allow": "✅ Разрешить",
        "b.deny": "✖️ Не разрешать", "b.always": "✅ Разрешать это всегда", "b.create": "✅ Создать", "b.save": "✅ Сохранить",
        "b.change": "✏️ Изменить", "b.apart": "⏭ Отдельно", "b.on": "▶️ Включить", "b.off": "⏸ Выключить",
        "b.remove": "🗑 Убрать", "b.manage": "⚙️ {name}", "b.answer": "Нет, просто ответь",
        "b.talk": "💬 Поговорить: {name}",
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
    rights = [say(language, f"right.{r}") if f"right.{r}" in TEXT["en"] else r for r in decision.detail.split(", ")]
    return say(language, decision.reason, detail=decision.detail, right=", ".join(rights))
