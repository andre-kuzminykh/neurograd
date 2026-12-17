"""Build article.md and article.ru.md from their sources here, and check them.

The sources cite as [pN], where N is the number of the work in paper.md's reference list. The build renumbers the
citations by first mention, appends the cited references (tags translated for Russian), joins every inline formula
that a line break splits, and checks that the two languages agree: the same numbered headings, equation tags, tables
and citation sequence.

    python3 research/syntropic-learning/article-src/build.py           # write both articles
    python3 research/syntropic-learning/article-src/build.py --check   # fail if the committed articles differ

Standard library only. Exits non-zero on any failed check and then writes nothing.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
PAPER = FOLDER / "paper.md"
JOBS = {  # language: (source, output)
    "en": (HERE / "article.en.src.md", FOLDER / "article.md"),
    "ru": (HERE / "article.ru.src.md", FOLDER / "article.ru.md"),
}
KEYS = re.compile(r"\[(p\d+(?:,\s*p\d+)*)\]")

RU_TAGS = [
    ("(preprint; abstract read)", "(препринт; прочитана аннотация)"),
    ("(abstract read)", "(прочитана аннотация)"),
    ("(preprint, work in progress)", "(препринт, работа в процессе)"),
    ("(preprint)", "(препринт)"),
    ("preprint", "препринт"),
    ("(ACL 2026 per S2)", "(ACL 2026 по данным Semantic Scholar)"),
    ("(SaTML 2026 per S2)", "(SaTML 2026 по данным Semantic Scholar)"),
    ("(venue per S2)", "(место публикации — по данным Semantic Scholar)"),
    ("(per S2)", "(по данным Semantic Scholar)"),
    ("(venue and pages: partly)", "(место публикации и страницы — частично по вторичному источнику)"),
    ("(journal version not checked)", "(журнальная версия не проверялась)"),
    ("(Multimodal models.)", "(Мультимодальные модели.)"),
    ("Russian original:", "Русский оригинал:"),
    ("read 2026-12-16", "прочитано 16.12.2026"),
    ("chapters 1–2 of", "главы 1–2 в"),
]
NOTE = {
    "en": ("Every entry was checked on its primary page (arXiv abstract or API record, proceedings page, DOI record, "
           "or the vendor's documentation) on 16 December 2026, except where marked: \"S2\" = venue from the "
           "Semantic Scholar record only; \"partly\" = some fields from a secondary listing.\n\n"),
    "ru": ("Каждая запись проверена на первоисточнике (страница arXiv или запись его API, страница сборника трудов, "
           "запись DOI или документация производителя) 16 декабря 2026 г., кроме отмеченных: «по данным Semantic "
           "Scholar» — место публикации взято только из этой записи; «частично» — часть полей из вторичного "
           "списка.\n\n"),
}


def references():
    text = PAPER.read_text(encoding="utf-8")
    block = text.split("## References", 1)[1].split("## Appendix A", 1)[0]
    return {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"^(\d+)\. (.+)$", block, re.M)}


def compress(ns):
    ns = sorted(set(ns))
    parts, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        parts.extend([f"{ns[i]}–{ns[j]}"] if j - i >= 2 else [str(x) for x in ns[i:j + 1]])
        i = j + 1
    return "[" + ", ".join(parts) + "]"


def odd_dollars(line):
    return re.sub(r"`[^`]*`", "", line).replace("$$", "").count("$") % 2 == 1


def join_inline_math(text):
    lines, out, i, code = text.split("\n"), [], 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            code = not code
        if not code and line.strip() != "$$" and odd_dollars(line):
            while odd_dollars(line) and i + 1 < len(lines):
                i += 1
                line = line.rstrip() + " " + lines[i].lstrip()
        out.append(line)
        i += 1
    return "\n".join(out)


def build(lang, refs, errors):
    source = JOBS[lang][0].read_text(encoding="utf-8")
    order = []
    for m in KEYS.finditer(source):
        for k in map(int, re.findall(r"p(\d+)", m.group(1))):
            if k not in order:
                order.append(k)
    missing = [k for k in order if k not in refs]
    if missing:
        errors.append(f"{lang}: keys not in paper.md's reference list: {missing}")
        return None, order
    num = {k: i + 1 for i, k in enumerate(order)}
    text = KEYS.sub(lambda m: compress([num[int(k)] for k in re.findall(r"p(\d+)", m.group(1))]), source)
    if re.search(r"\[p\d", text):
        errors.append(f"{lang}: a citation key outside the [pN, pM] form is left")
    entries = []
    for k in order:
        entry = refs[k]
        if lang == "ru":
            for a, b in RU_TAGS:
                entry = entry.replace(a, b)
        entries.append(f"{num[k]}. {entry}")
    if text.count("REFERENCES_HERE") != 1:
        errors.append(f"{lang}: the source must hold REFERENCES_HERE exactly once")
    text = join_inline_math(text.replace("REFERENCES_HERE", NOTE[lang] + "\n".join(entries)))
    code = display = False
    for n, line in enumerate(text.split("\n"), 1):
        if line.startswith("```"):
            code = not code
        elif not code and line.strip() == "$$":
            display = not display
        elif not code and not display and odd_dollars(line):
            errors.append(f"{lang}: line {n}: an inline formula is not closed")
    return text, order


def shape(text):
    body = re.sub(r"```[\s\S]*?```", "", text)
    return {
        "numbered headings": re.findall(r"^(#+) (\d+(?:\.\d+)*|[A-ZА-Я]\.)", body, re.M),
        "headings": len(re.findall(r"^#+ ", body, re.M)),
        "equation tags": re.findall(r"\\tag\{(\d+)\}", text),
        "tables": re.findall(r"^\*\*(?:Table|Таблица) (\d+)\.", text, re.M),
        "citations": re.findall(r"\[\d+(?:[–,]\s?\d+)*\]", text.split("REFERENCES_HERE")[0]),
    }


def main():
    check = "--check" in sys.argv[1:]
    refs, errors, built = references(), [], {}
    for lang in JOBS:
        built[lang] = build(lang, refs, errors)
    if not errors:
        en, ru = shape(built["en"][0]), shape(built["ru"][0])
        for key in en:
            if en[key] != ru[key]:
                errors.append(f"English and Russian differ in their {key}")
        if built["en"][1] != built["ru"][1]:
            errors.append("English and Russian cite works in a different order")
    if errors:
        print("\n".join(errors))
        return 1
    stale = []
    for lang, (text, order) in built.items():
        out = JOBS[lang][1]
        if check:
            if not out.exists() or out.read_text(encoding="utf-8") != text:
                stale.append(out.name)
        else:
            out.write_text(text, encoding="utf-8")
        print(f"{out.name}: {len(order)} references, {len(shape(text)['equation tags'])} equations")
    if stale:
        print("out of date with the sources (edit the sources, then build): " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
