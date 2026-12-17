"""Lexical text matching, with the standard library only.

The reference simulator decides whether a memory or a stated preference bears on a candidate by the words they
share. Embeddings or a model would understand far more; these functions only have to be deterministic, offline
and transparent, so that every verdict can be traced to the words that caused it.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Mapping

_WORD = re.compile(r"\w+")
STEM = 5  # words are cut to their first five letters: a crude stem that works the same in every script
_STOP = frozenset(w.replace("ё", "е") for w in (
    "a an the and or of to in on for with by is are was were be been it this that these those as at from "
    "into about what which who whom how why when where do does did can could should would will may might "
    "i you he she we they me my your our their its not no yes if then than so such please "
    "и в во на с со к ко по о об от до из за для не ни но а или же ли что как это этот эта эти то "
    "так там тут где когда кто чем при над под без у мы вы они он она оно его ее её их мне меня тебя нам вам "
    "был была были быть есть будет можно нужно надо пожалуйста").split())


def words(text: str) -> list[str]:
    """Lower-case word tokens of any script, without function words and one-letter tokens."""
    return [w for w in _WORD.findall((text or "").lower().replace("ё", "е")) if len(w) > 1 and w not in _STOP]


def features(text: str) -> set[str]:
    """The text's words cut to ``STEM`` letters ("notifications" meets "notification", "уведомлений" meets
    "уведомления"); crude, and the same in every language."""
    return {w[:STEM] for w in words(text)}


def similarity(a: str, b: str) -> float:
    """How much two texts share, in [0, 1]: |A∩B| / sqrt(|A|·|B|) over their features."""
    return overlap(features(a), features(b))


def overlap(fa: set[str] | frozenset[str], fb: set[str] | frozenset[str]) -> float:
    """``similarity`` of two texts whose features are already cut."""
    if not fa or not fb:
        return 0.0
    return len(fa & fb) / math.sqrt(len(fa) * len(fb))


# -- words as Neuronium counts them ----------------------------------------------------------------------------------
# A copy of Neuronium's tokenizer and stemmer (``neuronium.util``: ``tokenize`` and ``_stem``), so that Pygmalion's own
# search and the host's rank by the same words; the family's integration tests fail when the two drift apart. One
# difference: a word in a script other than Latin or Cyrillic is kept here, where Neuronium's tokenizer drops it.
_TOKEN = re.compile(r"\w+")
_EN_SUFFIXES = ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "er", "ed", "ly",
                "es", "s")
_RU_SUFFIXES = ("иями", "ями", "ами", "ией", "ием", "иях", "ого", "его", "ому", "ему", "ыми", "ими", "ость", "ала",
                "ила", "ыла", "ела", "али", "или", "ыли", "ели", "ать", "ять", "ить", "еть", "уть", "ует", "уют",
                "ают", "яют", "ешь", "ете", "ишь", "ите", "ах", "ях", "ой", "ей", "ий", "ый", "ым", "им", "ая",
                "яя", "ое", "ее", "ые", "ие", "ом", "ем", "ам", "ям", "ую", "юю", "ал", "ил", "ыл",
                "ел", "ет", "ют", "ит", "ат", "ят", "а", "я", "о", "е", "ы", "и", "у", "ю", "ь", "й")


def _strip(word: str, suffixes: tuple[str, ...], keep: int) -> str:
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= keep:
            if suf in ("ies", "ied"):
                return word[: -len(suf)] + "y"
            if suf in ("er", "ers") and len(word) - len(suf) < 4:
                continue
            if suf in ("s", "es") and word.endswith("ss"):
                return word
            return word[: -len(suf)]
    return word


def stem(word: str) -> str:
    """A light stem for English and Russian (Neuronium's): strip one common ending, then cut a long word, Russian
    at five letters and the rest at six. "founded" meets "founder", "Ромашка" meets "Ромашку"."""
    if not word.isalpha():
        return word
    if "а" <= word[0] <= "я" or word[0] == "ё":
        return _strip(word.replace("ё", "е"), _RU_SUFFIXES, 3)[:5]
    return _strip(word, _EN_SUFFIXES, 3)[:6]


def stems(text: str) -> list[str]:
    """The stemmed words of a text, in order and with repeats, without function words and one-letter tokens."""
    return [stem(w) for w in (t.lower() for t in _TOKEN.findall(text or ""))
            if len(w) > 1 and w.replace("ё", "е") not in _STOP]


class BM25:
    """Okapi BM25 (Robertson & Zaragoza 2009) over documents given as their stems counted (``{stem: times}``),
    with Neuronium's constants: k1 = 1.4, b = 0.75. A word in *n* of *N* documents weighs ln(1 + (N − n + ½) /
    (n + ½)); its count in a document saturates, and a long document is measured against the average length, so a
    long record that mentions everything does not beat a short one about the question. Counted once, asked many
    times: a query touches only the documents that hold its words."""

    k1 = 1.4
    b = 0.75

    def __init__(self, docs: Iterable[Mapping[str, int]]) -> None:
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, counts in enumerate(docs):
            self.lengths.append(sum(counts.values()))
            for term, times in counts.items():
                self.postings.setdefault(term, []).append((i, times))
        self.n = len(self.lengths)
        self.avgdl = (sum(self.lengths) / self.n or 1.0) if self.n else 1.0

    def idf(self, term: str) -> float:
        """How much a stem tells: 0 for one no document has."""
        hits = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.n - hits + 0.5) / (hits + 0.5)) if hits else 0.0

    def scores(self, query: Iterable[str]) -> dict[int, float]:
        """Each matching document's score (by its position), for the query's stems, each counted once."""
        out: dict[int, float] = {}
        k1, b, avgdl, lengths = self.k1, self.b, self.avgdl, self.lengths
        for term in dict.fromkeys(query):
            hits = self.postings.get(term)
            if not hits:
                continue
            idf = math.log(1.0 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                out[i] = out.get(i, 0.0) + idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / avgdl))
        return out


def mentions(text: str, topic: str) -> bool:
    """Whether ``text`` speaks of ``topic``: at least half of the topic's words appear in it."""
    ft = features(topic)
    return bool(ft) and len(ft & features(text)) / len(ft) >= 0.5


_FIRST_PERSON_RU = frozenset(w.replace("ё", "е") for w in (
    "я меня мне мной мною мой моя моё мои моего моей моему моим моих моими мою "
    "мы нас нам нами наш наша наше наши нашего нашей нашему нашим наших нашими нашу").split())
_FIRST_PERSON_EN = frozenset("me my mine myself we our ours ourselves".split())


_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
_LATIN = re.compile(r"[a-z]", re.IGNORECASE)
# capitalized, words after which a capital I is the numeral one: "Part I", "Type I", "World War I"
_NUMBERED = frozenset("part type phase stage level class grade act book volume vol chapter season epoch era "
                      "article section appendix category tier war round group division league".split())


def first_person(text: str) -> list[str]:
    """The first-person words in ``text`` ("I", "my", "we", "я", "мне", "наш" …), in order, each once.

    A record about a persona is kept in the third person; this is how a first-person one is caught. Russian is
    compared without regard to case, and these are not pronouns:

    * a word in capitals, which is an acronym: "US", "ME Corp", "MY-2020";
    * "I" as the Roman numeral one: in a text written mostly in Cyrillic ("Пётр I", "занял I место"), after a
      capitalized word that takes a number ("Part I", "World War I"; "in part I said" stays the pronoun), or after
      a name within a sentence at the end of a clause ("Elizabeth I," "Peter I.");
    * "Я" followed by a full stop, which is an initial ("Я. Иванов").

    It is a word check, not a parser: "Peter I founded the city" is still taken for the pronoun, and "us" counts
    only in lower case."""
    text = text or ""
    cyrillic = len(_CYRILLIC.findall(text)) > len(_LATIN.findall(text))
    tokens = list(_WORD.finditer(text))
    found: list[str] = []
    for i, match in enumerate(tokens):
        token = match.group()
        if len(token) > 1 and token.isupper():
            continue
        if token == "I":
            if _numeral_one(text, tokens, i, cyrillic):
                continue
        elif token == "Я" and text[match.end():match.end() + 1] == ".":
            continue
        elif not (token == "us" or token.lower().replace("ё", "е") in _FIRST_PERSON_EN | _FIRST_PERSON_RU):
            continue
        if token not in found:
            found.append(token)
    return found


def _numeral_one(text: str, tokens: list[re.Match[str]], i: int, cyrillic: bool) -> bool:
    """Whether the capital I at ``tokens[i]`` is the Roman numeral one rather than the pronoun."""
    if cyrillic:
        return True
    if i == 0:
        return False
    prev, here = tokens[i - 1], tokens[i]
    if prev.group()[:1].isupper() and prev.group().lower() in _NUMBERED:
        return True
    before = text[:prev.start()].rstrip()
    after = text[here.end():].lstrip()
    return (prev.group()[:1].isupper() and not text[prev.end():here.start()].strip()
            and bool(before) and before[-1] not in ".!?" and (not after or after[0] in ".,;:)!?"))


def clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
