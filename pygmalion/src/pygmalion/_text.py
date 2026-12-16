"""Lexical text matching, with the standard library only.

The reference simulator decides whether a memory or a stated preference bears on a candidate by the words they
share. Embeddings or a model would understand far more; these functions only have to be deterministic, offline
and transparent, so that every verdict can be traced to the words that caused it.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from itertools import chain
from typing import Iterable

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


class Lexicon:
    """What each feature weighs among a set of texts: one that few of them use tells more than one that most use
    (the inverse document frequency, counted as BM25 counts it: ln(1 + (N − n + ½) / (n + ½)) for a feature in n
    of N texts). ``similarity`` is then the cosine of two feature sets, each feature weighted so; a feature that
    none of the texts has weighs nothing."""

    def __init__(self, texts: Iterable[set[str] | frozenset[str]]) -> None:
        sets = list(texts)
        counts = Counter(chain.from_iterable(sets))
        n = self.n = len(sets)
        self.idf = {f: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for f, c in counts.items()}

    def similarity(self, query: set[str] | frozenset[str], text: set[str] | frozenset[str]) -> float:
        """In [0, 1]: the weight of the features shared, over the root of the two texts' weights."""
        shared = query & text
        if not shared:
            return 0.0
        idf = self.idf
        q, t = sum(idf.get(f, 0.0) for f in query), sum(idf.get(f, 0.0) for f in text)
        return 0.0 if q <= 0 or t <= 0 else sum(idf.get(f, 0.0) for f in shared) / math.sqrt(q * t)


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
