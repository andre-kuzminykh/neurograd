"""Lexical text matching, with the standard library only.

The reference simulator decides whether a memory or a stated preference bears on a candidate by the words they
share. Embeddings or a model would understand far more; these functions only have to be deterministic, offline
and transparent, so that every verdict can be traced to the words that caused it.
"""
from __future__ import annotations

import math
import re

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
    fa, fb = features(a), features(b)
    if not fa or not fb:
        return 0.0
    return len(fa & fb) / math.sqrt(len(fa) * len(fb))


def mentions(text: str, topic: str) -> bool:
    """Whether ``text`` speaks of ``topic``: at least half of the topic's words appear in it."""
    ft = features(topic)
    return bool(ft) and len(ft & features(text)) / len(ft) >= 0.5


_FIRST_PERSON_RU = frozenset(w.replace("ё", "е") for w in (
    "я меня мне мной мною мой моя моё мои моего моей моему моим моих моими мою "
    "мы нас нам нами наш наша наше наши нашего нашей нашему нашим наших нашими нашу").split())
_FIRST_PERSON_EN = frozenset("me my mine myself we our ours ourselves".split())


def first_person(text: str) -> list[str]:
    """The first-person words in ``text`` ("I", "my", "we", "я", "мне", "наш" …), in order, each once.

    A record about a persona is kept in the third person; this is how a first-person one is caught. "I" counts
    only as a capital letter and "us" only in lower case, so "US" (the country) is not a pronoun; Russian is
    compared without regard to case."""
    found: list[str] = []
    for token in _WORD.findall(text or ""):
        low = token.lower().replace("ё", "е")
        if (token == "I" or token == "us" or low in _FIRST_PERSON_EN or low in _FIRST_PERSON_RU) \
                and token not in found:
            found.append(token)
    return found


def clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
