"""Lexical text similarity, with the standard library only.

Syntropy compares short texts — a new task with the tasks people judged before — to pick worked examples and to
drop near-duplicates. Embeddings would carry meaning better; these functions only have to be deterministic,
offline, and good enough to find "the same kind of request" in English and Russian. They are crude on purpose,
and the README says so.
"""
from __future__ import annotations

import difflib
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
    """The text's words cut to ``STEM`` letters, so that "reports" meets "report" and "Ромашку" meets
    "Ромашка"; a light stemmer would do better for one language and worse for the other."""
    return {w[:STEM] for w in words(text)}


def similarity(a: str, b: str) -> float:
    """How much two texts share, in [0, 1]: |A∩B| / sqrt(|A|·|B|) over their features."""
    fa, fb = features(a), features(b)
    if not fa or not fb:
        return 0.0
    return len(fa & fb) / math.sqrt(len(fa) * len(fb))


def normalized(text: str) -> str:
    """Lower-case words joined by single spaces: case, punctuation and spacing stop mattering."""
    return " ".join(_WORD.findall((text or "").lower().replace("ё", "е")))


def near_identical(a: str, b: str, threshold: float) -> bool:
    """True when two texts are the same request up to small edits (a typo, a word order, punctuation).

    Character-level, so "a greeting for Acme" and "a greeting for Globex" stay apart: they share a template, not
    a request. The cheap upper bounds are checked first; ``ratio`` is quadratic."""
    na, nb = normalized(a), normalized(b)
    if na == nb:
        return True
    m = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    return m.real_quick_ratio() >= threshold and m.quick_ratio() >= threshold and m.ratio() >= threshold
