"""Retrieval and classification metrics, with intervals: a bare mean over a few hundred items is not a result.

Definitions follow the papers whose numbers they are compared with:

* ``recall_at_k`` — the share of a question's gold items found in the top k, averaged over questions
  (HippoRAG 2's passage recall@k);
* ``ndcg_at_k`` — binary-relevance NDCG with the ideal ranking of the gold set (ToolRet, BEIR);
* ``complete_at_k`` — 1 when *every* gold item is in the top k: what a multi-tool task needs (arXiv 2610.41905);
* ``rate`` — a proportion with its Wilson 95% interval.
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

from neuronium.stats import wilson


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def complete_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return 1.0 if gold and gold <= set(ranked[:k]) else 0.0


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal


def mean_ci(values: Sequence[float], *, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean with a percentile-bootstrap 95% interval (deterministic: a fixed seed)."""
    vals = list(values)
    if not vals:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean": round(sum(vals) / n, 4), "lo": round(means[int(0.025 * n_boot)], 4),
            "hi": round(means[int(0.975 * n_boot) - 1], 4), "n": n}


def paired_diff_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = 2000, seed: int = 0
                   ) -> dict[str, float]:
    """Mean of ``b - a`` over paired items with a bootstrap 95% interval: is b better than a on the same items?"""
    return mean_ci([y - x for x, y in zip(a, b)], n_boot=n_boot, seed=seed)


def rate(hits: int, n: int) -> dict[str, float]:
    lo, hi = wilson(hits, n) if n else (float("nan"), float("nan"))
    return {"rate": round(hits / n, 4) if n else float("nan"), "lo": round(lo, 4), "hi": round(hi, 4),
            "hits": hits, "n": n}


def f1(pred: Iterable[str], gold: Iterable[str]) -> dict[str, float]:
    """Set precision, recall and F1 (TaskBench's node and edge F1 are this, over names and name pairs)."""
    p, g = set(pred), set(gold)
    tp = len(p & g)
    prec = tp / len(p) if p else (1.0 if not g else 0.0)
    rec = tp / len(g) if g else (1.0 if not p else 0.0)
    return {"p": prec, "r": rec, "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0}


def normalize_answer(text: str) -> str:
    """SQuAD's answer normalization: lower case, no punctuation, no articles, single spaces."""
    import re
    import string

    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_scores(prediction: str, answers: Sequence[str]) -> dict[str, float]:
    """Exact match and token F1 of a prediction against any of the gold answers (the best one counts)."""
    from collections import Counter

    pred = normalize_answer(prediction)
    best_em, best_f1 = 0.0, 0.0
    for ans in answers:
        gold = normalize_answer(ans)
        best_em = max(best_em, float(pred == gold))
        pt, gt = pred.split(), gold.split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if same:
            prec, rec = same / len(pt), same / len(gt)
            best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
    return {"em": best_em, "f1": best_f1}
