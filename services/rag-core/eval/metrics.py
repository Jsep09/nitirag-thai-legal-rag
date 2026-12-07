"""Pure retrieval and citation metrics. `retrieved` is ranked; `gold` is a set of ids."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence


def _topk(retrieved: Sequence[str], k: int) -> list[str]:
    return list(retrieved[:k])


def hit_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    g = set(gold)
    return 1.0 if any(r in g for r in _topk(retrieved, k)) else 0.0


def recall_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    g = set(gold)
    if not g:
        return 0.0
    return len(g & set(_topk(retrieved, k))) / len(g)


def precision_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    top = _topk(retrieved, k)
    if not top:
        return 0.0
    g = set(gold)
    return sum(1 for r in top if r in g) / len(top)


def mrr(retrieved: Sequence[str], gold: Collection[str]) -> float:
    g = set(gold)
    for i, r in enumerate(retrieved, start=1):
        if r in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Collection[str], k: int) -> float:
    """Binary-relevance nDCG; duplicates in `retrieved` only count once."""
    g = set(gold)
    if not g:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for i, r in enumerate(_topk(retrieved, k), start=1):
        if r in g and r not in seen:
            dcg += 1.0 / math.log2(i + 1)
        seen.add(r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g), k) + 1))
    return dcg / ideal


def citation_prf(cited: Collection[str], gold: Collection[str]) -> tuple[float, float, float]:
    """Citation (precision, recall, F1) of cited ids against gold ids."""
    c, g = set(cited), set(gold)
    tp = len(c & g)
    p = tp / len(c) if c else 0.0
    r = tp / len(g) if g else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def retrieval_metrics(
    retrieved: Sequence[str], gold: Collection[str], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    out: dict[str, float] = {"mrr": mrr(retrieved, gold)}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(retrieved, gold, k)
        out[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
        out[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)
    return out
