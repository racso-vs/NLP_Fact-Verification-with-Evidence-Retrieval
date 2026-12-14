"""Hybrid retrieval: combine the rankings of two retrievers (BM25 and dense).

Two standard ways are implemented:
  * weighted score fusion: scores are min-max normalised per query, then
    ``alpha * dense + (1 - alpha) * sparse``; ``alpha`` is tuned on the validation split.
  * reciprocal rank fusion (RRF, Cormack et al. 2009): ``sum 1 / (k + rank)``; it only uses
    the ranks, so it needs no normalisation and no tuning.
"""
from __future__ import annotations

from typing import Sequence

Ranking = list[tuple[str, float]]


def minmax(ranking: Ranking) -> dict[str, float]:
    """Scores scaled to [0, 1] inside one ranking (all 1.0 if every score is the same)."""
    if not ranking:
        return {}
    scores = [s for _, s in ranking]
    low, high = min(scores), max(scores)
    if high == low:
        return {d: 1.0 for d, _ in ranking}
    return {d: (s - low) / (high - low) for d, s in ranking}


def _sorted(scores: dict[str, float], order: list[str], k: int | None) -> Ranking:
    # Ties are broken by first appearance in ``order`` so the result is deterministic.
    position = {d: i for i, d in enumerate(order)}
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], position[kv[0]]))
    return ranked[:k] if k else ranked


def weighted_fusion(sparse: Ranking, dense: Ranking, alpha: float, k: int | None = None) -> Ranking:
    """``alpha * dense + (1 - alpha) * sparse`` on min-max normalised scores.

    A document missing from one ranking gets 0 for that retriever (it was below its
    candidate list, so we treat it as the worst score).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    s, d = minmax(sparse), minmax(dense)
    order = [doc for doc, _ in dense] + [doc for doc, _ in sparse]
    fused = {doc: alpha * d.get(doc, 0.0) + (1 - alpha) * s.get(doc, 0.0) for doc in order}
    return _sorted(fused, order, k)


def rrf_fusion(rankings: Sequence[Ranking], k_rrf: int = 60, k: int | None = None) -> Ranking:
    """Reciprocal rank fusion of any number of rankings."""
    fused: dict[str, float] = {}
    order: list[str] = []
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, start=1):
            if doc not in fused:
                fused[doc] = 0.0
                order.append(doc)
            fused[doc] += 1.0 / (k_rrf + rank)
    return _sorted(fused, order, k)
