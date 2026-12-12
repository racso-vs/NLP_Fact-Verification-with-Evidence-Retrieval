"""Evaluation metrics.

For now only retrieval metrics (phase 2). Verification metrics (accuracy, macro-F1) and the
paired tests come later in this file, so that every part of the project uses the same code.
"""
from __future__ import annotations

import random
from typing import Any, Sequence

DEFAULT_KS = (1, 5, 10, 20, 50)


def gold_doc_ids(claim: dict[str, Any]) -> set[str]:
    """The documents that contain gold evidence for a claim (empty for NOT_ENOUGH_INFO)."""
    return {ref["doc_id"] for ref in claim["evidence"]}


def reciprocal_rank(ranked: Sequence[str], gold: set[str]) -> float:
    """1 / rank of the first gold document in the ranking, 0 if none is retrieved."""
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean of ``values``."""
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    low = means[int(alpha / 2 * n_resamples)]
    high = means[min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)]
    return low, high


def retrieval_metrics(
    rankings: Sequence[Sequence[str]],
    golds: Sequence[set[str]],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """Average retrieval metrics over claims.

    Args:
        rankings: for each claim, the retrieved doc ids, best first.
        golds: for each claim, its gold doc ids (claims without gold must be left out).
        ks: cut-offs for the @k metrics.

    Returns:
        ``precision@k``: share of the top k that is gold.
        ``recall@k``: share of the gold documents found in the top k.
        ``hit@k``: share of claims with at least one gold document in the top k (what
        matters for the verifier, which needs at least one good passage).
        ``mrr``: mean reciprocal rank of the first gold document (0 when it is not in the
        ranking), with its 95% bootstrap interval ``mrr_ci95``.
        ``n_evaluated``: number of claims.
    """
    if len(rankings) != len(golds):
        raise ValueError("rankings and golds must have the same length")
    if any(not g for g in golds):
        raise ValueError("every evaluated claim needs at least one gold document")
    n = len(rankings)
    metrics: dict[str, Any] = {"n_evaluated": n}
    if n == 0:
        return metrics

    for k in ks:
        found = [len(set(r[:k]) & g) for r, g in zip(rankings, golds)]
        metrics[f"precision@{k}"] = sum(f / k for f in found) / n
        metrics[f"recall@{k}"] = sum(f / len(g) for f, g in zip(found, golds)) / n
        metrics[f"hit@{k}"] = sum(f > 0 for f in found) / n

    rr = [reciprocal_rank(r, g) for r, g in zip(rankings, golds)]
    metrics["mrr"] = sum(rr) / n
    metrics["mrr_ci95"] = [round(x, 4) for x in bootstrap_ci(rr)]
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
