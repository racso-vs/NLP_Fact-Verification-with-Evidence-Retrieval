"""Evaluation metrics shared by every part of the project.

Retrieval: Precision@k, Recall@k, Hit@k, MRR. Verification: accuracy, macro-F1, per-class
scores, evidence F1 and FEVER score. Statistics: bootstrap intervals and the McNemar test.
"""
from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------------------
# Verification metrics (phases 4-5)
# ---------------------------------------------------------------------------------------
LABEL_NAMES = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def classification_metrics(gold: Sequence[str], pred: Sequence[str],
                           labels: Sequence[str] = LABEL_NAMES) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision / recall / F1 and the confusion matrix.

    ``confusion[g][p]`` counts the claims of gold label ``g`` predicted as ``p``.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must have the same length")
    n = len(gold)
    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        confusion[g][p] += 1
    per_class = {}
    for lab in labels:
        tp = confusion[lab][lab]
        n_pred = sum(confusion[g][lab] for g in labels)
        n_gold = sum(confusion[lab].values())
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        per_class[lab] = {"precision": round(precision, 4), "recall": round(recall, 4),
                          "f1": round(_f1(precision, recall), 4), "support": n_gold}
    accuracy = sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0
    macro_f1 = sum(c["f1"] for c in per_class.values()) / len(labels)
    return {"n": n, "accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
            "per_class": per_class, "confusion": confusion}


def bootstrap_metric_ci(gold: Sequence[str], pred: Sequence[str], metric: str = "macro_f1",
                        n_resamples: int = 1000, alpha: float = 0.05,
                        seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap interval of ``accuracy`` or ``macro_f1`` (claims resampled)."""
    n = len(gold)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(classification_metrics([gold[i] for i in idx], [pred[i] for i in idx])[metric])
    values.sort()
    return (round(values[int(alpha / 2 * n_resamples)], 4),
            round(values[min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)], 4))


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Exact McNemar test between two systems evaluated on the same claims.

    Only the discordant claims count: ``b`` = A right and B wrong, ``c`` = A wrong and B
    right. Under the null hypothesis (same error rate) b ~ Binomial(b + c, 0.5).
    Returns the counts and the two-sided p-value.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("both systems must be evaluated on the same claims")
    b = sum(bool(x) and not bool(y) for x, y in zip(correct_a, correct_b))
    c = sum(bool(y) and not bool(x) for x, y in zip(correct_a, correct_b))
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
        p_value = min(1.0, 2 * tail)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": round(p_value, 6)}


def evidence_metrics(golds: Sequence[set[str]], preds: Sequence[set[str]]) -> dict[str, float]:
    """Micro precision / recall / F1 of the predicted evidence documents.

    Computed on claims with gold evidence (SUPPORTS / REFUTES); a claim predicted
    NOT_ENOUGH_INFO has no predicted evidence, which lowers recall.
    """
    tp = sum(len(g & p) for g, p in zip(golds, preds))
    n_pred = sum(len(p) for p in preds)
    n_gold = sum(len(g) for g in golds)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    return {"evidence_precision": round(precision, 4), "evidence_recall": round(recall, 4),
            "evidence_f1": round(_f1(precision, recall), 4)}


def fever_score(gold_labels: Sequence[str], pred_labels: Sequence[str],
                golds: Sequence[set[str]], preds: Sequence[set[str]]) -> float:
    """Share of claims with the right label AND (for SUPPORTS / REFUTES) at least one gold
    evidence document among the predicted evidence (document-level FEVER score)."""
    ok = 0
    for gl, pl, g, p in zip(gold_labels, pred_labels, golds, preds):
        if gl == pl and (gl == "NOT_ENOUGH_INFO" or g & p):
            ok += 1
    return round(ok / len(gold_labels), 4) if gold_labels else 0.0
