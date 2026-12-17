"""The full fact-checking pipeline: retrieve -> (re-rank) -> verify -> aggregate.

``verify_many`` is the shared core: given a ranking of documents for each claim, it builds the
evidence units, scores them with the NLI model in one batched call, and aggregates. It is used
by the evaluation scripts (with rankings read from the phase 3 run files) and by
``FactChecker``, which also does the retrieval and is used by the Gradio demo.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from src.preprocessing import LABELS
from src.verification import NEI, aggregate, build_units

Ranking = list[tuple[str, float]]


def confidence_of(label: int, claim_probs: np.ndarray) -> float:
    """Confidence shown to the user: P(label), or 1 - max(P(S), P(R)) for NOT_ENOUGH_INFO."""
    if label == NEI:
        return float(1.0 - max(claim_probs[0], claim_probs[1]))
    return float(claim_probs[label])


def score_units(nli: Any, claims: Sequence[str], units: Sequence[list[dict[str, Any]]]) -> list[np.ndarray]:
    """NLI probabilities of every unit of every claim, with ONE call to the model."""
    pairs = [(u["text"], claim) for claim, us in zip(claims, units) for u in us]
    probs = nli.predict_proba(pairs) if pairs else np.zeros((0, 3), dtype=np.float32)
    out, offset = [], 0
    for us in units:
        out.append(probs[offset: offset + len(us)])
        offset += len(us)
    return out


def decide(units: list[dict[str, Any]], probs: np.ndarray, rule: str, threshold: float,
           learned: Any = None) -> dict[str, Any]:
    """Aggregate the unit predictions of one claim into the final prediction dict."""
    if learned is not None:
        from src.verification import unit_features

        claim_probs = learned.predict_proba(unit_features(probs, units))[0]
        label = int(claim_probs.argmax())
        evidence_idx: list[int] = []
        if label != NEI and len(probs):
            # the units that agree most with the label (same rule as in ``aggregate``)
            order = np.argsort(-probs[:, label], kind="stable")
            evidence_idx = [int(i) for i in order if probs[i].argmax() == label][:3] or [int(order[0])]
    else:
        label, claim_probs, evidence_idx = aggregate(probs, rule, threshold)
    evidence = [{**units[i], "probs": [round(float(x), 4) for x in probs[i]]} for i in evidence_idx]
    return {"label": LABELS[label], "confidence": round(confidence_of(label, claim_probs), 4),
            "probs": [round(float(x), 4) for x in claim_probs], "evidence": evidence}


def verify_many(
    claims: Sequence[str],
    rankings: Sequence[Ranking],
    corpus_by_id: dict[str, dict[str, Any]],
    nli: Any,
    k: int = 5,
    unit: str = "sentence",
    max_sentences: int | None = 5,
    use_title: bool = False,
    rule: str = "max",
    threshold: float = 0.5,
    learned: Any = None,
) -> list[dict[str, Any]]:
    """Predictions for several claims (see ``decide``); also returns the units and their probs."""
    units = [build_units(c, r, corpus_by_id, k, unit, max_sentences, use_title)
             for c, r in zip(claims, rankings)]
    probs = score_units(nli, claims, units)
    results = []
    for us, p in zip(units, probs):
        result = decide(us, p, rule, threshold, learned)
        result["units"], result["unit_probs"] = us, p
        results.append(result)
    return results


class FactChecker:
    """End-to-end checker for one corpus, used by the demo.

    Args:
        corpus: passages in the shared format.
        nli: verifier (``NLIModel`` or ``CachedNLI``).
        retriever: object with ``search(text, k)`` (BM25 by default in the demo).
        reranker: optional ``src.rerank.Reranker``.
        depth: candidates given to the re-ranker.
        other arguments: see ``verify_many``.
    """

    def __init__(self, corpus: Sequence[dict[str, Any]], nli: Any, retriever: Any,
                 reranker: Any = None, depth: int = 50, k: int = 5, unit: str = "sentence",
                 max_sentences: int | None = 5, use_title: bool = False, rule: str = "max",
                 threshold: float = 0.5) -> None:
        self.by_id = {p["doc_id"]: p for p in corpus}
        self.nli, self.retriever, self.reranker = nli, retriever, reranker
        self.depth, self.k, self.unit = depth, k, unit
        self.max_sentences, self.use_title = max_sentences, use_title
        self.rule, self.threshold = rule, threshold

    def check(self, claim: str) -> dict[str, Any]:
        """Prediction for one claim, with the retrieved documents and the timings (ms)."""
        claim = " ".join(claim.split())
        if not claim:
            raise ValueError("the claim is empty")
        start = time.perf_counter()
        ranking = self.retriever.search(claim, k=self.depth if self.reranker else self.k)
        if self.reranker is not None:
            ranking = self.reranker.rerank(claim, ranking)
        retrieval_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        result = verify_many([claim], [ranking], self.by_id, self.nli, self.k, self.unit,
                             self.max_sentences, self.use_title, self.rule, self.threshold)[0]
        result["retrieved"] = [{"doc_id": d, "score": round(float(s), 4),
                                "title": self.by_id[d].get("title", "")} for d, s in ranking[: self.k]]
        result["timing_ms"] = {"retrieval": round(retrieval_ms, 1),
                               "verification": round((time.perf_counter() - start) * 1000, 1)}
        return result
