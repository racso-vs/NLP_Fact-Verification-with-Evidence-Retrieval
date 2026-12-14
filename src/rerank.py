"""Cross-encoder re-ranking of the first-stage candidates.

A cross-encoder reads the claim and the passage together, so it is more accurate than a
bi-encoder, but it must run once per (claim, passage) pair. That is why it only re-orders
the ``top_n`` candidates of a first-stage retriever.
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np

from src.retrieval import passage_text

Ranking = list[tuple[str, float]]


class PairScorer(Protocol):
    """Anything that gives one relevance score per (query, passage) pair."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


class CrossEncoderScorer:
    """Wrapper around ``sentence_transformers.CrossEncoder``."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32,
                 max_length: int = 512) -> None:
        from sentence_transformers import CrossEncoder  # heavy import, only if used

        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        self.batch_size = batch_size
        self.model_name = model_name

    def predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        scores = self.model.predict(list(pairs), batch_size=self.batch_size,
                                    show_progress_bar=False, convert_to_numpy=True)
        scores = np.asarray(scores, dtype=np.float32)
        # A model with several outputs (e.g. an NLI cross-encoder) is not a relevance model.
        if scores.ndim != 1:
            raise ValueError(f"{self.model_name} gives {scores.shape[-1]} scores per pair, "
                             "a re-ranker must give one")
        return scores


class Reranker:
    """Re-orders the first ``top_n`` candidates with a pair scorer.

    The candidates after ``top_n`` are kept in their first-stage order, below the re-ranked
    ones, so the ranking keeps the same length (Recall@50 is still defined).
    """

    def __init__(self, scorer: PairScorer, corpus_by_id: dict[str, dict[str, Any]],
                 top_n: int = 50, use_title: bool = True) -> None:
        self.scorer = scorer
        self.corpus_by_id = corpus_by_id
        self.top_n = top_n
        self.use_title = use_title

    def rerank_many(self, queries: Sequence[str], candidates: Sequence[Ranking]) -> list[Ranking]:
        """Re-rank the candidates of several queries with one batched call of the scorer."""
        pairs: list[tuple[str, str]] = []
        for query, cands in zip(queries, candidates):
            for doc_id, _ in cands[: self.top_n]:
                pairs.append((query, passage_text(self.corpus_by_id[doc_id], self.use_title)))
        scores = self.scorer.predict(pairs) if pairs else np.zeros(0)

        results, offset = [], 0
        for cands in candidates:
            head, tail = list(cands[: self.top_n]), list(cands[self.top_n:])
            head_scores = scores[offset: offset + len(head)]
            offset += len(head)
            order = sorted(range(len(head)), key=lambda i: (-head_scores[i], i))
            reranked = [(head[i][0], float(head_scores[i])) for i in order]
            floor = (float(min(head_scores)) if len(head) else 0.0) - 1.0
            reranked += [(doc, float(floor - j)) for j, (doc, _) in enumerate(tail)]
            results.append(reranked)
        return results

    def rerank(self, query: str, candidates: Ranking) -> Ranking:
        return self.rerank_many([query], [candidates])[0]
