"""Unit tests for BM25 retrieval and the retrieval metrics."""
from __future__ import annotations

import pytest

from src.evaluation import bootstrap_ci, gold_doc_ids, reciprocal_rank, retrieval_metrics
from src.retrieval import BM25Retriever, passage_text, tokenize

CORPUS = [
    {"doc_id": "a", "title": "Polar bears", "sentences": ["Polar bears live on sea ice."]},
    {"doc_id": "b", "title": "Coral reefs", "sentences": ["Warm water bleaches coral reefs."]},
    {"doc_id": "c", "title": "Sea level", "sentences": ["Sea level rise is caused by melting ice."]},
    {"doc_id": "d", "title": "Empty", "sentences": []},
]


def test_tokenize() -> None:
    assert tokenize("The IL-6 level does NOT increase.") == ["il", "6", "level", "does", "not",
                                                           "increase"]
    assert tokenize("The cat", remove_stopwords=False) == ["the", "cat"]


def test_passage_text() -> None:
    assert passage_text(CORPUS[0]) == "Polar bears Polar bears live on sea ice."
    assert passage_text(CORPUS[0], use_title=False) == "Polar bears live on sea ice."


def test_bm25_ranks_the_matching_document_first() -> None:
    retriever = BM25Retriever(CORPUS)
    assert retriever.search("Are coral reefs bleaching?", k=1)[0][0] == "b"
    assert retriever.search("melting ice and sea level rise", k=1)[0][0] == "c"
    hits = retriever.search("polar bears", k=10)
    assert len(hits) == 4  # k larger than the corpus
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_bm25_is_deterministic_on_ties() -> None:
    retriever = BM25Retriever(CORPUS)
    # no word of the query is in the corpus: all scores are 0, so corpus order is kept
    assert [d for d, _ in retriever.search("unrelated query", k=4)] == ["a", "b", "c", "d"]


def test_bm25_rejects_an_empty_corpus() -> None:
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_gold_doc_ids() -> None:
    claim = {"evidence": [{"doc_id": "1", "sent_ids": [0]}, {"doc_id": "2", "sent_ids": [3]}]}
    assert gold_doc_ids(claim) == {"1", "2"}
    assert gold_doc_ids({"evidence": []}) == set()


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["x", "y", "g"], {"g"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"g"}) == 0.0


def test_retrieval_metrics_by_hand() -> None:
    rankings = [["g1", "x", "g2"], ["x", "y", "z"]]
    golds = [{"g1", "g2"}, {"g3"}]
    m = retrieval_metrics(rankings, golds, ks=[1, 3])
    assert m["n_evaluated"] == 2
    assert m["precision@1"] == 0.5          # (1/1 + 0) / 2
    assert m["precision@3"] == pytest.approx(round((2 / 3) / 2, 4))
    assert m["recall@1"] == 0.25            # (1/2 + 0) / 2
    assert m["recall@3"] == 0.5             # (2/2 + 0) / 2
    assert m["hit@3"] == 0.5
    assert m["mrr"] == 0.5                  # (1 + 0) / 2
    low, high = m["mrr_ci95"]
    assert 0.0 <= low <= m["mrr"] <= high <= 1.0


def test_retrieval_metrics_checks_its_input() -> None:
    with pytest.raises(ValueError):
        retrieval_metrics([["a"]], [])
    with pytest.raises(ValueError):
        retrieval_metrics([["a"]], [set()])  # a claim without gold cannot be evaluated


def test_bootstrap_ci_is_deterministic() -> None:
    values = [0.0, 1.0] * 50
    assert bootstrap_ci(values) == bootstrap_ci(values)
    low, high = bootstrap_ci(values)
    assert low < 0.5 < high
