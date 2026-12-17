"""Tests for phase 3: dense retrieval, fusion, re-ranking and the experiment runner."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.dense import DenseRetriever
from src.fusion import minmax, rrf_fusion, weighted_fusion
from src.rerank import Reranker
from tests.conftest import TINY_CORPUS


class BagOfWordsEncoder:
    """A fake encoder: one dimension per word of a small vocabulary."""

    vocab = "polar bears ice coral reefs warm water sea level melting co2 human".split()

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts):  # type: ignore[no-untyped-def]
        self.calls += 1
        rows = [[float(w in t.lower()) for w in self.vocab] for t in texts]
        return np.array(rows, dtype=np.float32) + 1e-3


class OverlapScorer:
    """A fake cross-encoder: number of shared words."""

    def predict(self, pairs):  # type: ignore[no-untyped-def]
        return np.array([len(set(q.lower().split()) & set(p.lower().split())) for q, p in pairs],
                        dtype=np.float32)


def test_dense_retriever_finds_the_right_passage(tmp_path: Path) -> None:
    encoder = BagOfWordsEncoder()
    cache = tmp_path / "emb.npy"
    dense = DenseRetriever(TINY_CORPUS, encoder, cache_path=cache)
    assert dense.search("coral reefs and warm water", k=1)[0][0] == "b"
    hits = dense.search_many(["polar bears", "co2 from human activity"], k=2)
    assert [h[0][0] for h in hits] == ["a", "d"]
    assert len(hits[0]) == 2
    assert cache.exists()

    # second time, the passage embeddings come from the cache (only the query is encoded)
    encoder2 = BagOfWordsEncoder()
    DenseRetriever(TINY_CORPUS, encoder2, cache_path=cache).search("ice", k=1)
    assert encoder2.calls == 1


def test_dense_retriever_rejects_empty_corpus() -> None:
    with pytest.raises(ValueError):
        DenseRetriever([], BagOfWordsEncoder())


def test_minmax() -> None:
    assert minmax([("a", 2.0), ("b", 4.0), ("c", 3.0)]) == {"a": 0.0, "b": 1.0, "c": 0.5}
    assert minmax([("a", 1.0), ("b", 1.0)]) == {"a": 1.0, "b": 1.0}
    assert minmax([]) == {}


def test_weighted_fusion() -> None:
    sparse = [("a", 10.0), ("b", 5.0), ("c", 0.0)]
    dense = [("c", 0.9), ("b", 0.8), ("d", 0.1)]
    assert [d for d, _ in weighted_fusion(sparse, dense, alpha=0.0)][0] == "a"
    assert [d for d, _ in weighted_fusion(sparse, dense, alpha=1.0)][0] == "c"
    fused = weighted_fusion(sparse, dense, alpha=0.5)
    assert fused[0][0] == "b"  # good in both rankings
    assert {d for d, _ in fused} == {"a", "b", "c", "d"}
    assert len(weighted_fusion(sparse, dense, alpha=0.5, k=2)) == 2
    with pytest.raises(ValueError):
        weighted_fusion(sparse, dense, alpha=1.5)


def test_rrf_fusion() -> None:
    fused = rrf_fusion([[("a", 9), ("b", 8)], [("b", 0.9), ("c", 0.1)]], k_rrf=60)
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert [d for d, _ in fused] == ["b", "a", "c"]


def test_reranker_reorders_only_the_top_n() -> None:
    by_id = {p["doc_id"]: p for p in TINY_CORPUS}
    reranker = Reranker(OverlapScorer(), by_id, top_n=2, use_title=False)
    candidates = [("a", 3.0), ("b", 2.0), ("c", 1.0), ("d", 0.5)]
    result = reranker.rerank("coral reefs bleach in warm water", candidates)
    assert [d for d, _ in result] == ["b", "a", "c", "d"]
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)
    many = reranker.rerank_many(["polar bears", "sea level"], [candidates, candidates[::-1]])
    assert len(many) == 2 and all(len(r) == 4 for r in many)


def test_retrieval_experiments_end_to_end(processed_dir: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    import src.retrieval_experiments as rx

    monkeypatch.setattr(rx, "ROOT", tmp_path)
    config = {
        "seed": 42, "device": "cpu", "datasets": ["tiny"], "splits": ["val", "test"],
        "output_dir": "out", "systems": list(rx.SYSTEMS), "use_title": True,
        "ks": [1, 2], "depth": 4, "bm25": {"k1": 0.9, "b": 0.4},
        "dense": {"model": "fake"}, "hybrid": {"alphas": [0.0, 0.5, 1.0], "rrf_k": 60},
        "rerank": {"model": "fake", "first_stage": "hybrid_rrf", "top_n": 3},
    }
    metrics = rx.run(config, encoder_factory=lambda c, d: BagOfWordsEncoder(),
                     scorer_factory=lambda c, d: OverlapScorer(), processed_dir=processed_dir)

    assert set(metrics) == {"tiny_val", "tiny_test"}
    assert set(metrics["tiny_test"]) == set(rx.SYSTEMS)
    assert metrics["tiny_test"]["bm25"]["n_evaluated"] == 2  # NEI claims are not evaluated
    out = tmp_path / "out"
    assert json.loads((out / "alpha_tiny.json").read_text())["best_alpha"] in (0.0, 0.5, 1.0)
    run = rx.load_run(out / "runs" / "rerank" / "tiny_test.jsonl")
    assert set(run) == {"s-1", "s-2", "s-3"} and all(len(r) == 4 for r in run.values())
    assert "| tiny | test | rerank |" in (out / "summary.md").read_text()


def test_real_wrappers_with_tiny_models(tiny_models: dict[str, str]) -> None:
    from src.dense import SentenceTransformerEncoder
    from src.rerank import CrossEncoderScorer

    encoder = SentenceTransformerEncoder(tiny_models["encoder"], device="cpu", max_seq_length=32)
    emb = encoder.encode(["polar bears", "sea ice melting"])
    assert emb.shape == (2, 16)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    assert DenseRetriever(TINY_CORPUS, encoder).search("polar bears", k=2)[0][0] in "abcd"

    scorer = CrossEncoderScorer(tiny_models["cross_encoder"], device="cpu", max_length=32)
    assert scorer.predict([("polar bears", "sea ice"), ("co2", "human activity")]).shape == (2,)
    with pytest.raises(ValueError):  # an NLI model has 3 outputs, it is not a re-ranker
        CrossEncoderScorer(tiny_models["nli"], device="cpu").predict([("a", "b")])
