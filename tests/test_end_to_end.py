"""Tests for phases 5-6: the pipeline, the end-to-end runner and the ablations."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline import FactChecker, verify_many
from src.retrieval import BM25Retriever
from tests.conftest import TINY_CORPUS
from tests.test_advanced_retrieval import BagOfWordsEncoder, OverlapScorer
from tests.test_verification import FakeNLI

BY_ID = {p["doc_id"]: p for p in TINY_CORPUS}


def test_verify_many_and_fact_checker() -> None:
    retriever = BM25Retriever(TINY_CORPUS)
    claims = ["Polar bears live on sea ice.", "Coral reefs do not bleach in warm water.",
              "Coffee grows on the moon."]
    rankings = [retriever.search(c, 3) for c in claims]
    preds = verify_many(claims, rankings, BY_ID, FakeNLI(), k=2, threshold=0.5)
    assert [p["label"] for p in preds] == ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    assert preds[0]["evidence"][0]["doc_id"] == "a" and preds[2]["evidence"] == []
    assert 0.0 <= preds[2]["confidence"] <= 1.0

    checker = FactChecker(TINY_CORPUS, FakeNLI(), retriever, k=2)
    result = checker.check("  Polar bears   live on sea ice. ")
    assert result["label"] == "SUPPORTS"
    assert set(result["timing_ms"]) == {"retrieval", "verification"}
    assert result["retrieved"][0]["doc_id"] == "a"
    with pytest.raises(ValueError):
        checker.check("   ")


@pytest.fixture
def e2e_setup(processed_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Phase 3 run files for the tiny dataset, and an end-to-end config."""
    import src.ablations as ab
    import src.end_to_end as e2e
    import src.retrieval_experiments as rx

    for module in (rx, e2e, ab):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    rx.run({"datasets": ["tiny"], "splits": ["val", "test"], "output_dir": "results/retrieval",
            "systems": ["bm25", "dense", "rerank"], "ks": [1, 2], "depth": 4, "device": "cpu",
            "bm25": {"k1": 0.9, "b": 0.4}, "dense": {"model": "fake"},
            "rerank": {"model": "fake", "first_stage": "bm25", "top_n": 3}},
           encoder_factory=lambda c, d: BagOfWordsEncoder(),
           scorer_factory=lambda c, d: OverlapScorer(), processed_dir=processed_dir)
    config = {
        "seed": 42, "device": "cpu", "datasets": ["tiny"], "splits": ["val", "test"],
        "output_dir": "results/end_to_end", "retrieval_runs": "results/retrieval/runs",
        "nli_cache": "results/cache/nli", "bootstrap": 50,
        "models": {"zero_shot": "fake/zero-shot", "finetuned": "models/checkpoints/missing"},
        "defaults": {"model": "zero_shot", "retrieval": "rerank", "k": 2, "unit": "sentence",
                     "max_sentences": 5, "use_title": False, "aggregation": "max",
                     "threshold": "tune"},
        "systems": [{"name": "majority", "type": "majority"},
                    {"name": "claim_only", "type": "claim_only"},
                    {"name": "zs_bm25", "retrieval": "bm25"},
                    {"name": "zs_rerank"},
                    {"name": "zs_learned", "aggregation": "learned"},
                    {"name": "zs_oracle", "evidence": "oracle", "threshold": 0.5},
                    {"name": "ft", "model": "finetuned"}],
        "compare": [["zs_rerank", "zs_bm25"], ["zs_rerank", "majority"]],
    }
    calls = []

    def factory(path, cfg, device):  # type: ignore[no-untyped-def]
        calls.append(path)
        return FakeNLI()

    return {"config": config, "processed_dir": processed_dir, "root": tmp_path,
            "factory": factory, "calls": calls, "e2e": e2e, "ab": ab}


def test_end_to_end_runner(e2e_setup: dict) -> None:
    e2e, config, root = e2e_setup["e2e"], e2e_setup["config"], e2e_setup["root"]
    metrics = e2e.run(config, e2e_setup["processed_dir"], e2e_setup["factory"])

    test = metrics["tiny_test"]
    assert "ft" not in test  # missing checkpoint: skipped, not a crash
    assert set(test) == {"majority", "claim_only", "zs_bm25", "zs_rerank", "zs_learned", "zs_oracle"}
    assert test["zs_oracle"]["accuracy"] == 1.0  # the fake NLI is right with gold evidence
    assert "fever_score" in test["zs_rerank"] and "fever_score" not in test["majority"]
    assert e2e_setup["calls"] == ["fake/zero-shot"]  # the model is loaded once

    out = root / "results" / "end_to_end"
    rows = [json.loads(l) for l in (out / "predictions" / "zs_rerank" / "tiny_test.jsonl").open()]
    assert [r["id"] for r in rows] == ["s-1", "s-2", "s-3"]
    assert {"label", "gold_label", "evidence", "units", "correct", "confidence"} <= set(rows[0])
    sig = json.loads((out / "significance.json").read_text())
    assert "tiny_test: zs_rerank vs zs_bm25" in sig
    tuning = json.loads((out / "tuning.json").read_text())
    assert "threshold" in tuning["tiny/zs_rerank"]
    assert "| tiny | test | zs_rerank |" in (out / "summary.md").read_text()

    # second run: every NLI probability comes from the cache
    e2e.run(config, e2e_setup["processed_dir"], e2e_setup["factory"])
    cache = root / "results" / "cache" / "nli" / "fake__zero-shot.jsonl"
    n_lines = len(cache.read_text().splitlines())
    e2e.run(config, e2e_setup["processed_dir"], e2e_setup["factory"])
    assert len(cache.read_text().splitlines()) == n_lines


def test_ablations(e2e_setup: dict) -> None:
    ab, root = e2e_setup["ab"], e2e_setup["root"]
    systems, by_axis = ab.make_systems({"k": 2, "aggregation": "max"},
                                       {"k": [1, 2], "aggregation": ["max", "vote"]})
    assert [s["name"] for s in systems] == ["base", "k=1", "aggregation=vote"]
    assert by_axis["k"] == [(1, "k=1"), (2, "base")]

    config = {"base_config": e2e_setup["config"], "output_dir": "results/ablations",
              "base": {"model": "finetuned", "fallback_model": "zero_shot", "retrieval": "rerank",
                       "k": 2, "unit": "sentence", "max_sentences": 5, "use_title": False,
                       "aggregation": "max", "threshold": "tune", "evidence": "retrieved"},
              "axes": {"retrieval": ["bm25", "dense", "rerank"], "k": [1, 2],
                       "aggregation": ["max", "mean", "vote", "learned"],
                       "unit": ["sentence", "passage"], "evidence": ["retrieved", "oracle"]}}
    table = ab.run(config, e2e_setup["processed_dir"], e2e_setup["factory"])
    assert set(table["tiny"]) == {"retrieval", "k", "aggregation", "unit", "evidence"}
    assert table["tiny"]["evidence"]["oracle"]["test_macro_f1"] == 1.0
    md = (root / "results" / "ablations" / "ablations.md").read_text()
    assert "| tiny | k | 2 (base) |" in md


def test_cache_is_dropped_after_a_new_training(e2e_setup: dict) -> None:
    import os

    e2e, config, root = e2e_setup["e2e"], e2e_setup["config"], e2e_setup["root"]
    checkpoint = root / "models" / "checkpoints" / "mine"
    checkpoint.mkdir(parents=True)
    weights = checkpoint / "model.safetensors"
    weights.write_text("v1")
    config["models"]["finetuned"] = "models/checkpoints/mine"
    pair = [("Polar bears live on sea ice.", "Polar bears live on ice.")]

    def new_runner():  # type: ignore[no-untyped-def]
        return e2e.Runner(config, e2e_setup["processed_dir"], e2e_setup["factory"]).nli("finetuned")

    os.utime(weights, (1, 1))
    first = new_runner()
    first.predict_proba(pair)
    again = new_runner()
    again.predict_proba(pair)
    assert again.n_computed == 0
    os.utime(weights, (4e9, 4e9))  # trained again, after the cache was written
    retrained = new_runner()
    retrained.predict_proba(pair)
    assert retrained.n_computed == 1
