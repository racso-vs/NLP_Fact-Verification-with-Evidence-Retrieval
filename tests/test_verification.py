"""Tests for phase 4: label mapping, evidence units, cache, aggregation, baselines, training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.baselines import ClaimOnlyBaseline, MajorityBaseline
from src.evaluation import (bootstrap_metric_ci, classification_metrics, evidence_metrics,
                            fever_score, mcnemar_test)
from src.verification import (NEI, REFUTES, SUPPORTS, CachedNLI, LearnedAggregator, aggregate,
                              build_units, label_order, oracle_ranking, select_sentences,
                              tune_threshold, unit_features)
from tests.conftest import TINY_CLAIMS, TINY_CORPUS

BY_ID = {p["doc_id"]: p for p in TINY_CORPUS}


class FakeNLI:
    """SUPPORTS if the premise contains every word of the claim, REFUTES if the claim has
    "not" and the other words are there, NOT_ENOUGH_INFO otherwise."""

    name = "fake-nli"

    def __init__(self) -> None:
        self.n_pairs = 0

    def predict_proba(self, pairs):  # type: ignore[no-untyped-def]
        self.n_pairs += len(pairs)
        out = []
        for premise, claim in pairs:
            words = {w.strip(".").lower() for w in claim.split()} - {"does", "do", "not", "the"}
            prem = premise.lower()
            hit = sum(w in prem for w in words) / max(len(words), 1)
            if hit > 0.6:
                out.append([0.05, 0.9, 0.05] if " not " in f" {claim.lower()} " else [0.9, 0.05, 0.05])
            else:
                out.append([0.1, 0.1, 0.8])
        return np.array(out, dtype=np.float32)


def test_label_order() -> None:
    assert label_order({0: "entailment", 1: "neutral", 2: "contradiction"}) == [0, 2, 1]
    assert label_order({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}) == [2, 0, 1]
    assert label_order({0: "SUPPORTS", 1: "REFUTES", 2: "NOT_ENOUGH_INFO"}) == [0, 1, 2]
    with pytest.raises(ValueError):
        label_order({0: "entailment", 1: "not_entailment"})


def test_select_sentences_keeps_text_order() -> None:
    sents = ["Cats sleep.", "Polar bears live on ice.", "Sea ice melts.", "Dogs bark."]
    assert select_sentences("polar bears on sea ice", sents, 2) == [1, 2]
    assert select_sentences("anything", sents, None) == [0, 1, 2, 3]


def test_build_units() -> None:
    ranking = [("a", 3.0), ("c", 2.0), ("b", 1.0)]
    units = build_units("polar bears", ranking, BY_ID, k=2, unit="sentence", max_sentences=5)
    assert [(u["doc_id"], u["sent_ids"]) for u in units] == [("a", [0]), ("a", [1]), ("c", [0])]
    assert units[0]["rank"] == 1 and units[2]["rank"] == 2
    passages = build_units("x", ranking, BY_ID, k=1, unit="passage", use_title=True)
    assert passages[0]["text"].startswith("Polar bears. Polar bears live")
    with pytest.raises(ValueError):
        build_units("x", ranking, BY_ID, unit="word")


def test_oracle_ranking() -> None:
    claim = {"evidence": [{"doc_id": "c", "sent_ids": [0]}]}
    assert [d for d, _ in oracle_ranking(claim, [("a", 2), ("c", 1)])] == ["c", "a"]
    assert oracle_ranking({"evidence": []}, [("a", 2)]) == [("a", 2)]


def test_cached_nli(tmp_path: Path) -> None:
    fake = FakeNLI()
    path = tmp_path / "cache.jsonl"
    nli = CachedNLI(fake, path)
    pairs = [("Polar bears live on sea ice.", "Polar bears live on sea ice."),
             ("Coral reefs bleach.", "Polar bears live on sea ice."),
             ("Polar bears live on sea ice.", "Polar bears live on sea ice.")]  # duplicate
    first = nli.predict_proba(pairs)
    assert first.shape == (3, 3) and fake.n_pairs == 2
    assert np.allclose(first[0], first[2])
    again = CachedNLI(FakeNLI(), path)  # reloaded from disk: nothing computed
    assert np.allclose(again.predict_proba(pairs), first) and again.n_computed == 0
    assert nli.predict_proba([]).shape == (0, 3)


def test_aggregate_rules() -> None:
    probs = np.array([[0.1, 0.1, 0.8], [0.7, 0.2, 0.1], [0.2, 0.6, 0.2]])
    label, claim_probs, ev = aggregate(probs, "max", threshold=0.5)
    assert label == SUPPORTS and ev[0] == 1 and np.allclose(claim_probs, probs[1])
    assert aggregate(probs, "max", threshold=0.75)[0] == NEI
    assert aggregate(probs, "mean", threshold=0.3)[0] == SUPPORTS     # mean S = 0.333
    assert aggregate(probs, "mean", threshold=0.5)[0] == NEI
    label, _, ev = aggregate(probs, "vote", threshold=0.5)            # 1 S vote, 1 R vote
    assert label == SUPPORTS                                          # tie -> larger total
    assert aggregate(np.array([[0.1, 0.8, 0.1]] * 2 + [[0.8, 0.1, 0.1]]), "vote", 0.5)[0] == REFUTES
    assert aggregate(np.zeros((0, 3)), "max")[0] == NEI
    with pytest.raises(ValueError):
        aggregate(probs, "median")


def test_tune_threshold_and_learned_aggregator() -> None:
    unit_probs = [np.array([[0.9, 0.05, 0.05]]), np.array([[0.05, 0.9, 0.05]]),
                  np.array([[0.55, 0.1, 0.35]]), np.array([[0.1, 0.1, 0.8]])]
    gold = [SUPPORTS, REFUTES, NEI, NEI]
    t, curve = tune_threshold(unit_probs, gold, "max")
    assert 0.55 < t <= 0.9 and len(curve) > 5

    units = [{"rank": 1}]
    feats = np.stack([unit_features(p, units) for p in unit_probs])
    assert feats.shape == (4, 12)
    agg = LearnedAggregator().fit(np.concatenate([feats] * 5), gold * 5)
    probs = agg.predict_proba(feats)
    assert probs.shape == (4, 3) and np.allclose(probs.sum(axis=1), 1, atol=1e-5)
    assert int(probs[0].argmax()) == SUPPORTS and int(probs[1].argmax()) == REFUTES


def test_classification_metrics_by_hand() -> None:
    gold = ["SUPPORTS", "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    pred = ["SUPPORTS", "REFUTES", "REFUTES", "SUPPORTS"]
    m = classification_metrics(gold, pred)
    assert m["accuracy"] == 0.5
    assert m["per_class"]["SUPPORTS"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert m["per_class"]["REFUTES"]["f1"] == pytest.approx(0.6667, abs=1e-4)
    assert m["per_class"]["NOT_ENOUGH_INFO"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx((0.5 + 0.6667) / 3, abs=1e-3)
    assert m["confusion"]["SUPPORTS"]["REFUTES"] == 1
    low, high = bootstrap_metric_ci(gold * 10, pred * 10, "accuracy")
    assert low <= 0.5 <= high


def test_mcnemar() -> None:
    a = [True] * 10 + [False] * 2
    b = [False] * 10 + [True] * 2
    r = mcnemar_test(a, b)
    assert r["a_only_correct"] == 10 and r["b_only_correct"] == 2
    assert r["p_value"] == pytest.approx(0.0386, abs=1e-3)  # exact binomial, two-sided
    assert mcnemar_test([True, False], [True, False])["p_value"] == 1.0


def test_evidence_metrics_and_fever_score() -> None:
    golds, preds = [{"a"}, {"b", "c"}], [{"a", "x"}, set()]
    m = evidence_metrics(golds, preds)
    assert m["evidence_precision"] == 0.5 and m["evidence_recall"] == pytest.approx(1 / 3, abs=1e-4)
    gold_labels = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    assert fever_score(gold_labels, ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
                       [{"a"}, {"b"}, set()], [{"a"}, {"z"}, set()]) == pytest.approx(0.6667, abs=1e-4)


def test_baselines() -> None:
    train = TINY_CLAIMS["train"]
    assert MajorityBaseline().fit(train).predict(TINY_CLAIMS["test"]) == ["SUPPORTS"] * 3
    preds = ClaimOnlyBaseline().fit(train * 3).predict(TINY_CLAIMS["test"])
    assert len(preds) == 3 and set(preds) <= {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}


def test_build_pairs() -> None:
    from src.retrieval import BM25Retriever
    from src.train_verifier import build_pairs

    pairs = build_pairs(TINY_CLAIMS["train"], BY_ID, BM25Retriever(TINY_CORPUS), bm25_docs=1,
                        sentences_per_doc=1, gold_doc_other_sentences=1)
    labels = {(p, h): y for p, h, y in pairs}
    assert labels[("Polar bears live on sea ice.", "Polar bears live on sea ice.")] == SUPPORTS
    assert labels[("Coral reefs bleach in warm water.",
                   "Coral reefs do not bleach in warm water.")] == REFUTES
    assert NEI in labels.values()
    assert len(labels) == len(pairs)  # no duplicates
    # a gold sentence is never used as a negative of its own claim
    assert all(not (y == NEI and p == h) for p, h, y in pairs)


def test_nli_model_forward_pass(tiny_models: dict[str, str]) -> None:
    from src.verification import NLIModel

    nli = NLIModel(tiny_models["nli"], device="cpu", max_length=32, batch_size=2)
    probs = nli.predict_proba([("polar bears live on sea ice", "polar bears live on ice")] * 3)
    assert probs.shape == (3, 3) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert nli.n_parameters() > 0


@pytest.mark.parametrize("lora", [False, True])
def test_train_verifier_runs(tiny_models: dict[str, str], processed_dir: Path, tmp_path: Path,
                             monkeypatch: pytest.MonkeyPatch, lora: bool) -> None:
    if lora:
        pytest.importorskip("peft")
    import src.train_verifier as tv
    from src.verification import NLIModel

    monkeypatch.setattr(tv, "ROOT", tmp_path)
    config = {
        "seed": 1, "device": "cpu", "run_name": "tiny", "base_model": tiny_models["nli"],
        "train_datasets": ["tiny"], "unit": "sentence", "use_title": {"tiny": False},
        "negatives": {"bm25_docs": 1, "sentences_per_doc": 1, "gold_doc_other_sentences": 1},
        "training": {"epochs": 2, "batch_size": 4, "lr": 1e-3, "max_length": 32},
        "lora": {"enabled": lora, "r": 2, "alpha": 4, "target_modules": ["query", "value"]},
    }
    log = tv.train(config, processed_dir=processed_dir)
    assert len(log["history"]) == 2 and log["n_train_pairs"] > 0
    if lora:
        assert log["trainable_parameters"] < log["total_parameters"]
    saved = json.loads((tmp_path / "results" / "training" / "tiny.json").read_text())
    assert saved["best_val_pair_macro_f1"] == log["best_val_pair_macro_f1"]
    # the checkpoint loads like any NLI model
    nli = NLIModel(str(tmp_path / "models" / "checkpoints" / "tiny"), device="cpu", max_length=32)
    assert nli.predict_proba([("polar bears", "sea ice")]).shape == (1, 3)


def test_encode_pairs_with_a_claim_longer_than_max_length(tiny_models: dict[str, str]) -> None:
    from transformers import AutoTokenizer

    from src.verification import encode_pairs

    tokenizer = AutoTokenizer.from_pretrained(tiny_models["nli"])
    long_claim = " ".join(["polar bears"] * 40)  # 80 tokens > max_length
    enc = encode_pairs(tokenizer, ["sea ice", "coral"], [long_claim, "co2"], max_length=32)
    assert enc["input_ids"].shape == (2, 32)


def test_build_units_keeps_required_gold_sentences() -> None:
    from src.verification import gold_sentences

    doc = {"doc_id": "long", "title": "T", "sentences": [
        "Polar bears live on sea ice.", "Sea ice is melting.", "Polar bears hunt seals.",
        "Results were significant (p < 0.05)."]}
    claim = {"claim": "Polar bears live on sea ice.", "evidence": [{"doc_id": "long", "sent_ids": [3]}]}
    by_id = {"long": doc}
    plain = build_units(claim["claim"], [("long", 1.0)], by_id, k=1, max_sentences=2)
    assert 3 not in [u["sent_ids"][0] for u in plain]          # dropped by word overlap
    oracle = build_units(claim["claim"], [("long", 1.0)], by_id, k=1, max_sentences=2,
                         required_sentences=gold_sentences(claim))
    assert [u["sent_ids"][0] for u in oracle] == [0, 1, 3]   # gold kept, text order
    assert gold_sentences({"evidence": []}) == {}


def test_training_from_a_float16_checkpoint(tiny_models: dict[str, str], processed_dir: Path,
                                            tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real base model is stored in float16, and training in float16 gives NaN weights."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import src.train_verifier as tv
    from src.verification import NLIModel

    half = tmp_path / "half"
    AutoModelForSequenceClassification.from_pretrained(tiny_models["nli"]).half().save_pretrained(half)
    AutoTokenizer.from_pretrained(tiny_models["nli"]).save_pretrained(half)
    monkeypatch.setattr(tv, "ROOT", tmp_path)
    log = tv.train({"seed": 1, "device": "cpu", "run_name": "half", "base_model": str(half),
                    "train_datasets": ["tiny"], "training": {"epochs": 1, "batch_size": 4,
                                                             "max_length": 32}}, processed_dir)
    assert np.isfinite(log["history"][0]["train_loss"])
    nli = NLIModel(str(tmp_path / "models" / "checkpoints" / "half"), device="cpu", max_length=32)
    assert next(nli.model.parameters()).dtype == torch.float32
    assert np.isfinite(nli.predict_proba([("polar bears", "sea ice")])).all()


def test_cached_nli_refuses_nan(tmp_path: Path) -> None:
    class Broken:
        name = "broken"

        def predict_proba(self, pairs):  # type: ignore[no-untyped-def]
            return np.full((len(pairs), 3), np.nan)

    with pytest.raises(ValueError, match="NaN"):
        CachedNLI(Broken(), tmp_path / "cache.jsonl").predict_proba([("a", "b")])
    assert not (tmp_path / "cache.jsonl").exists()


def test_mean_threshold_can_be_low() -> None:
    """One convincing sentence among many neutral ones gives a low average."""
    neutral = [[0.02, 0.02, 0.96]] * 9
    probs = [np.array([[0.95, 0.03, 0.02]] + neutral), np.array([[0.03, 0.95, 0.02]] + neutral),
             np.array(neutral)]
    threshold, _ = tune_threshold(probs, [SUPPORTS, REFUTES, NEI], "mean")
    assert threshold < 0.3
    assert [aggregate(p, "mean", threshold)[0] for p in probs] == [SUPPORTS, REFUTES, NEI]
