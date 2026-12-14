"""Tests for phase 7 (error analysis) and phase 8 (demo helpers)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.error_analysis import calibration, category, flags, stratified_sample
from src.pipeline import FactChecker
from src.preprocessing import write_jsonl
from src.retrieval import BM25Retriever
from tests.conftest import TINY_CORPUS
from tests.test_verification import FakeNLI


def _row(gold: str, pred: str, gold_docs=(), read_docs=(), claim="A claim.", conf=0.9) -> dict:  # type: ignore[no-untyped-def]
    return {"id": f"x-{gold}-{pred}", "claim": claim, "gold_label": gold, "label": pred,
            "confidence": conf, "correct": gold == pred,
            "gold_evidence": [{"doc_id": d, "sent_ids": [0]} for d in gold_docs],
            "units": [{"doc_id": d, "sent_ids": [0], "rank": 1} for d in read_docs],
            "evidence": [{"doc_id": d, "sent_ids": [0], "text": "some evidence", "probs": [0.8, 0.1, 0.1]}
                         for d in read_docs[:1]] if pred != "NOT_ENOUGH_INFO" else []}


def test_category_rules() -> None:
    assert category(_row("SUPPORTS", "SUPPORTS", ["a"], ["a"])) is None
    assert category(_row("SUPPORTS", "REFUTES", ["a"], ["b"])) == "retrieval_miss"
    assert category(_row("SUPPORTS", "NOT_ENOUGH_INFO", ["a"], ["a"])) == "too_cautious"
    assert category(_row("REFUTES", "SUPPORTS", ["a"], ["a", "b"])) == "wrong_polarity"
    assert category(_row("NOT_ENOUGH_INFO", "SUPPORTS", [], ["a"])) == "overclaim"


def test_flags() -> None:
    f = flags(_row("SUPPORTS", "SUPPORTS", ["a", "b"], claim="CO2 doesn't rise by 50% in 10 years.",
                   conf=0.4))
    assert f == {"negation": True, "number": True, "long_claim": False, "multi_doc_gold": True,
                 "low_confidence": True}
    assert not flags(_row("SUPPORTS", "SUPPORTS", claim="Notable effects exist."))["negation"]


def test_calibration_and_sample() -> None:
    rows = [_row("SUPPORTS", "SUPPORTS", conf=0.95)] * 4 + [_row("SUPPORTS", "REFUTES", conf=0.95)] * 1
    table, ece = calibration(rows)
    assert table == [{"bin": "0.8-1.0", "n": 5, "mean_confidence": 0.95, "accuracy": 0.8}]
    assert ece == pytest.approx(0.15)
    errors = [{"dataset": d, "auto_category": c, "id": f"{d}{c}{i}"}
              for d in ("a", "b") for c in ("x", "y") for i in range(10)]
    sample = stratified_sample(errors, 8)
    assert len(sample) == 8
    assert {(e["dataset"], e["auto_category"]) for e in sample} == {("a", "x"), ("a", "y"), ("b", "x"), ("b", "y")}


def test_error_analysis_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.error_analysis as ea

    monkeypatch.setattr(ea, "ROOT", tmp_path)
    pred_dir = tmp_path / "preds" / "sys"
    rows = [_row("SUPPORTS", "SUPPORTS", ["a"], ["a"]), _row("SUPPORTS", "REFUTES", ["a"], ["b"]),
            _row("REFUTES", "NOT_ENOUGH_INFO", ["a"], ["a"]), _row("NOT_ENOUGH_INFO", "SUPPORTS", [], ["a"])]
    for split in ("val", "test"):
        write_jsonl(pred_dir / f"tiny_{split}.jsonl", [dict(r, id=f"{split}-{i}") for i, r in enumerate(rows)])
    summary = ea.run({"system": "sys", "predictions_dir": "preds", "output_dir": "out",
                      "datasets": ["tiny"], "splits": ["val", "test"], "n_sample": 4})
    assert summary["n_errors"] == 6
    assert summary["datasets"]["tiny"]["categories"] == {"retrieval_miss": 2, "too_cautious": 2, "overclaim": 2}
    with (tmp_path / "out" / "errors_sample.csv").open() as f:
        sample = list(csv.DictReader(f))
    assert len(sample) == 4 and sample[0]["manual_category"] == ""
    assert "retrieval_miss" in (tmp_path / "out" / "summary.md").read_text()
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["n_sample"] == 4


def test_demo_predict_and_app() -> None:
    import app

    checker = FactChecker(TINY_CORPUS, FakeNLI(), BM25Retriever(TINY_CORPUS), k=2)
    checker.n_parameters, checker.model_name = 1_000_000, "fake"
    probs, spans, info = app.predict("Polar bears live on sea ice.", "tiny", lambda d: checker)
    assert max(probs, key=probs.get) == "Supported"
    assert ("Polar bears live on sea ice. ", "SUPPORTS") in spans
    assert "retrieval" in info and "1M parameters" in info

    assert app.predict("   ", "tiny", lambda d: checker)[2].startswith("**Please")
    assert "too long" in app.predict("x" * 600, "tiny", lambda d: checker)[2]

    def broken(dataset: str):  # type: ignore[no-untyped-def]
        raise RuntimeError("model not found")

    assert "model not found" in app.predict("Some claim", "tiny", broken)[2]

    pytest.importorskip("gradio")
    demo = app.build_app({"datasets": ["tiny"]}, checker_factory=lambda cfg: (lambda d: checker))
    assert demo is not None
