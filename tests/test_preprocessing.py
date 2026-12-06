"""Unit tests for the shared preprocessing helpers."""
from __future__ import annotations

import pytest

from src.preprocessing import check_no_leak, stratified_split, validate_claim


def _claims(n_per_label: int = 20) -> list[dict]:
    labels = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    return [
        {"id": f"{lab}-{i}", "claim": f"claim {lab} {i}", "label": lab}
        for lab in labels
        for i in range(n_per_label)
    ]


def test_split_keeps_every_item_exactly_once() -> None:
    items = _claims()
    splits = stratified_split(items, {"train": 0.8, "val": 0.2})
    ids = [c["id"] for part in splits.values() for c in part]
    assert sorted(ids) == sorted(c["id"] for c in items)


def test_split_is_deterministic_and_seed_dependent() -> None:
    items = _claims()
    fractions = {"train": 0.8, "val": 0.2}
    a = stratified_split(items, fractions, seed=1)
    assert a == stratified_split(items, fractions, seed=1)
    assert a != stratified_split(items, fractions, seed=2)


def test_split_is_stratified() -> None:
    splits = stratified_split(_claims(20), {"train": 0.8, "val": 0.2})
    for lab in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"):
        assert sum(c["label"] == lab for c in splits["val"]) == 4


def test_split_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValueError):
        stratified_split(_claims(), {"train": 0.5, "val": 0.2})


def test_check_no_leak_detects_shared_id_and_text() -> None:
    a = {"id": "1", "claim": "Same text.", "label": "SUPPORTS"}
    with pytest.raises(ValueError):
        check_no_leak({"train": [a], "test": [dict(a, claim="other")]})  # same id
    with pytest.raises(ValueError):
        check_no_leak({"train": [a], "test": [dict(a, id="2", claim="same  TEXT.")]})
    check_no_leak({"train": [a], "test": [dict(a, id="2", claim="different")]})


def test_validate_claim_rules() -> None:
    ok = {"id": "x", "dataset": "d", "claim": "c", "label": "SUPPORTS",
          "evidence": [{"doc_id": "1", "sent_ids": [0]}]}
    validate_claim(ok)
    with pytest.raises(ValueError):
        validate_claim(dict(ok, label="MAYBE"))
    with pytest.raises(ValueError):
        validate_claim(dict(ok, evidence=[]))
    with pytest.raises(ValueError):
        validate_claim(dict(ok, label="NOT_ENOUGH_INFO"))  # NEI must have no evidence


@pytest.mark.skip(reason="TODO once build_scifact / build_climate_fever are implemented")
def test_processed_files_follow_the_shared_schema() -> None:
    """Read data/processed/<dataset>/claims_*.jsonl and call validate_claim on each line."""
