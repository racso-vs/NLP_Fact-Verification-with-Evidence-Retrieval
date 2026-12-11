"""Unit tests for the shared preprocessing helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.preprocessing import (
    PROCESSED_DIR,
    build_climate_fever,
    check_no_leak,
    read_jsonl,
    stratified_split,
    validate_claim,
    write_jsonl,
)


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


# ---------------------------------------------------------------------------------------
# Climate-FEVER builder, on a tiny fake raw file (no download needed)
# ---------------------------------------------------------------------------------------
def _cf_row(claim_id: int, claim: str, label: int, ev_labels: list[int]) -> dict:
    return {
        "claim_id": str(claim_id), "claim": claim, "claim_label": label, "split": "test",
        "evidences": [
            {"evidence_id": f"Article {claim_id}:{i}", "article": f"Article {claim_id}",
             "evidence": f"Sentence {i} of claim {claim_id}.", "evidence_label": lab,
             "entropy": 0.0, "votes": []}
            for i, lab in enumerate(ev_labels)
        ],
    }


@pytest.fixture
def fake_climate_fever(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    for i in range(10):
        rows.append(_cf_row(i, f"supported claim {i}", 0, [0, 2, 2]))
        rows.append(_cf_row(100 + i, f"refuted claim {i}", 1, [1, 1, 2]))
        rows.append(_cf_row(200 + i, f"unknown claim {i}", 2, [2, 2, 2]))
    rows.append(_cf_row(300, "disputed claim", 3, [0, 1, 2]))
    rows.append(_cf_row(301, "Supported  claim 0", 0, [0]))  # same text as claim 0
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_jsonl(raw / "climate_fever.jsonl", rows)
    return raw, out


def test_build_climate_fever_on_fake_data(fake_climate_fever: tuple[Path, Path]) -> None:
    raw, out = fake_climate_fever
    splits = build_climate_fever(raw, out, seed=42)

    claims = {c["id"]: c for part in splits.values() for c in part}
    assert len(claims) == 30  # 31 non-disputed rows, minus the duplicate text
    assert "climate_fever-301" not in claims
    assert [len(splits[s]) for s in ("train", "val", "test")] == [24, 3, 3]

    assert claims["climate_fever-0"]["label"] == "SUPPORTS"
    assert claims["climate_fever-0"]["evidence"] == [{"doc_id": "Article 0:0", "sent_ids": [0]}]
    assert claims["climate_fever-100"]["label"] == "REFUTES"
    assert len(claims["climate_fever-100"]["evidence"]) == 2
    assert claims["climate_fever-200"] == {
        "id": "climate_fever-200", "dataset": "climate_fever", "claim": "unknown claim 0",
        "label": "NOT_ENOUGH_INFO", "evidence": []}

    disputed = read_jsonl(out / "claims_disputed.jsonl")
    assert [d["id"] for d in disputed] == ["climate_fever-300"]
    assert [e["label"] for e in disputed[0]["evidence"]] == ["SUPPORTS", "REFUTES"]

    corpus = read_jsonl(out / "corpus.jsonl")
    assert len(corpus) == len({p["doc_id"] for p in corpus}) == 30 * 3 + 3 + 1  # every unique evidence, even of dropped claims
    assert json.loads((out / "splits.json").read_text())["val"] == sorted(
        c["id"] for c in splits["val"])


def test_build_climate_fever_is_deterministic(fake_climate_fever: tuple[Path, Path]) -> None:
    raw, out = fake_climate_fever
    first = (build_climate_fever(raw, out, seed=42), (out / "splits.json").read_text())
    second = (build_climate_fever(raw, out, seed=42), (out / "splits.json").read_text())
    assert first == second


def test_climate_fever_accepts_string_labels(fake_climate_fever: tuple[Path, Path]) -> None:
    raw, out = fake_climate_fever
    names = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]
    rows = read_jsonl(raw / "climate_fever.jsonl")
    for r in rows:  # the original GitHub file uses strings instead of integers
        r["claim_label"] = names[r["claim_label"]]
        for e in r["evidences"]:
            e["evidence_label"] = names[e["evidence_label"]]
    write_jsonl(raw / "climate_fever.jsonl", rows)
    assert sum(map(len, build_climate_fever(raw, out).values())) == 30


# ---------------------------------------------------------------------------------------
# Real processed files (skipped for a dataset that is not built yet)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("dataset", ["scifact", "climate_fever"])
def test_processed_files_follow_the_shared_schema(dataset: str) -> None:
    """Every claim line is valid, the splits do not overlap and match splits.json,
    and every gold evidence points to a passage of the corpus."""
    folder = PROCESSED_DIR / dataset
    paths = {s: folder / f"claims_{s}.jsonl" for s in ("train", "val", "test")}
    if not all(p.exists() for p in paths.values()):
        pytest.skip(f"{dataset} is not processed yet (run python -m src.preprocessing)")

    splits = {s: read_jsonl(p) for s, p in paths.items()}
    corpus_ids = {p["doc_id"] for p in read_jsonl(folder / "corpus.jsonl")}
    for claims in splits.values():
        assert claims, "empty split"
        for claim in claims:
            validate_claim(claim)
            assert claim["dataset"] == dataset
            for ref in claim["evidence"]:
                assert ref["doc_id"] in corpus_ids

    check_no_leak(splits)
    saved = json.loads((folder / "splits.json").read_text())
    assert saved == {s: sorted(c["id"] for c in claims) for s, claims in splits.items()}
