"""Tests of the website backend (fake model, no download)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from server.api import create_app, load_results, source_url
from src.pipeline import FactChecker
from src.retrieval import BM25Retriever
from tests.conftest import TINY_CORPUS
from tests.test_verification import FakeNLI


@pytest.fixture
def client(processed_dir: Path, tmp_path: Path):  # type: ignore[no-untyped-def]
    checker = FactChecker(TINY_CORPUS, FakeNLI(), BM25Retriever(TINY_CORPUS), k=2)
    app = create_app({"datasets": ["tiny"]}, lambda cfg: (lambda d: checker), processed_dir,
                     tmp_path / "results", tmp_path / "no_dist")
    with TestClient(app) as c:
        yield c


def test_check_returns_the_verdict_and_the_sentences_read(client: TestClient) -> None:
    r = client.post("/api/check", json={"claim": " Polar bears  live on sea ice. ", "dataset": "tiny"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "SUPPORTS" and set(body["probs"]) == {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}
    sentence = body["documents"][0]["sentences"][0]
    assert sentence["decisive"] and sentence["probs"][0] == pytest.approx(0.9)
    assert body["n_sentences_read"] >= 2


@pytest.mark.parametrize("payload", [{"claim": "   ", "dataset": "tiny"},
                                     {"claim": "x" * 501, "dataset": "tiny"},
                                     {"claim": "ok", "dataset": "../etc"}, {"claim": "ok"}])
def test_bad_requests_are_refused(client: TestClient, payload: dict) -> None:
    assert client.post("/api/check", json=payload).status_code == 422


def test_a_model_error_does_not_leak_details(processed_dir: Path, tmp_path: Path) -> None:
    class Broken:
        by_id: dict = {}

        def check(self, claim: str) -> dict:
            raise RuntimeError("/secret/path")

    app = create_app({"datasets": ["tiny"]}, lambda cfg: (lambda d: Broken()), processed_dir,
                     tmp_path, tmp_path / "no_dist")
    with TestClient(app) as c:
        r = c.post("/api/check", json={"claim": "ok", "dataset": "tiny"})
    assert r.status_code == 500 and "secret" not in r.text


def test_config_health_and_missing_results(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"ready": True}
    config = client.get("/api/config").json()
    assert config["datasets"][0]["n_documents"] == 4 and config["model"]["fine_tuned"] is False
    assert set(client.get("/api/results").json().values()) == {None}


def test_results_are_read_when_they_exist(tmp_path: Path) -> None:
    folder = tmp_path / "retrieval"
    folder.mkdir()
    (folder / "scifact_test.json").write_text(json.dumps({"bm25": {"mrr": 0.8}}))
    assert load_results(tmp_path)["retrieval"] is None  # one dataset is still missing
    (folder / "climate_fever_test.json").write_text(json.dumps({"bm25": {"mrr": 0.4}}))
    assert load_results(tmp_path)["retrieval"]["scifact"]["bm25"]["mrr"] == 0.8


def test_training_log_is_sent_without_its_config(tmp_path: Path) -> None:
    folder = tmp_path / "training"
    folder.mkdir()
    (folder / "deberta-v3-base-verifier.json").write_text(json.dumps(
        {"minutes": 32.5, "history": [{"epoch": 1}], "config": {"device": "mps"}}))
    training = load_results(tmp_path)["training"]
    assert training["minutes"] == 32.5 and training["history"] == [{"epoch": 1}]
    assert "config" not in training


def test_source_urls() -> None:
    assert source_url("climate_fever", {"title": "Sea level rise"}).endswith("/wiki/Sea_level_rise")
    assert source_url("scifact", {"doc_id": "4983"}).endswith("CorpusID:4983")
