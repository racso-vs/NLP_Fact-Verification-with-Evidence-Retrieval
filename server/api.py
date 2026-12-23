"""Backend of the website: a small JSON API around the fact-checking pipeline.

Usage, from the repository root::

    make web                                   # builds the front end, then starts this server
    python -m server.api                       # server only, http://localhost:8000

Routes:
  * ``GET  /api/health``   the server is up and the models are loaded;
  * ``GET  /api/config``   datasets, example claims and the model in use;
  * ``POST /api/check``    ``{"claim": "...", "dataset": "scifact"}`` -> verdict and evidence;
  * ``GET  /api/results``  the metric files of ``results/`` (read again at every call, so the
    website always shows the latest experiments, and ``null`` for the ones not run yet);
  * everything else is the React front end built in ``web/dist``.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import MAX_CHARS, default_checker_factory
from src.preprocessing import LABELS, PROCESSED_DIR, ROOT, read_jsonl
from src.utils import load_config

log = logging.getLogger("uvicorn.error")
mimetypes.add_type("text/vtt", ".vtt")  # subtitles of the video, unknown on some systems
DIST = ROOT / "web" / "dist"
RESULTS = ROOT / "results"
DATASETS = {
    "climate_fever": {"name": "Climate", "source": "Wikipedia sentences"},
    "scifact": {"name": "Biomedicine", "source": "abstracts of research papers"},
}
# Claims of the TEST splits (never seen in training), chosen to be short and to cover the labels.
EXAMPLE_IDS = {
    "climate_fever": ["climate_fever-1605", "climate_fever-972", "climate_fever-1430"],
    "scifact": ["scifact-53", "scifact-51", "scifact-128"],
}


class CheckRequest(BaseModel):
    claim: str = Field(max_length=4 * MAX_CHARS)
    dataset: str


def source_url(dataset: str, doc: dict[str, Any]) -> str | None:
    """Link to the original document (Wikipedia article or Semantic Scholar page)."""
    from urllib.parse import quote

    if dataset == "climate_fever":
        return "https://en.wikipedia.org/wiki/" + quote(doc["title"].replace(" ", "_"))
    if dataset == "scifact":
        return "https://api.semanticscholar.org/CorpusID:" + quote(doc["doc_id"])
    return None


def example_claims(datasets: list[str], processed_dir: Path = PROCESSED_DIR) -> list[dict[str, str]]:
    """The example claims with the label given by the annotators of the dataset."""
    examples = []
    for dataset in datasets:
        path = processed_dir / dataset / "claims_test.jsonl"
        if not path.exists():
            continue
        by_id = {c["id"]: c for c in read_jsonl(path)}
        for claim_id in EXAMPLE_IDS.get(dataset, []):
            if claim_id in by_id:
                c = by_id[claim_id]
                examples.append({"dataset": dataset, "claim": c["claim"].strip("“”\""),
                                 "gold_label": c["label"]})
    return examples


def format_result(dataset: str, result: dict[str, Any], checker: Any) -> dict[str, Any]:
    """The answer sent to the page: verdict, and every retrieved document sentence by sentence.

    Sentences read by the model have ``probs`` (SUPPORTS, REFUTES, NOT_ENOUGH_INFO);
    ``decisive`` marks the ones that justify the verdict.
    """
    read = {(u["doc_id"], i): [round(float(x), 4) for x in p]
            for u, p in zip(result["units"], result["unit_probs"]) for i in u["sent_ids"]}
    decisive = {(e["doc_id"], i) for e in result["evidence"] for i in e["sent_ids"]}
    documents = []
    for hit in result["retrieved"]:
        doc = checker.by_id[hit["doc_id"]]
        documents.append({
            "doc_id": doc["doc_id"], "title": doc.get("title", ""), "url": source_url(dataset, doc),
            "sentences": [{"text": s, "probs": read.get((doc["doc_id"], i)),
                           "decisive": (doc["doc_id"], i) in decisive}
                          for i, s in enumerate(doc["sentences"])]})
    return {"label": result["label"], "probs": dict(zip(LABELS, result["probs"])),
            "threshold": checker.threshold, "documents": documents,
            "n_sentences_read": len(read), "timing_ms": result["timing_ms"]}


def load_results(results_dir: Path = RESULTS) -> dict[str, Any]:
    """Metrics of every phase that has been run, ``None`` for the others."""
    def read(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):  # not run yet, or being written
            return None

    def per_dataset(folder: str) -> dict[str, Any] | None:
        out = {d: read(results_dir / folder / f"{d}_test.json") for d in DATASETS}
        return out if all(out.values()) else None

    training = read(results_dir / "training" / "deberta-v3-base-verifier.json")
    if training:
        keep = ("base_model", "n_train_pairs", "train_label_counts", "n_val_pairs",
                "total_parameters", "minutes", "history")
        training = {k: training.get(k) for k in keep}
    ablations = read(results_dir / "ablations" / "ablations.json")
    errors = read(results_dir / "error_analysis" / "summary.json")
    return {
        "retrieval": per_dataset("retrieval"),
        "training": training,
        "end_to_end": per_dataset("end_to_end"),
        "significance": read(results_dir / "end_to_end" / "significance.json"),
        "ablations": ablations["results"] if ablations else None,
        "errors": {"system": errors["system"], "datasets": errors["datasets"]} if errors else None,
    }


def create_app(config: dict[str, Any] | None = None,
               checker_factory: Callable[[dict[str, Any]], Callable[[str], Any]] | None = None,
               processed_dir: Path = PROCESSED_DIR, results_dir: Path = RESULTS,
               dist: Path = DIST) -> FastAPI:
    cfg = config or load_config(ROOT / "configs" / "demo.yaml")
    datasets = list(cfg["datasets"])
    checkers: dict[str, Any] = {}
    lock = threading.Lock()  # one claim at a time: the models already use every CPU core

    @asynccontextmanager
    async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
        # Load everything before accepting requests, so the first visitor does not wait.
        get_checker = (checker_factory or default_checker_factory)(cfg)
        for dataset in datasets:
            checkers[dataset] = get_checker(dataset)
        yield

    app = FastAPI(title="Fact verification with evidence retrieval", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ready": len(checkers) == len(datasets)}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        first = checkers[datasets[0]]
        return {
            "datasets": [{"id": d, "n_documents": len(checkers[d].by_id),
                          **DATASETS.get(d, {"name": d, "source": "documents"})} for d in datasets],
            "examples": example_claims(datasets, processed_dir), "max_chars": MAX_CHARS,
            "model": {"name": getattr(first, "model_name", "NLI model"),
                      "fine_tuned": (ROOT / cfg.get("model", "-")).exists(),
                      "n_parameters": getattr(first, "n_parameters", None)}}

    @app.post("/api/check")
    def check(request: CheckRequest) -> dict[str, Any]:
        claim = " ".join(request.claim.split())
        if not claim:
            raise HTTPException(422, "Type a claim first.")
        if len(claim) > MAX_CHARS:
            raise HTTPException(422, f"This claim has {len(claim)} characters. "
                                     f"The maximum is {MAX_CHARS}: keep one statement per claim.")
        if request.dataset not in checkers:
            raise HTTPException(422, "Unknown dataset.")
        checker = checkers[request.dataset]
        try:
            with lock:
                result = checker.check(claim)
        except Exception:
            log.exception("check failed")  # details in the server log, not in the answer
            raise HTTPException(500, "The model failed on this claim. Try another wording.")
        return format_result(request.dataset, result, checker)

    @app.get("/api/results")
    def results() -> dict[str, Any]:
        return load_results(results_dir)

    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:
        @app.get("/")
        def not_built() -> JSONResponse:
            return JSONResponse({"error": "front end not built: run `make web-build`"}, 503)
    return app


def main() -> None:
    import uvicorn

    # Cloud Run gives the port in PORT and needs 0.0.0.0; on a laptop we stay on localhost.
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", 8000)))


if __name__ == "__main__":
    main()
