"""Gradio demo: type a claim, get a label, a confidence and the highlighted evidence.

Usage, from the repository root::

    python app.py                       # then open http://localhost:7860
    python app.py --config configs/demo.yaml --share

The demo searches the corpus of the chosen dataset (SciFact abstracts or Climate-FEVER
Wikipedia sentences) with BM25, optionally re-ranks with the cross-encoder, and verifies with
the fine-tuned model if it exists (``make train``), otherwise with the zero-shot NLI model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable

from src.preprocessing import LABELS, PROCESSED_DIR, ROOT, read_jsonl
from src.utils import get_device, load_config

MAX_CHARS = 500
LABEL_TEXT = {"SUPPORTS": "Supported", "REFUTES": "Refuted", "NOT_ENOUGH_INFO": "Not enough info"}
COLORS = {"SUPPORTS": "#2e7d32", "REFUTES": "#c62828", "NOT_ENOUGH_INFO": "#9e9e9e"}


def resolve_model(config: dict[str, Any]) -> str:
    """The fine-tuned checkpoint if it exists, else the fallback (zero-shot) model."""
    local = ROOT / config["model"]
    return str(local) if local.exists() else config["fallback_model"]


def tuned_threshold(config: dict[str, Any], dataset: str) -> float:
    """Threshold chosen on val by ``make evaluate`` for the configured system, if available."""
    path = ROOT / "results" / "end_to_end" / "tuning.json"
    if path.exists():
        tuning = json.loads(path.read_text(encoding="utf-8"))
        value = tuning.get(f"{dataset}/{config.get('tuned_system', '')}", {}).get("threshold")
        if value is not None:
            return float(value)
    return float(config.get("threshold", 0.5))


def default_checker_factory(config: dict[str, Any]) -> Callable[[str], Any]:
    """Builds (lazily, once per dataset) the FactChecker used by the demo."""
    from src.pipeline import FactChecker
    from src.retrieval import BM25Retriever
    from src.verification import NLIModel

    device = get_device(config.get("device", "auto"))
    nli = NLIModel(resolve_model(config), device=device, max_length=config.get("max_length", 256))
    scorer = None
    if config.get("rerank_model"):
        from src.rerank import CrossEncoderScorer

        scorer = CrossEncoderScorer(config["rerank_model"], device=device,
                                    max_length=config.get("rerank_max_length", 512))
    checkers: dict[str, Any] = {}

    def get(dataset: str) -> Any:
        if dataset not in checkers:
            corpus = read_jsonl(PROCESSED_DIR / dataset / "corpus.jsonl")
            reranker = None
            if scorer is not None:
                from src.rerank import Reranker

                reranker = Reranker(scorer, {p["doc_id"]: p for p in corpus},
                                    top_n=config.get("rerank_top_n", 20))
            checkers[dataset] = FactChecker(
                corpus, nli, BM25Retriever(corpus), reranker=reranker,
                depth=config.get("rerank_top_n", 20), k=config.get("k", 5),
                unit="sentence", max_sentences=config.get("max_sentences", 5),
                use_title=bool(config.get("use_title", {}).get(dataset, False)),
                rule="max", threshold=tuned_threshold(config, dataset))
            checkers[dataset].n_parameters = nli.n_parameters()
            checkers[dataset].model_name = Path(resolve_model(config)).name
        return checkers[dataset]

    return get


def example_claims(datasets: list[str], per_dataset: int = 3) -> list[list[str]]:
    """A few test claims of each dataset (one per label when possible)."""
    examples = []
    for dataset in datasets:
        path = PROCESSED_DIR / dataset / "claims_test.jsonl"
        if not path.exists():
            continue
        claims = read_jsonl(path)
        for label in LABELS[:per_dataset]:
            match = next((c for c in claims if c["label"] == label), None)
            if match:
                examples.append([match["claim"], dataset])
    return examples or [["Global warming is driving polar bears toward extinction.", datasets[0]]]


def highlight(result: dict[str, Any], corpus_by_id: dict[str, dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Sentences of the retrieved documents; the decisive evidence sentences get their label."""
    marked = {(e["doc_id"], i): LABELS[max(range(3), key=lambda j: e["probs"][j])]
              for e in result.get("evidence", []) for i in e["sent_ids"]}
    spans: list[tuple[str, str | None]] = []
    for doc in result.get("retrieved", []):
        passage = corpus_by_id.get(doc["doc_id"])
        if passage is None:
            continue
        spans.append((f"\n[{doc['doc_id']}] {passage.get('title', '')}\n", None))
        for i, sentence in enumerate(passage["sentences"]):
            spans.append((sentence + " ", marked.get((doc["doc_id"], i))))
    return spans


def predict(claim: str, dataset: str, get_checker: Callable[[str], Any]) -> tuple[dict[str, float], list, str]:
    """The function behind the button: (label probabilities, highlighted text, info)."""
    claim = (claim or "").strip()
    if not claim:
        return {}, [], "**Please type a claim.**"
    if len(claim) > MAX_CHARS:
        return {}, [], f"**The claim is too long** ({len(claim)} characters, max {MAX_CHARS})."
    try:
        checker = get_checker(dataset)
        result = checker.check(claim)
    except Exception as err:  # shown in the page instead of a crash
        return {}, [], f"**Error:** {type(err).__name__}: {err}"
    probs = {LABEL_TEXT[lab]: float(p) for lab, p in zip(LABELS, result["probs"])}
    t = result["timing_ms"]
    n_params = getattr(checker, "n_parameters", None)
    info = (f"**Prediction:** {LABEL_TEXT[result['label']]} (confidence {result['confidence']:.2f})  \n"
            f"**Time:** retrieval {t['retrieval']:.0f} ms, verification {t['verification']:.0f} ms  \n"
            f"**Verifier:** `{getattr(checker, 'model_name', 'NLI model')}`"
            + (f", {n_params / 1e6:.0f}M parameters" if n_params else ""))
    return probs, highlight(result, checker.by_id), info


def build_app(config: dict[str, Any], checker_factory: Callable[[dict[str, Any]], Callable[[str], Any]] | None = None):  # type: ignore[no-untyped-def]
    import gradio as gr

    get_checker = (checker_factory or default_checker_factory)(config)
    datasets = list(config["datasets"])
    with gr.Blocks(title="Fact verification with evidence retrieval") as demo:
        gr.Markdown("# Fact verification with evidence retrieval\n"
                    "Type a scientific or climate claim. The system retrieves evidence from the "
                    "corpus of the chosen dataset, then an NLI model decides if the evidence "
                    "**supports** or **refutes** the claim, or if there is **not enough info**.")
        with gr.Row():
            with gr.Column(scale=3):
                claim = gr.Textbox(label="Claim", lines=2, max_lines=4,
                                   placeholder="e.g. Sea level rise is caused by melting ice.")
                dataset = gr.Dropdown(datasets, value=datasets[0], label="Evidence corpus")
                button = gr.Button("Check the claim", variant="primary")
            with gr.Column(scale=2):
                label = gr.Label(label="Verdict", num_top_classes=3)
                info = gr.Markdown()
        evidence = gr.HighlightedText(label="Retrieved evidence (decisive sentences highlighted)",
                                      color_map={LABELS[i]: COLORS[LABELS[i]] for i in range(3)},
                                      combine_adjacent=False, show_legend=True)
        gr.Examples(example_claims(datasets), inputs=[claim, dataset])

        def run(c: str, d: str):  # type: ignore[no-untyped-def]
            return predict(c, d, get_checker)

        button.click(run, inputs=[claim, dataset], outputs=[label, evidence, info])
        claim.submit(run, inputs=[claim, dataset], outputs=[label, evidence, info])
    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gradio demo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "demo.yaml")
    parser.add_argument("--share", action="store_true", help="public Gradio link")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    build_app(config).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                             server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
                             share=args.share)


if __name__ == "__main__":
    main()
