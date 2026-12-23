"""Download every Hugging Face model named in the configs, so later runs work offline.

Usage, from the repository root::

    python -m src.download_models              # all models of configs/*.yaml
    python -m src.download_models --only demo  # only the models the demo needs
"""
from __future__ import annotations

import argparse

from src.preprocessing import ROOT
from src.utils import load_config


def models_in_configs(only_demo: bool = False) -> dict[str, str]:
    """model id -> kind ("encoder", "cross_encoder", "nli"); local paths are skipped."""
    found: dict[str, str] = {}
    if only_demo:
        demo = load_config(ROOT / "configs" / "demo.yaml")
        if not (ROOT / demo["model"]).exists():  # the fine-tuned checkpoint replaces it
            found[demo["fallback_model"]] = "nli"
        if demo.get("rerank_model"):
            found[demo["rerank_model"]] = "cross_encoder"
        return found
    retrieval = load_config(ROOT / "configs" / "retrieval.yaml")
    found[retrieval["dense"]["model"]] = "encoder"
    found[retrieval["rerank"]["model"]] = "cross_encoder"
    for name in ("verifier.yaml", "verifier_lora.yaml"):
        found[load_config(ROOT / "configs" / name)["base_model"]] = "nli"
    for path in load_config(ROOT / "configs" / "end_to_end.yaml")["models"].values():
        if not str(path).startswith("models/"):
            found[path] = "nli"
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["demo"], default=None)
    args = parser.parse_args(argv)
    for model_id, kind in models_in_configs(args.only == "demo").items():
        print(f"downloading {model_id} ({kind})")
        if kind == "encoder":
            from sentence_transformers import SentenceTransformer

            SentenceTransformer(model_id, device="cpu")
        elif kind == "cross_encoder":
            from sentence_transformers import CrossEncoder

            CrossEncoder(model_id, device="cpu")
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            AutoTokenizer.from_pretrained(model_id)
            AutoModelForSequenceClassification.from_pretrained(model_id)
    print("done")


if __name__ == "__main__":
    main()
