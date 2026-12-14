"""Shared test fixtures: a tiny processed dataset and tiny random models built offline.

The models are random and very small (a few thousand parameters), so the tests check that
the code runs and has the right shapes, not that the predictions are good. They are skipped
when torch / transformers are not installed.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.preprocessing import write_jsonl

# The tests only use models built locally: never try to reach the Hugging Face Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

WORDS = ("the polar bears live on sea ice coral reefs bleach in warm water level rise is caused "
         "by melting global warming drives extinction not no does increase decrease co2 human "
         "activity climate change")


TINY_CORPUS = [
    {"doc_id": "a", "title": "Polar bears", "sentences": ["Polar bears live on sea ice.",
                                                          "Global warming drives extinction."]},
    {"doc_id": "b", "title": "Coral reefs", "sentences": ["Coral reefs bleach in warm water."]},
    {"doc_id": "c", "title": "Sea level", "sentences": ["Sea level rise is caused by melting ice."]},
    {"doc_id": "d", "title": "CO2", "sentences": ["Human activity does increase CO2."]},
]

TINY_CLAIMS = {
    "train": [
        {"id": "t-1", "dataset": "tiny", "claim": "Polar bears live on sea ice.",
         "label": "SUPPORTS", "evidence": [{"doc_id": "a", "sent_ids": [0]}]},
        {"id": "t-2", "dataset": "tiny", "claim": "Coral reefs do not bleach in warm water.",
         "label": "REFUTES", "evidence": [{"doc_id": "b", "sent_ids": [0]}]},
        {"id": "t-3", "dataset": "tiny", "claim": "Climate change is caused by the sun.",
         "label": "NOT_ENOUGH_INFO", "evidence": []},
        {"id": "t-4", "dataset": "tiny", "claim": "Human activity does increase CO2.",
         "label": "SUPPORTS", "evidence": [{"doc_id": "d", "sent_ids": [0]}]},
    ],
    "val": [
        {"id": "v-1", "dataset": "tiny", "claim": "Melting ice causes sea level rise.",
         "label": "SUPPORTS", "evidence": [{"doc_id": "c", "sent_ids": [0]}]},
        {"id": "v-2", "dataset": "tiny", "claim": "Warm water does not bleach coral.",
         "label": "REFUTES", "evidence": [{"doc_id": "b", "sent_ids": [0]}]},
        {"id": "v-3", "dataset": "tiny", "claim": "Polar bears drink coffee.",
         "label": "NOT_ENOUGH_INFO", "evidence": []},
    ],
    "test": [
        {"id": "s-1", "dataset": "tiny", "claim": "Global warming drives polar bears extinction.",
         "label": "SUPPORTS", "evidence": [{"doc_id": "a", "sent_ids": [1]}]},
        {"id": "s-2", "dataset": "tiny", "claim": "Human activity does not increase CO2.",
         "label": "REFUTES", "evidence": [{"doc_id": "d", "sent_ids": [0]}]},
        {"id": "s-3", "dataset": "tiny", "claim": "Coral reefs live on the moon.",
         "label": "NOT_ENOUGH_INFO", "evidence": []},
    ],
}


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    """A processed folder with one dataset called ``tiny``."""
    root = tmp_path / "processed"
    write_jsonl(root / "tiny" / "corpus.jsonl", TINY_CORPUS)
    for split, claims in TINY_CLAIMS.items():
        write_jsonl(root / "tiny" / f"claims_{split}.jsonl", claims)
    return root


def _tiny_tokenizer(model_max_length: int = 64):  # type: ignore[no-untyped-def]
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS.split()))
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
                                   model_max_length=model_max_length), len(vocab)


def _bert_config(vocab_size: int, **kwargs):  # type: ignore[no-untyped-def]
    from transformers import BertConfig

    return BertConfig(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1,
                      num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                      **kwargs)


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Folders of a tiny encoder, cross-encoder and NLI classifier (random weights)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertForSequenceClassification, BertModel

    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("tiny_models")
    tokenizer, vocab_size = _tiny_tokenizer()
    paths = {}
    nli_labels = {0: "entailment", 1: "neutral", 2: "contradiction"}
    for name, model in {
        "encoder": BertModel(_bert_config(vocab_size)),
        "cross_encoder": BertForSequenceClassification(_bert_config(vocab_size, num_labels=1)),
        "nli": BertForSequenceClassification(_bert_config(
            vocab_size, num_labels=3, id2label=nli_labels,
            label2id={v: k for k, v in nli_labels.items()})),
    }.items():
        path = root / name
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        paths[name] = str(path)
    return paths
