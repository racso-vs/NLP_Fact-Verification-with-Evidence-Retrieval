"""Fine-tune an NLI model as a claim verifier on (evidence, claim) pairs.

Usage, from the repository root::

    python -m src.train_verifier --config configs/verifier.yaml

How the training pairs are built (``build_pairs``), for every training claim:
  * SUPPORTS / REFUTES claims: each gold evidence sentence (or the gold passage) with the
    claim label;
  * NOT_ENOUGH_INFO pairs: sentences that do not verify the claim, from (a) the other
    sentences of the gold abstracts, (b) the cited documents of SciFact that are not gold, and
    (c) the top BM25 documents that are not gold. These "hard negatives" teach the model to
    say NOT_ENOUGH_INFO when a passage is on the topic but does not answer the claim.

The model starts from an NLI checkpoint, so its classification head already means
entailment / neutral / contradiction; we keep it and only map our labels to its classes.
With ``lora.enabled: true`` only LoRA adapters are trained (Hu et al., 2022), then they are
merged into the model, so the saved checkpoint is used exactly like a fully fine-tuned one.

Outputs: the best checkpoint (by macro-F1 on the validation pairs) in
``<output_dir>/<run_name>/`` and a log in ``<log_dir>/<run_name>.json``.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluation import classification_metrics
from src.preprocessing import LABELS, PROCESSED_DIR, ROOT, read_jsonl
from src.retrieval import BM25Retriever
from src.utils import get_device, load_config, set_seed, timer, write_json
from src.verification import encode_pairs, label_order, select_sentences

Pair = tuple[str, str, int]  # (premise = evidence, hypothesis = claim, index in LABELS)


def use_title_for(value: bool | dict[str, bool], dataset: str) -> bool:
    """``use_title`` can be one bool or one bool per dataset in the configs."""
    return bool(value.get(dataset, False)) if isinstance(value, dict) else bool(value)


def build_pairs(
    claims: Sequence[dict[str, Any]],
    corpus_by_id: dict[str, dict[str, Any]],
    retriever: BM25Retriever | None,
    unit: str = "sentence",
    use_title: bool = False,
    bm25_docs: int = 2,
    sentences_per_doc: int = 2,
    gold_doc_other_sentences: int = 2,
    cited_docs: bool = True,
    seed: int = 42,
) -> list[Pair]:
    """Training pairs for the verifier (see the module docstring). Duplicates are removed."""
    rng = random.Random(seed)
    nei = LABELS.index("NOT_ENOUGH_INFO")
    pairs: list[Pair] = []
    seen: set[tuple[str, str]] = set()

    def text_of(doc_id: str, sent_ids: Sequence[int] | None) -> str:
        doc = corpus_by_id[doc_id]
        prefix = f"{doc['title']}. " if use_title and doc.get("title") else ""
        sents = doc["sentences"] if sent_ids is None else [doc["sentences"][i] for i in sent_ids]
        return prefix + " ".join(sents)

    def add(premise: str, claim: str, label: int) -> None:
        if premise.strip() and (premise, claim) not in seen:
            seen.add((premise, claim))
            pairs.append((premise, claim, label))

    def add_negative_doc(claim: dict[str, Any], doc_id: str, exclude: set[int]) -> None:
        sentences = corpus_by_id[doc_id]["sentences"]
        if unit == "passage":
            add(text_of(doc_id, None), claim["claim"], nei)
            return
        candidates = [i for i in range(len(sentences)) if i not in exclude]
        # the sentences that share the most words with the claim: the hardest negatives
        for j in select_sentences(claim["claim"], [sentences[i] for i in candidates],
                                  sentences_per_doc):
            add(text_of(doc_id, [candidates[j]]), claim["claim"], nei)

    for claim in claims:
        gold = {ref["doc_id"]: set(ref["sent_ids"]) for ref in claim["evidence"]}
        label = LABELS.index(claim["label"])
        for doc_id, sent_ids in gold.items():
            if unit == "passage":
                add(text_of(doc_id, None), claim["claim"], label)
                continue
            for i in sorted(sent_ids):
                add(text_of(doc_id, [i]), claim["claim"], label)
            # other sentences of a gold abstract: on topic, but not the rationale
            others = [i for i in range(len(corpus_by_id[doc_id]["sentences"])) if i not in sent_ids]
            for i in rng.sample(others, min(gold_doc_other_sentences, len(others))):
                add(text_of(doc_id, [i]), claim["claim"], nei)

        negatives: list[str] = []
        if cited_docs:
            negatives += [d for d in claim.get("cited_doc_ids", []) if d not in gold and d in corpus_by_id]
        if retriever is not None and bm25_docs > 0:
            hits = retriever.search(claim["claim"], k=bm25_docs + len(gold) + len(negatives))
            negatives += [d for d, _ in hits if d not in gold and d not in negatives][:bm25_docs]
        for doc_id in negatives:
            add_negative_doc(claim, doc_id, exclude=set())
    return pairs


class PairDataset:
    """Minimal list-backed dataset for the torch DataLoader."""

    def __init__(self, pairs: Sequence[Pair], model_index: Sequence[int]) -> None:
        self.pairs = list(pairs)
        self.model_index = list(model_index)  # our label index -> model class index

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[str, str, int]:
        premise, hypothesis, label = self.pairs[i]
        return premise, hypothesis, self.model_index[label]


def predict_pairs(model: Any, tokenizer: Any, pairs: Sequence[Pair], order: Sequence[int],
                  device: str, max_length: int, batch_size: int) -> list[int]:
    """Our label index predicted for each pair."""
    import torch

    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start: start + batch_size]
            enc = encode_pairs(tokenizer, [p for p, _, _ in batch], [h for _, h, _ in batch],
                               max_length).to(device)
            logits = model(**enc).logits.float()[:, list(order)]
            preds += logits.argmax(dim=-1).tolist()
    return preds


def train(config: dict[str, Any], processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Fine-tune the verifier described by the config; returns the training log."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device(config.get("device", "auto"))
    tcfg, ncfg = config["training"], config.get("negatives", {})
    unit = config.get("unit", "sentence")

    def pairs_for(datasets: Sequence[str], split: str) -> list[Pair]:
        out: list[Pair] = []
        for dataset in datasets:
            corpus = read_jsonl(processed_dir / dataset / "corpus.jsonl")
            by_id = {p["doc_id"]: p for p in corpus}
            retriever = BM25Retriever(corpus) if ncfg.get("bm25_docs", 2) > 0 else None
            out += build_pairs(read_jsonl(processed_dir / dataset / f"claims_{split}.jsonl"),
                               by_id, retriever, unit=unit,
                               use_title=use_title_for(config.get("use_title", False), dataset),
                               bm25_docs=ncfg.get("bm25_docs", 2),
                               sentences_per_doc=ncfg.get("sentences_per_doc", 2),
                               gold_doc_other_sentences=ncfg.get("gold_doc_other_sentences", 2),
                               cited_docs=ncfg.get("cited_docs", True), seed=seed)
        return out

    train_pairs = pairs_for(config["train_datasets"], "train")
    val_pairs = pairs_for(config.get("val_datasets", config["train_datasets"]), "val")
    counts = Counter(LABELS[l] for _, _, l in train_pairs)
    print(f"train pairs: {len(train_pairs)} {dict(counts)}, val pairs: {len(val_pairs)}")

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    # The base checkpoint is stored in float16 and recent transformers versions keep that type.
    # Training must be in float32: in float16, AdamW's epsilon (1e-8) becomes 0 and every
    # weight is NaN after one step. On cuda, autocast below still gives the fp16/bf16 speed.
    model = AutoModelForSequenceClassification.from_pretrained(config["base_model"]).float()
    order = label_order(model.config.id2label)

    lora_cfg = config.get("lora", {}) or {}
    if lora_cfg.get("enabled"):
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=lora_cfg.get("r", 16), lora_alpha=lora_cfg.get("alpha", 32),
            lora_dropout=lora_cfg.get("dropout", 0.1),
            target_modules=lora_cfg.get("target_modules")))
    model.to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"device {device}, trainable parameters {n_trainable:,} / {n_total:,}")

    def collate(batch: list[tuple[str, str, int]]) -> dict[str, Any]:
        enc = encode_pairs(tokenizer, [p for p, _, _ in batch], [h for _, h, _ in batch],
                           tcfg.get("max_length", 256))
        enc["labels"] = torch.tensor([y for _, _, y in batch])
        return enc

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(PairDataset(train_pairs, order), batch_size=tcfg.get("batch_size", 16),
                        shuffle=True, collate_fn=collate, generator=generator)

    weight = None
    if tcfg.get("class_weights", True):
        # inverse frequency, in the model's class order, normalised to mean 1
        freq = np.array([counts.get(LABELS[i], 0) for i in range(3)], dtype=np.float64) + 1.0
        ours = len(train_pairs) / (3 * freq)
        w = np.zeros(3)
        for our_idx, model_idx in enumerate(order):
            w[model_idx] = ours[our_idx]
        weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    accum = int(tcfg.get("grad_accum", 1))
    epochs = int(tcfg.get("epochs", 3))
    steps = math.ceil(len(loader) / accum) * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=float(tcfg.get("lr", 2e-5)),
                                  weight_decay=float(tcfg.get("weight_decay", 0.01)))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(tcfg.get("warmup_ratio", 0.1) * steps), steps)

    use_amp = bool(tcfg.get("fp16", True)) and device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    out_dir = ROOT / config.get("output_dir", "models/checkpoints") / config["run_name"]
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    log_every = max(len(loader) // 10, 1)
    started = time.perf_counter()
    with timer() as total:
        for epoch in range(1, epochs + 1):
            model.train()
            running, n_batches = 0.0, 0
            optimizer.zero_grad()
            for step, batch in enumerate(loader, start=1):
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("labels")
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(**batch).logits
                loss = loss_fn(logits.float(), labels) / accum
                scaler.scale(loss).backward()
                if step % accum == 0 or step == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                loss_value = loss.item() * accum
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"the loss is {loss_value} at epoch {epoch}, step {step}: "
                                       "training stopped, no checkpoint saved for this epoch")
                running += loss_value
                n_batches += 1
                if device == "mps" and step % 50 == 0:
                    torch.mps.empty_cache()  # the lengths change at every batch: give memory back
                if step % log_every == 0:
                    done = (epoch - 1) * len(loader) + step
                    elapsed = time.perf_counter() - started
                    left = elapsed / done * (epochs * len(loader) - done) / 60
                    print(f"epoch {epoch}/{epochs}, step {step}/{len(loader)}, "
                          f"loss {running / n_batches:.3f}, about {left:.0f} min left", flush=True)
            preds = predict_pairs(model, tokenizer, val_pairs, order, device,
                                  tcfg.get("max_length", 256), tcfg.get("eval_batch_size", 64))
            m = classification_metrics([LABELS[l] for _, _, l in val_pairs], [LABELS[p] for p in preds])
            history.append({"epoch": epoch, "train_loss": round(running / max(n_batches, 1), 4),
                            "val_pair_accuracy": m["accuracy"], "val_pair_macro_f1": m["macro_f1"]})
            print(history[-1])
            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                # with LoRA this saves only the adapter; it is merged once training is over
                model.save_pretrained(out_dir / "adapter" if lora_cfg.get("enabled") else out_dir)
                tokenizer.save_pretrained(out_dir)

    if lora_cfg.get("enabled"):
        from peft import PeftModel

        base = AutoModelForSequenceClassification.from_pretrained(config["base_model"]).float()
        merged = PeftModel.from_pretrained(base, out_dir / "adapter").merge_and_unload()
        merged.save_pretrained(out_dir)

    log = {"run_name": config["run_name"], "base_model": config["base_model"], "device": device,
           "checkpoint": str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir),
           "n_train_pairs": len(train_pairs), "train_label_counts": dict(counts),
           "n_val_pairs": len(val_pairs), "trainable_parameters": n_trainable,
           "total_parameters": n_total, "best_val_pair_macro_f1": best_f1,
           "minutes": round(total["seconds"] / 60, 2), "history": history, "config": config}
    write_json(ROOT / config.get("log_dir", "results/training") / f"{config['run_name']}.json", log)
    return log


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the claim verifier")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "verifier.yaml")
    args = parser.parse_args(argv)
    train(load_config(args.config))


if __name__ == "__main__":
    main()
