"""Claim verification: an NLI model reads (evidence, claim) pairs, then the per-evidence
predictions are aggregated into one label for the claim.

Main pieces:
  * ``NLIModel``: a Hugging Face sequence classifier trained on NLI (zero-shot) or
    fine-tuned by ``src.train_verifier``. Its outputs are always returned in OUR label order
    ``LABELS = (SUPPORTS, REFUTES, NOT_ENOUGH_INFO)``, whatever the order of the model.
  * ``CachedNLI``: keeps every computed probability in a JSON-lines file, so an ablation that
    looks at the same (evidence, claim) pair again costs nothing.
  * ``build_units``: turns retrieved documents into evidence units (whole passages, or
    sentences, which is better for the long SciFact abstracts).
  * ``aggregate``: the rules that combine the unit predictions (max, mean, vote).
  * ``LearnedAggregator``: a small logistic regression on top of the unit predictions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from src.preprocessing import LABELS
from src.retrieval import tokenize

SUPPORTS, REFUTES, NEI = 0, 1, 2  # indices in LABELS
AGGREGATIONS = ("max", "mean", "vote")

# Names that NLI models use for their classes, mapped to our labels.
_NAME_TO_LABEL = {
    "entailment": "SUPPORTS", "entails": "SUPPORTS", "supports": "SUPPORTS", "support": "SUPPORTS",
    "contradiction": "REFUTES", "contradicts": "REFUTES", "refutes": "REFUTES",
    "contradict": "REFUTES",
    "neutral": "NOT_ENOUGH_INFO", "not_enough_info": "NOT_ENOUGH_INFO", "nei": "NOT_ENOUGH_INFO",
    "not enough info": "NOT_ENOUGH_INFO",
}


def label_order(id2label: dict[Any, str]) -> list[int]:
    """For each of our labels, the index of the matching output of the model.

    Raises ``ValueError`` if the model does not have exactly the three NLI classes (for
    example a 2-class "entailment / not_entailment" model cannot predict REFUTES).
    """
    found: dict[str, int] = {}
    for idx, name in id2label.items():
        label = _NAME_TO_LABEL.get(str(name).strip().lower())
        if label is None:
            raise ValueError(f"unknown class name {name!r} in the model (id2label={id2label})")
        found[label] = int(idx)
    missing = [lab for lab in LABELS if lab not in found]
    if missing or len(id2label) != 3:
        raise ValueError(f"the model must have 3 NLI classes, missing {missing} (id2label={id2label})")
    return [found[lab] for lab in LABELS]


def encode_pairs(tokenizer: Any, premises: Sequence[str], hypotheses: Sequence[str],
                 max_length: int) -> Any:
    """Tokenize (evidence, claim) pairs as torch tensors.

    Only the evidence is truncated, so the claim is always read in full. If a claim is
    longer than ``max_length`` on its own, this is impossible, and both texts are truncated
    instead (it can happen with a very long claim typed in the demo).
    """
    kwargs = {"padding": True, "max_length": max_length, "return_tensors": "pt"}
    try:
        return tokenizer(list(premises), list(hypotheses), truncation="only_first", **kwargs)
    except Exception:
        return tokenizer(list(premises), list(hypotheses), truncation="longest_first", **kwargs)


class PairClassifier(Protocol):
    """Anything that gives P(SUPPORTS, REFUTES, NOT_ENOUGH_INFO) for (premise, hypothesis) pairs."""

    name: str

    def predict_proba(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...


class NLIModel:
    """A Hugging Face NLI classifier used as a verifier.

    The evidence is the premise and the claim is the hypothesis. Truncation only cuts the
    premise (``only_first``), so the claim is always read in full.

    Args:
        model_name: Hugging Face id or local checkpoint folder.
        device: "cpu", "cuda" or "mps".
        max_length: tokens per pair.
        batch_size: pairs per forward pass.
        fp16: half precision on cuda (about 2x faster, no accuracy loss for inference).
    """

    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 256,
                 batch_size: int = 32, fp16: bool = True) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # float32 everywhere (the base checkpoint is stored in float16); on cuda, autocast
        # gives the half precision speed.
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).float()
        self.order = label_order(self.model.config.id2label)
        self.model.to(device).eval()
        self.autocast = fp16 and device == "cuda"
        self._torch = torch

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def predict_proba(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        torch = self._torch
        out = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start: start + self.batch_size]
            enc = encode_pairs(self.tokenizer, [p for p, _ in batch], [h for _, h in batch],
                               self.max_length).to(self.device)
            with torch.no_grad(), torch.autocast("cuda", enabled=self.autocast):
                logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1)[:, self.order].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)


class CachedNLI:
    """Wraps a classifier and stores every probability in a JSON-lines file.

    The key is a hash of (model name, premise, hypothesis), so the cache is shared by all the
    scripts and is never wrong after a model change.
    """

    def __init__(self, model: PairClassifier, cache_path: str | Path | None = None) -> None:
        self.model = model
        self.name = model.name
        self.path = Path(cache_path) if cache_path else None
        self.cache: dict[str, list[float]] = {}
        if self.path and self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.cache[row["k"]] = row["p"]
        self.n_computed = 0

    def _key(self, premise: str, hypothesis: str) -> str:
        return hashlib.sha1(f"{self.name}\t{premise}\t{hypothesis}".encode()).hexdigest()

    def predict_proba(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        keys = [self._key(p, h) for p, h in pairs]
        todo = sorted({i for i, k in enumerate(keys) if k not in self.cache},
                      key=lambda i: len(pairs[i][0]))  # similar lengths -> less padding
        unique: dict[str, int] = {}
        for i in todo:
            unique.setdefault(keys[i], i)
        if unique:
            idx = list(unique.values())
            probs = self.model.predict_proba([pairs[i] for i in idx])
            if not np.isfinite(probs).all():
                raise ValueError(f"{self.name} gives NaN probabilities: the checkpoint is broken")
            new = {keys[i]: [round(float(x), 6) for x in row] for i, row in zip(idx, probs)}
            self.cache.update(new)
            self.n_computed += len(new)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    for k, p in new.items():
                        f.write(json.dumps({"k": k, "p": p}) + "\n")
        return np.array([self.cache[k] for k in keys], dtype=np.float32).reshape(-1, 3)


# ---------------------------------------------------------------------------------------
# Evidence units
# ---------------------------------------------------------------------------------------
def select_sentences(claim: str, sentences: Sequence[str], m: int | None) -> list[int]:
    """Indices of the ``m`` sentences that share the most words with the claim, in text order.

    Used to keep the number of NLI calls small for long abstracts. ``m=None`` keeps all.
    """
    if m is None or len(sentences) <= m:
        return list(range(len(sentences)))
    claim_words = set(tokenize(claim))
    overlap = [len(claim_words & set(tokenize(s))) for s in sentences]
    best = sorted(range(len(sentences)), key=lambda i: (-overlap[i], i))[:m]
    return sorted(best)


def build_units(
    claim: str,
    ranking: Sequence[tuple[str, float]],
    corpus_by_id: dict[str, dict[str, Any]],
    k: int = 5,
    unit: str = "sentence",
    max_sentences: int | None = 5,
    use_title: bool = False,
    required_sentences: dict[str, set[int]] | None = None,
) -> list[dict[str, Any]]:
    """Evidence units from the ``k`` first documents of a ranking.

    Args:
        unit: "sentence" (one unit per selected sentence) or "passage" (one unit per
            document, the model truncates it if it is too long).
        max_sentences: sentences kept per document in sentence mode (see ``select_sentences``).
        use_title: put the title before the text (useful for the Wikipedia sentences of
            Climate-FEVER, whose title is the article name).
        required_sentences: doc_id -> sentence ids that are always kept in sentence mode, on
            top of the ``max_sentences`` selected ones. The oracle setting passes the gold
            sentences here: without it, the word-overlap selection can drop them (it keeps
            only about 72% of the SciFact gold sentences), and the "oracle" would not be
            an upper bound.

    Returns:
        dicts with ``doc_id``, ``sent_ids``, ``text``, ``rank`` (of the document) and
        ``retrieval_score``.
    """
    if unit not in ("sentence", "passage"):
        raise ValueError(f"unit must be 'sentence' or 'passage', not {unit!r}")
    units = []
    for rank, (doc_id, score) in enumerate(ranking[:k], start=1):
        doc = corpus_by_id[doc_id]
        prefix = f"{doc['title']}. " if use_title and doc.get("title") else ""
        base = {"doc_id": doc_id, "rank": rank, "retrieval_score": float(score)}
        if unit == "passage":
            units.append({**base, "sent_ids": list(range(len(doc["sentences"]))),
                          "text": prefix + " ".join(doc["sentences"])})
        else:
            keep = set(select_sentences(claim, doc["sentences"], max_sentences))
            keep |= {i for i in (required_sentences or {}).get(doc_id, set())
                     if 0 <= i < len(doc["sentences"])}
            for i in sorted(keep):
                units.append({**base, "sent_ids": [i], "text": prefix + doc["sentences"][i]})
    return units


def gold_sentences(claim: dict[str, Any]) -> dict[str, set[int]]:
    """doc_id -> gold sentence ids of a claim (empty for NOT_ENOUGH_INFO)."""
    return {ref["doc_id"]: set(ref["sent_ids"]) for ref in claim["evidence"]}


def oracle_ranking(claim: dict[str, Any], ranking: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """Gold documents first (upper bound for verification), then the retrieved ones.

    For a NOT_ENOUGH_INFO claim there is no gold evidence, so this is the retrieved ranking:
    the verifier still has to decide that the passages do not answer the claim.
    """
    gold = [ref["doc_id"] for ref in claim["evidence"]]
    rest = [(d, s) for d, s in ranking if d not in set(gold)]
    return [(d, 1.0) for d in gold] + list(rest)


# ---------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------
def aggregate(probs: np.ndarray, rule: str = "max", threshold: float = 0.5) -> tuple[int, np.ndarray, list[int]]:
    """Combine the unit probabilities into one claim prediction.

    Args:
        probs: shape (n_units, 3), columns in ``LABELS`` order.
        rule:
          * ``max``: the unit with the strongest SUPPORTS or REFUTES probability decides,
            if this probability is at least ``threshold``; otherwise NOT_ENOUGH_INFO.
          * ``mean``: average of the units; SUPPORTS / REFUTES only if its mean probability
            is at least ``threshold`` and is the largest of the two.
          * ``vote``: each unit votes for its most likely label; NOT_ENOUGH_INFO votes are
            ignored; the majority of SUPPORTS vs REFUTES wins (tie: larger total probability);
            NOT_ENOUGH_INFO if nobody voted or the winning share is below ``threshold``.
        threshold: the decision threshold, tuned on the validation split.

    Returns:
        (label index, claim-level probabilities (3,), indices of the units that justify
        the label, best first; empty for NOT_ENOUGH_INFO).
    """
    if rule not in AGGREGATIONS:
        raise ValueError(f"unknown aggregation {rule!r}; choose from {AGGREGATIONS}")
    probs = np.asarray(probs, dtype=np.float32).reshape(-1, 3)
    if len(probs) == 0:
        return NEI, np.array([0.0, 0.0, 1.0], dtype=np.float32), []

    def evidence_for(label: int) -> list[int]:
        # Units that predict this label, most confident first (at most 3). If no unit
        # predicts it on its own (possible with "mean"), the single best unit for it.
        order = np.argsort(-probs[:, label], kind="stable")
        chosen = [int(i) for i in order if probs[i].argmax() == label][:3]
        return chosen or [int(order[0])]

    if rule == "max":
        strength = probs[:, [SUPPORTS, REFUTES]].max(axis=1)
        best = int(strength.argmax())
        claim_probs = probs[best].copy()
        label = SUPPORTS if probs[best, SUPPORTS] >= probs[best, REFUTES] else REFUTES
        if strength[best] < threshold:
            return NEI, claim_probs, []
        return label, claim_probs, evidence_for(label)

    if rule == "mean":
        claim_probs = probs.mean(axis=0)
        label = SUPPORTS if claim_probs[SUPPORTS] >= claim_probs[REFUTES] else REFUTES
        if claim_probs[label] < threshold:
            return NEI, claim_probs, []
        return label, claim_probs, evidence_for(label)

    # vote
    votes = probs.argmax(axis=1)
    n_s, n_r = int((votes == SUPPORTS).sum()), int((votes == REFUTES).sum())
    counts = np.array([n_s, n_r, int((votes == NEI).sum())], dtype=np.float32)
    claim_probs = counts / counts.sum()
    if n_s + n_r == 0:
        return NEI, claim_probs, []
    if n_s != n_r:
        label = SUPPORTS if n_s > n_r else REFUTES
    else:
        label = SUPPORTS if probs[:, SUPPORTS].sum() >= probs[:, REFUTES].sum() else REFUTES
    if max(n_s, n_r) / (n_s + n_r) < threshold:
        return NEI, claim_probs, []
    return label, claim_probs, evidence_for(label)


def tune_threshold(
    unit_probs: Sequence[np.ndarray], gold: Sequence[int], rule: str,
    grid: Iterable[float] | None = None,
) -> tuple[float, list[dict[str, float]]]:
    """Threshold with the best macro-F1 on these (validation) claims.

    The default grid goes from 0.3 to 0.95. For ``mean`` it also has smaller values: most of
    the sentences read are neutral, so the average of SUPPORTS or REFUTES is always low.
    """
    from src.evaluation import classification_metrics

    if grid is None:
        grid = np.round(np.arange(0.3, 0.96, 0.05), 2)
        if rule == "mean":
            grid = np.concatenate([np.round(np.arange(0.02, 0.3, 0.02), 2), grid])

    curve = []
    for t in grid:
        pred = [aggregate(p, rule, float(t))[0] for p in unit_probs]
        m = classification_metrics([LABELS[g] for g in gold], [LABELS[p] for p in pred])
        curve.append({"threshold": float(t), "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]})
    best = max(curve, key=lambda c: (c["macro_f1"], c["accuracy"], -abs(c["threshold"] - 0.5)))
    return best["threshold"], curve


def unit_features(probs: np.ndarray, units: Sequence[dict[str, Any]]) -> np.ndarray:
    """Fixed-size features of a claim for the learned aggregator."""
    probs = np.asarray(probs, dtype=np.float32).reshape(-1, 3)
    if len(probs) == 0:
        return np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    first = [i for i, u in enumerate(units) if u["rank"] == 1] or [0]
    votes = probs.argmax(axis=1)
    return np.concatenate([
        probs.max(axis=0), probs.mean(axis=0), probs[first].max(axis=0),
        [(votes == SUPPORTS).mean(), (votes == REFUTES).mean(), np.log1p(len(probs))],
    ]).astype(np.float32)


class LearnedAggregator:
    """Multinomial logistic regression on ``unit_features`` (fit on the validation split)."""

    def __init__(self, c: float = 1.0, seed: int = 42) -> None:
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced",
                                      random_state=seed)

    def fit(self, features: np.ndarray, gold: Sequence[int]) -> "LearnedAggregator":
        self.clf.fit(np.asarray(features), np.asarray(gold))
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Probabilities in LABELS order, even if a class was missing at fit time."""
        raw = self.clf.predict_proba(np.atleast_2d(features))
        out = np.zeros((raw.shape[0], 3), dtype=np.float32)
        out[:, self.clf.classes_] = raw
        return out
