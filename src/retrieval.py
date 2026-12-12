"""Sparse retrieval (BM25) over the processed corpora.

The retriever works on any corpus in the shared format of ``src.preprocessing``, so the same
code is used for SciFact (one document = one abstract) and Climate-FEVER (one document = one
evidence sentence).

Usage, from the repository root::

    python -m src.retrieval --config configs/bm25.yaml

For each dataset and split of the config, this ranks the corpus for every claim, writes the
rankings (``runs/<dataset>_<split>.jsonl``, used later by the re-ranker and the verifier) and
the retrieval metrics (``<dataset>_<split>.json``) to the output folder of the config.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from src.evaluation import gold_doc_ids, retrieval_metrics
from src.preprocessing import PROCESSED_DIR, ROOT, read_jsonl, write_jsonl

# A short list of very common English words. We keep it small on purpose: scientific claims
# often depend on words like "no", "not", "increase" or "decrease", so these are NOT here.
STOPWORDS = frozenset("""
a an and are as at be been being by for from has have had in into is it its of on or that
the their there these this those to was were which with will would can could may might
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase the text and split it into alphanumeric tokens.

    Hyphens and other symbols split a word ("IL-6" -> "il", "6"), which is fine for BM25
    because the two parts still match the same parts in the documents.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def passage_text(passage: dict[str, Any], use_title: bool = True) -> str:
    """The text that is indexed for one passage: optionally its title, then its sentences."""
    parts = ([passage["title"]] if use_title else []) + list(passage["sentences"])
    return " ".join(parts)


class BM25Retriever:
    """BM25 (Okapi) ranking of a corpus in the shared format.

    Args:
        corpus: passages with ``doc_id``, ``title`` and ``sentences``.
        k1: term frequency saturation.
        b: length normalisation (0 = none, 1 = full).
        use_title: index the title together with the sentences.
        remove_stopwords: drop the words of ``STOPWORDS`` from documents and queries.
    """

    def __init__(
        self,
        corpus: Iterable[dict[str, Any]],
        k1: float = 0.9,
        b: float = 0.4,
        use_title: bool = True,
        remove_stopwords: bool = True,
    ) -> None:
        corpus = list(corpus)
        if not corpus:
            raise ValueError("the corpus is empty")
        self.doc_ids = [p["doc_id"] for p in corpus]
        self.remove_stopwords = remove_stopwords
        tokenized = [tokenize(passage_text(p, use_title), remove_stopwords) for p in corpus]
        # Empty documents would break rank_bm25 (division by zero in the average length).
        tokenized = [toks or ["<empty>"] for toks in tokenized]
        self.bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document of the corpus for the query."""
        return self.bm25.get_scores(tokenize(query, self.remove_stopwords))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """The ``k`` best documents for the query, as (doc_id, score), best first.

        Ties are broken by corpus order, so the result is always the same.
        """
        scores = self.scores(query)
        k = min(k, len(scores))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]


def run(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run BM25 for every dataset and split of the config and save runs and metrics.

    Returns:
        "<dataset>_<split>" -> metrics.
    """
    out_dir = ROOT / config["output_dir"]
    ks = list(config["ks"])
    depth = max(int(config["depth"]), max(ks))
    bm25_cfg = config["bm25"]
    all_metrics: dict[str, dict[str, Any]] = {}

    for dataset in config["datasets"]:
        corpus = read_jsonl(PROCESSED_DIR / dataset / "corpus.jsonl")
        start = time.perf_counter()
        retriever = BM25Retriever(corpus, k1=bm25_cfg["k1"], b=bm25_cfg["b"],
                                  use_title=config["use_title"],
                                  remove_stopwords=config["remove_stopwords"])
        index_seconds = time.perf_counter() - start

        for split in config["splits"]:
            claims = read_jsonl(PROCESSED_DIR / dataset / f"claims_{split}.jsonl")
            start = time.perf_counter()
            run_rows = []
            for claim in claims:
                hits = retriever.search(claim["claim"], k=depth)
                run_rows.append({"id": claim["id"], "label": claim["label"],
                                 "doc_ids": [d for d, _ in hits],
                                 "scores": [round(s, 4) for _, s in hits]})
            search_seconds = time.perf_counter() - start

            # Retrieval is only evaluated on claims that have gold evidence.
            evaluated = [(r["doc_ids"], gold_doc_ids(c)) for r, c in zip(run_rows, claims)
                         if c["evidence"]]
            metrics = retrieval_metrics([r for r, _ in evaluated], [g for _, g in evaluated], ks)
            metrics.update({
                "dataset": dataset, "split": split, "retriever": "bm25",
                "n_claims": len(claims), "n_corpus": len(corpus), "depth": depth,
                "config": {"k1": bm25_cfg["k1"], "b": bm25_cfg["b"],
                           "use_title": config["use_title"],
                           "remove_stopwords": config["remove_stopwords"]},
                "index_seconds": round(index_seconds, 2),
                "ms_per_query": round(1000 * search_seconds / max(len(claims), 1), 2),
            })

            name = f"{dataset}_{split}"
            write_jsonl(out_dir / "runs" / f"{name}.jsonl", run_rows)
            (out_dir / f"{name}.json").write_text(json.dumps(metrics, indent=1) + "\n",
                                                  encoding="utf-8")
            all_metrics[name] = metrics
            print(format_metrics(name, metrics, ks))
    return all_metrics


def format_metrics(name: str, metrics: dict[str, Any], ks: list[int]) -> str:
    """One readable line per dataset and split."""
    recall = "  ".join(f"R@{k} {metrics[f'recall@{k}']:.3f}" for k in ks)
    return (f"[{name}] {metrics['n_evaluated']} claims  MRR {metrics['mrr']:.3f}  {recall}  "
            f"({metrics['ms_per_query']} ms/query)")


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML config file."""
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "bm25.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
