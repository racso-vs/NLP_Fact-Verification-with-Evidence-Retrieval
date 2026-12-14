"""Dense retrieval with a sentence-embedding model (bi-encoder).

Claims and passages are embedded separately, the embeddings are L2-normalised, so the dot
product is the cosine similarity. The passage embeddings are computed once and can be cached
on disk (``.npy``), because encoding the corpus is the slow part.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from src.retrieval import passage_text


class Encoder(Protocol):
    """Anything that turns texts into one embedding per text (rows of a 2-D array)."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Wrapper around ``sentence_transformers.SentenceTransformer``.

    Args:
        model_name: Hugging Face id or local folder of the model.
        device: "cpu", "cuda", "mps" (see ``src.utils.get_device``).
        batch_size: texts per forward pass.
        max_seq_length: longer texts are truncated (abstracts are often longer than this).
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 64,
                 max_seq_length: int | None = 256) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, only if used

        self.model = SentenceTransformer(model_name, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.model_name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size,
                                 convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 1000)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class DenseRetriever:
    """Cosine-similarity search over a precomputed matrix of passage embeddings.

    Args:
        corpus: passages in the shared format.
        encoder: object with ``encode(texts) -> array``.
        use_title: embed the title together with the sentences.
        query_prefix / passage_prefix: text added before queries / passages (some models,
            like BGE or E5, are trained with such instructions).
        cache_path: ``.npy`` file for the passage embeddings. If it exists and matches the
            corpus size it is loaded instead of encoding again.
    """

    def __init__(
        self,
        corpus: Iterable[dict[str, Any]],
        encoder: Encoder,
        use_title: bool = True,
        query_prefix: str = "",
        passage_prefix: str = "",
        cache_path: str | Path | None = None,
    ) -> None:
        corpus = list(corpus)
        if not corpus:
            raise ValueError("the corpus is empty")
        self.doc_ids = [p["doc_id"] for p in corpus]
        self.encoder = encoder
        self.query_prefix = query_prefix

        cache = Path(cache_path) if cache_path else None
        embeddings = None
        if cache is not None and cache.exists():
            loaded = np.load(cache)
            if loaded.shape[0] == len(corpus):
                embeddings = loaded
        if embeddings is None:
            texts = [passage_prefix + passage_text(p, use_title) for p in corpus]
            embeddings = _normalise(encoder.encode(texts))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, embeddings)
        self.embeddings = _normalise(embeddings)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return _normalise(self.encoder.encode([self.query_prefix + q for q in queries]))

    def search_many(self, queries: Sequence[str], k: int = 10) -> list[list[tuple[str, float]]]:
        """Top ``k`` passages for each query, as (doc_id, cosine), best first."""
        if not queries:
            return []
        scores = self.encode_queries(queries) @ self.embeddings.T
        k = min(k, scores.shape[1])
        results = []
        for row in scores:
            top = np.argsort(-row, kind="stable")[:k]
            results.append([(self.doc_ids[i], float(row[i])) for i in top])
        return results

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        return self.search_many([query], k)[0]
