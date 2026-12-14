"""Simple verification baselines that do not read any evidence.

* ``MajorityBaseline``: always the most frequent label of the training claims.
* ``ClaimOnlyBaseline``: TF-IDF of the claim + logistic regression. It never looks at the
  evidence, so whatever it gets right comes from words in the claims themselves (for example
  "not" for REFUTES). It tells us how much of the task can be "solved" without evidence,
  which is a known problem of FEVER-style datasets (Schuster et al., 2019).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence


class MajorityBaseline:
    def fit(self, claims: Sequence[dict[str, Any]]) -> "MajorityBaseline":
        counts = Counter(c["label"] for c in claims)
        self.label = max(sorted(counts), key=lambda lab: counts[lab])
        return self

    def predict(self, claims: Sequence[dict[str, Any]]) -> list[str]:
        return [self.label for _ in claims]


class ClaimOnlyBaseline:
    def __init__(self, seed: int = 42) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        )

    def fit(self, claims: Sequence[dict[str, Any]]) -> "ClaimOnlyBaseline":
        self.model.fit([c["claim"] for c in claims], [c["label"] for c in claims])
        return self

    def predict(self, claims: Sequence[dict[str, Any]]) -> list[str]:
        return list(self.model.predict([c["claim"] for c in claims]))
