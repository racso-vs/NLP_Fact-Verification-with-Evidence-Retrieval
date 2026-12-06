"""Preprocessing for SciFact and Climate-FEVER.

Both datasets are converted to ONE shared schema (see ROADMAP.md, section 2.0), so that the
retrieval and verification code never has to know which dataset it is working on.

Claim line (``claims_<split>.jsonl``)::

    {"id": "scifact-123", "dataset": "scifact", "claim": "...", "label": "SUPPORTS",
     "evidence": [{"doc_id": "4983", "sent_ids": [2, 5]}]}

Corpus line (``corpus.jsonl``)::

    {"doc_id": "4983", "title": "...", "sentences": ["...", "..."]}

Usage, from the repository root::

    python -m src.preprocessing                  # both datasets
    python -m src.preprocessing scifact          # one dataset
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, TypedDict

SEED = 42
LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


class EvidenceRef(TypedDict):
    """A pointer to the evidence sentences of one document."""

    doc_id: str
    sent_ids: list[int]


class _ClaimRequired(TypedDict):
    id: str
    dataset: str
    claim: str
    label: str
    evidence: list[EvidenceRef]


class Claim(_ClaimRequired, total=False):
    """A claim in the shared schema. ``cited_doc_ids`` is optional (SciFact only)."""

    cited_doc_ids: list[str]


class Passage(TypedDict):
    """One retrievable document of the corpus."""

    doc_id: str
    title: str
    sentences: list[str]


# ---------------------------------------------------------------------------------------
# Shared helpers (already implemented: use them, do not duplicate them)
# ---------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file into a list of dicts."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write dicts to a JSON-lines file, creating parent folders if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_claim(claim: dict[str, Any]) -> None:
    """Raise ``ValueError`` if a claim does not follow the shared schema."""
    required = ("id", "dataset", "claim", "label", "evidence")
    missing = [k for k in required if k not in claim]
    if missing:
        raise ValueError(f"claim {claim.get('id')!r} is missing fields: {missing}")
    if claim["label"] not in LABELS:
        raise ValueError(f"claim {claim['id']!r} has an unknown label {claim['label']!r}")
    if claim["label"] == "NOT_ENOUGH_INFO" and claim["evidence"]:
        raise ValueError(f"claim {claim['id']!r}: NOT_ENOUGH_INFO must have no evidence")
    if claim["label"] != "NOT_ENOUGH_INFO" and not claim["evidence"]:
        raise ValueError(f"claim {claim['id']!r}: {claim['label']} needs evidence")
    for ref in claim["evidence"]:
        if not isinstance(ref.get("doc_id"), str) or not ref.get("sent_ids"):
            raise ValueError(f"claim {claim['id']!r}: bad evidence reference {ref!r}")


def stratified_split(
    items: list[dict[str, Any]],
    fractions: dict[str, float],
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """Split items into named splits, keeping the label proportions in each split.

    Args:
        items: dicts with at least ``id`` and ``label`` keys.
        fractions: split name -> fraction, summing to 1 (e.g. ``{"train": .8, "val": .2}``).
        seed: random seed (same seed, same split).

    Returns:
        split name -> list of items. Every item appears in exactly one split.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_label[item["label"]].append(item)

    names = list(fractions)
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    rng = random.Random(seed)
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda x: str(x["id"]))  # deterministic order
        rng.shuffle(group)
        start, cumulative = 0, 0.0
        for i, name in enumerate(names):
            cumulative += fractions[name]
            end = len(group) if i == len(names) - 1 else round(cumulative * len(group))
            splits[name].extend(group[start:end])
            start = end
    return splits


def check_no_leak(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Raise ``ValueError`` if a claim id or a claim text appears in two splits."""
    seen_ids: dict[str, str] = {}
    seen_texts: dict[str, str] = {}
    for name, claims in splits.items():
        for c in claims:
            key = str(c["id"])
            text = " ".join(c["claim"].lower().split())
            if key in seen_ids and seen_ids[key] != name:
                raise ValueError(f"id {key!r} is in both {seen_ids[key]!r} and {name!r}")
            if text in seen_texts and seen_texts[text] != name:
                raise ValueError(f"same claim text in {seen_texts[text]!r} and {name!r}: {text[:60]!r}")
            seen_ids[key], seen_texts[text] = name, name


def save_splits(path: Path, splits: dict[str, list[dict[str, Any]]]) -> None:
    """Save the claim ids of each split to a small JSON file (this file IS committed)."""
    ids = {name: sorted(str(c["id"]) for c in claims) for name, claims in splits.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ids, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Dataset builders (to implement)
# ---------------------------------------------------------------------------------------
def build_scifact(
    raw_dir: Path = RAW_DIR / "scifact",
    out_dir: Path = PROCESSED_DIR / "scifact",
    seed: int = SEED,
) -> dict[str, list[Claim]]:
    """Convert SciFact to the shared schema and write it to ``out_dir``.  (OSCAR)

    Raw format (checked on the downloaded files):
      * ``corpus.jsonl``: ``doc_id`` (int), ``title``, ``abstract`` (list of sentences),
        ``structured`` (bool).
      * ``claims_*.jsonl``: ``id`` (int), ``claim``, ``evidence`` ({doc_id (str): [{"sentences":
        [int, ...], "label": "SUPPORT" | "CONTRADICT"}]}), ``cited_doc_ids`` ([int]).
      * ``claims_test.jsonl`` has NO labels: do not use it.

    TODO:
      1. Load the corpus and write ``corpus.jsonl`` (doc_id as a string, ``abstract`` ->
         ``sentences``).
      2. Map labels: SUPPORT -> SUPPORTS, CONTRADICT -> REFUTES, empty evidence ->
         NOT_ENOUGH_INFO. Decide what to do when one claim has several evidence documents
         (can their labels disagree? check it and document what you find).
      3. Build one ``EvidenceRef`` per evidence document. Keep ``cited_doc_ids`` as strings
         (all 304 NOT_ENOUGH_INFO claims of the train file have some: they are useful hard
         negatives later).
      4. Splits: official train -> ``stratified_split`` into train/val (80/20),
         official dev -> test. Call ``validate_claim`` on every claim and ``check_no_leak``
         on the splits.
      5. Write ``claims_train/val/test.jsonl`` and ``splits.json`` (``save_splits``).

    Returns:
        split name ("train", "val", "test") -> claims.
    """
    raise NotImplementedError("build_scifact: to be implemented (Oscar)")


def build_climate_fever(
    raw_dir: Path = RAW_DIR / "climate_fever",
    out_dir: Path = PROCESSED_DIR / "climate_fever",
    seed: int = SEED,
) -> dict[str, list[Claim]]:
    """Convert Climate-FEVER to the shared schema and write it to ``out_dir``.  (LOUIS)

    Raw format (checked on the downloaded file): one line per claim with ``claim_id`` (str),
    ``claim``, ``claim_label`` (int), ``split`` (always "test": ignore it) and ``evidences``
    (always 5 items). Each evidence has ``evidence_id`` ("<article>:<sentence number>"),
    ``article``, ``evidence`` (the sentence), ``evidence_label`` (int), ``entropy``, ``votes``.

    Label codes seen in the data: 0 = SUPPORTS, 1 = REFUTES, 2 = NOT_ENOUGH_INFO,
    3 = DISPUTED (check against the dataset card on Hugging Face).

    TODO:
      1. Build the corpus from the evidence sentences: one passage per unique ``evidence_id``
         (``doc_id`` = evidence_id, ``title`` = article, ``sentences`` = [text]). Deduplicate.
      2. Gold evidence of a claim = its evidences whose own ``evidence_label`` is SUPPORTS or
         REFUTES, as ``{"doc_id": evidence_id, "sent_ids": [0]}``.
      3. Claim label from ``claim_label``. DISPUTED claims: write them to a separate file
         ``claims_disputed.jsonl`` (for the error analysis) and keep them out of the splits.
      4. Check ``validate_claim``: a SUPPORTS/REFUTES claim must end up with at least one gold
         evidence. If not, decide what to do and document it.
      5. Splits 80/10/10 with ``stratified_split``, then ``check_no_leak``.
      6. Write ``corpus.jsonl``, ``claims_train/val/test.jsonl`` and ``splits.json``.

    Returns:
        split name ("train", "val", "test") -> claims.
    """
    raise NotImplementedError("build_climate_fever: to be implemented (Louis)")


BUILDERS = {"scifact": build_scifact, "climate_fever": build_climate_fever}


def main(argv: list[str]) -> None:
    """Run the builders named in ``argv`` (all of them if empty)."""
    for name in argv or list(BUILDERS):
        if name not in BUILDERS:
            raise SystemExit(f"unknown dataset {name!r}; choose from {sorted(BUILDERS)}")
        try:
            splits = BUILDERS[name]()
        except NotImplementedError as err:
            print(f"[{name}] skipped: {err}")
            continue
        print(f"[{name}] " + ", ".join(f"{k}: {len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
