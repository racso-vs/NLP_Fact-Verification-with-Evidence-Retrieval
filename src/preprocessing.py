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
import unicodedata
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


def claim_sort_key(claim: dict[str, Any]) -> tuple[str, int]:
    """Sort claims by dataset, then by the number in their id ("scifact-2" before
    "scifact-10"), so the claim files are in the same order as the raw files."""
    prefix, _, number = str(claim["id"]).rpartition("-")
    return prefix, int(number)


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
SCIFACT_LABELS = {"SUPPORT": "SUPPORTS", "CONTRADICT": "REFUTES"}


def _scifact_claim(row: dict[str, Any]) -> Claim:
    """Convert one raw SciFact claim to the shared schema.

    The raw ``evidence`` maps a doc id to a list of evidence *sets* (each set is a group of
    sentences that together justify the label). We keep one ``EvidenceRef`` per document,
    with the sorted union of the sentences of all its sets.
    """
    raw_labels = {ev["label"] for sets in row["evidence"].values() for ev in sets}
    unknown = raw_labels - SCIFACT_LABELS.keys()
    if unknown:
        raise ValueError(f"SciFact claim {row['id']} has unknown evidence labels: {sorted(unknown)}")
    labels = {SCIFACT_LABELS[lab] for lab in raw_labels}
    if len(labels) > 1:
        # Never happens in the released train/dev files (checked), but we stop rather than
        # pick one label silently if a new version of the data has such a claim.
        raise ValueError(f"SciFact claim {row['id']} has evidence with different labels: {labels}")
    label = labels.pop() if labels else "NOT_ENOUGH_INFO"

    evidence: list[EvidenceRef] = [
        {"doc_id": str(doc_id),
         "sent_ids": sorted({i for ev in sets for i in ev["sentences"]})}
        for doc_id, sets in sorted(row["evidence"].items(), key=lambda kv: int(kv[0]))
    ]
    claim: Claim = {
        "id": f"scifact-{row['id']}",
        "dataset": "scifact",
        "claim": normalize_text(row["claim"]),
        "label": label,
        "evidence": evidence,
        "cited_doc_ids": [str(d) for d in row.get("cited_doc_ids", [])],
    }
    validate_claim(claim)
    return claim


def _claim_key(claim: dict[str, Any]) -> str:
    """Text key used to detect duplicate claims (same as ``check_no_leak``)."""
    return " ".join(claim["claim"].lower().split())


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
      * ``claims_test.jsonl`` has NO labels: it is not used.

    Steps:
      1. Corpus: one passage per abstract (``doc_id`` as a string, ``abstract`` ->
         ``sentences``).
      2. Labels: SUPPORT -> SUPPORTS, CONTRADICT -> REFUTES, empty evidence ->
         NOT_ENOUGH_INFO.
      3. One ``EvidenceRef`` per evidence document; ``cited_doc_ids`` kept as strings.
      4. Splits: official train -> train/val (80/20, stratified), official dev -> test.
      5. Write ``corpus.jsonl``, ``claims_train/val/test.jsonl`` and ``splits.json``.

    Choices (checked on the data, see also the notebook):
      * No claim has evidence documents with different labels, so the claim label is the
        label of its evidence (the code raises if this ever changes).
      * A claim with several evidence sets in one document gets the union of their
        sentences: the shared schema has one list of sentences per document.
      * Duplicates: claims 85/86 and 89/90 of the official train have the same text (and the
        same label), so 86 and 90 are dropped. Claims 871 and 1291 of the train have the
        same text as dev claims 870 and 1292: they are dropped from the train, because the
        dev is our test set and must stay untouched.
      * ``cited_doc_ids`` (the documents cited next to the claim in the source paper) is kept
        for every claim, also NOT_ENOUGH_INFO ones: these are on-topic documents that do not
        verify the claim, i.e. useful hard negatives for retrieval and verification.

    Returns:
        split name ("train", "val", "test") -> claims.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)

    # 1. Corpus.
    corpus: list[Passage] = [
        {"doc_id": str(doc["doc_id"]), "title": normalize_text(doc["title"]),
         "sentences": [normalize_text(s) for s in doc["abstract"]]}
        for doc in read_jsonl(raw_dir / "corpus.jsonl")
    ]
    n_sentences = {p["doc_id"]: len(p["sentences"]) for p in corpus}

    # 2-3. Claims of the two labelled files.
    train_raw = [_scifact_claim(r) for r in read_jsonl(raw_dir / "claims_train.jsonl")]
    test = [_scifact_claim(r) for r in read_jsonl(raw_dir / "claims_dev.jsonl")]

    for claim in train_raw + test:
        for ref in claim["evidence"]:
            if ref["doc_id"] not in n_sentences:
                raise ValueError(f"{claim['id']}: evidence document {ref['doc_id']} not in corpus")
            if max(ref["sent_ids"]) >= n_sentences[ref["doc_id"]]:
                raise ValueError(f"{claim['id']}: sentence index out of range in {ref['doc_id']}")

    # Duplicates: drop a train claim whose text is already in the test set or earlier in
    # the train set (the raw files are sorted by id, so the lowest id is kept).
    seen = {_claim_key(c): c["id"] for c in test}
    train_pool: list[Claim] = []
    for claim in train_raw:
        key = _claim_key(claim)
        if key in seen:
            print(f"[scifact] {claim['id']} has the same text as {seen[key]}: dropped")
            continue
        seen[key] = claim["id"]
        train_pool.append(claim)

    # 4. Splits.
    parts = stratified_split(train_pool, {"train": 0.8, "val": 0.2}, seed=seed)
    splits: dict[str, list[Claim]] = {
        "train": parts["train"], "val": parts["val"], "test": test,  # type: ignore[dict-item]
    }
    check_no_leak(splits)  # type: ignore[arg-type]

    # 5. Write everything.
    write_jsonl(out_dir / "corpus.jsonl", corpus)
    for name, part in splits.items():
        write_jsonl(out_dir / f"claims_{name}.jsonl", sorted(part, key=claim_sort_key))
    save_splits(out_dir / "splits.json", splits)  # type: ignore[arg-type]
    print(f"[scifact] corpus: {len(corpus)} abstracts")
    return splits


# Label codes of the Hugging Face version (``tdiggelm/climate_fever``): the dataset card
# gives claim_label names [SUPPORTS, REFUTES, NOT_ENOUGH_INFO, DISPUTED] and evidence_label
# names [SUPPORTS, REFUTES, NOT_ENOUGH_INFO]. Confirmed on the data: 654 / 253 / 474 / 154
# claims for 0 / 1 / 2 / 3, and the original file on GitHub uses the same names as strings.
CF_CLAIM_LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED")
CF_EVIDENCE_LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")


def normalize_text(text: str) -> str:
    """Unicode NFC and single spaces (the sentence itself is not changed otherwise)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _cf_label(value: int | str, names: tuple[str, ...]) -> str:
    """Climate-FEVER label as a string. Accepts the integer codes of the Hugging Face
    version and the string labels of the original GitHub file."""
    if isinstance(value, str):
        if value not in names:
            raise ValueError(f"unknown Climate-FEVER label {value!r}")
        return value
    return names[value]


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

    Steps:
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

    Choices (see also the notebook):
      * Claim ids are ``climate_fever-<claim_id>``; claim and evidence texts are only
        normalised (unicode NFC, whitespace).
      * The corpus has all 5,240 unique evidence sentences, also those of DISPUTED claims.
      * Claim 2117 has exactly the same text and label as claim 1721, so it is dropped
        (otherwise the two copies could land in two splits).
      * ``claims_disputed.jsonl`` keeps the label "DISPUTED" (not a valid label of the
        shared schema) and each gold reference has an extra ``label`` key with the stance
        of that evidence.

    Returns:
        split name ("train", "val", "test") -> claims.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    rows = read_jsonl(raw_dir / "climate_fever.jsonl")

    # 1. Corpus: one passage per unique evidence sentence. The same evidence_id is shared by
    #    several claims, but it always has the same text and article (checked on the data).
    corpus: dict[str, Passage] = {}
    for row in rows:
        for ev in row["evidences"]:
            corpus.setdefault(
                ev["evidence_id"],
                {"doc_id": ev["evidence_id"], "title": ev["article"],
                 "sentences": [normalize_text(ev["evidence"])]},
            )

    # 2-4. Claims in the shared schema. DISPUTED claims go to their own list.
    claims: list[Claim] = []
    disputed: list[dict[str, Any]] = []
    seen_texts: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: int(r["claim_id"])):
        label = _cf_label(row["claim_label"], CF_CLAIM_LABELS)
        claim_id = f"climate_fever-{row['claim_id']}"
        text = normalize_text(row["claim"])

        # One claim appears twice with two ids (1721 and 2117, same text and same label).
        # If the two copies end up in different splits, check_no_leak fails, so we keep
        # the first one only.
        key = " ".join(text.lower().split())
        if key in seen_texts:
            print(f"[climate_fever] {claim_id} has the same text as {seen_texts[key]}: dropped")
            continue
        seen_texts[key] = claim_id

        gold = []
        for ev in row["evidences"]:
            ev_label = _cf_label(ev["evidence_label"], CF_EVIDENCE_LABELS)
            if ev_label in ("SUPPORTS", "REFUTES"):
                gold.append({"doc_id": ev["evidence_id"], "sent_ids": [0], "label": ev_label})

        if label == "DISPUTED":
            # Kept apart for the error analysis. Here each evidence keeps its own label,
            # because the point of these claims is that the evidences disagree.
            disputed.append({"id": claim_id, "dataset": "climate_fever", "claim": text,
                             "label": label, "evidence": gold})
            continue

        evidence: list[EvidenceRef] = (
            [] if label == "NOT_ENOUGH_INFO"
            else [{"doc_id": g["doc_id"], "sent_ids": g["sent_ids"]} for g in gold]
        )
        claim: Claim = {"id": claim_id, "dataset": "climate_fever", "claim": text,
                        "label": label, "evidence": evidence}
        # On the real file every SUPPORTS / REFUTES claim has at least one gold evidence
        # and no NOT_ENOUGH_INFO claim has one, so this never raises. If a future version
        # of the data breaks this, we prefer to stop here than to write wrong files.
        validate_claim(claim)
        claims.append(claim)

    # 5. Splits 80 / 10 / 10, stratified by label.
    splits = stratified_split(claims, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=seed)
    check_no_leak(splits)

    # 6. Write everything.
    write_jsonl(out_dir / "corpus.jsonl", corpus.values())
    for name, part in splits.items():
        write_jsonl(out_dir / f"claims_{name}.jsonl", sorted(part, key=claim_sort_key))
    write_jsonl(out_dir / "claims_disputed.jsonl", disputed)
    save_splits(out_dir / "splits.json", splits)
    print(f"[climate_fever] corpus: {len(corpus)} passages, disputed set aside: {len(disputed)}")
    return splits  # type: ignore[return-value]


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
