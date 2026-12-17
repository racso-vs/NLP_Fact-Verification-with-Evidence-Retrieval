"""Phase 7: error analysis of one system, from its end-to-end prediction files.

Usage, from the repository root::

    python -m src.error_analysis --config configs/error_analysis.yaml

What it does:
  1. Gives every error an automatic category (first rule that matches):
       * ``retrieval_miss``      SUPPORTS / REFUTES claim, no gold document among the passages read;
       * ``too_cautious``        gold document read, but the model said NOT_ENOUGH_INFO;
       * ``wrong_polarity``      SUPPORTS predicted as REFUTES or the other way round;
       * ``overclaim``           NOT_ENOUGH_INFO claim predicted SUPPORTS or REFUTES.
     and flags that often explain errors: negation, numbers, long claim, several gold
     documents (multi-hop), low confidence.
  2. Compares how often each flag appears in errors vs correct predictions, gives accuracy
     by claim length and a calibration table (confidence vs accuracy, ECE).
  3. Writes all errors to ``errors.csv`` and a stratified sample of ``n_sample`` errors to
     ``errors_sample.csv``, with empty ``manual_category`` / ``notes`` columns to fill by hand.
  4. Optionally runs the verifier on the Climate-FEVER DISPUTED claims (kept out of the
     splits) to see what it does when the evidence disagrees.
  5. Writes ``summary.md`` with the tables and the most confident errors of each category.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from src.preprocessing import PROCESSED_DIR, ROOT, read_jsonl
from src.utils import load_config, write_json

CATEGORIES = ("retrieval_miss", "too_cautious", "wrong_polarity", "overclaim")
NEGATION = re.compile(r"(\b(no|not|never|none|nor|without|cannot|fail(s|ed)?|lack(s|ed)?|"
                      r"absence|absent|neither|unrelated)\b|n't\b)", re.IGNORECASE)
NUMBER = re.compile(r"\d|%|\b(one|two|three|four|five|ten|hundred|thousand|million|billion|"
                    r"half|double|twice)\b", re.IGNORECASE)


def flags(row: dict[str, Any], long_claim: int = 25, low_confidence: float = 0.6) -> dict[str, bool]:
    claim = row["claim"]
    return {"negation": bool(NEGATION.search(claim.replace("’", "'"))),
            "number": bool(NUMBER.search(claim)),
            "long_claim": len(claim.split()) > long_claim,
            "multi_doc_gold": len(row.get("gold_evidence", [])) > 1,
            "low_confidence": float(row.get("confidence", 1.0)) < low_confidence}


def category(row: dict[str, Any]) -> str | None:
    """Automatic category of a prediction, None if it is correct."""
    gold, pred = row["gold_label"], row["label"]
    if gold == pred:
        return None
    if gold == "NOT_ENOUGH_INFO":
        return "overclaim"
    gold_docs = {e["doc_id"] for e in row.get("gold_evidence", [])}
    read_docs = {u["doc_id"] for u in row.get("units", [])}
    if not gold_docs & read_docs:
        return "retrieval_miss"
    return "too_cautious" if pred == "NOT_ENOUGH_INFO" else "wrong_polarity"


def calibration(rows: Sequence[dict[str, Any]], n_bins: int = 5) -> tuple[list[dict[str, Any]], float]:
    """Confidence bins (mean confidence vs accuracy) and the expected calibration error."""
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        conf = float(r.get("confidence", 0.0))
        bins[min(int(conf * n_bins), n_bins - 1)].append(r)
    table, ece = [], 0.0
    for b in range(n_bins):
        group = bins.get(b, [])
        if not group:
            continue
        conf = sum(float(r["confidence"]) for r in group) / len(group)
        acc = sum(r["correct"] for r in group) / len(group)
        ece += len(group) / len(rows) * abs(acc - conf)
        table.append({"bin": f"{b / n_bins:.1f}-{(b + 1) / n_bins:.1f}", "n": len(group),
                      "mean_confidence": round(conf, 3), "accuracy": round(acc, 3)})
    return table, round(ece, 4)


def stratified_sample(errors: Sequence[dict[str, Any]], n: int, seed: int = 42) -> list[dict[str, Any]]:
    """About ``n`` errors, spread over (dataset, category) groups as evenly as possible."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in errors:
        groups[(e["dataset"], e["auto_category"])].append(e)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    sample: list[dict[str, Any]] = []
    while len(sample) < min(n, len(errors)):
        for key in sorted(groups):
            if groups[key] and len(sample) < n:
                sample.append(groups[key].pop())
    return sample


def evidence_text(row: dict[str, Any], max_chars: int = 300) -> str:
    ev = row.get("evidence") or []
    return ev[0]["text"][:max_chars] if ev and "text" in ev[0] else ""


def run_disputed(config: dict[str, Any], processed_dir: Path,
                 nli_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Run the verifier (with BM25 retrieval) on the DISPUTED Climate-FEVER claims."""
    from src.end_to_end import Runner, use_title_for
    from src.pipeline import verify_many
    from src.retrieval import BM25Retriever

    dcfg = config["disputed"]
    path = processed_dir / "climate_fever" / "claims_disputed.jsonl"
    if not path.exists():
        return {}
    e2e = load_config(ROOT / dcfg["end_to_end_config"])
    runner = Runner(e2e, processed_dir, nli_factory)
    model_key = dcfg["model"] if runner.model_path(dcfg["model"]) else dcfg["fallback_model"]
    claims = read_jsonl(path)
    corpus = read_jsonl(processed_dir / "climate_fever" / "corpus.jsonl")
    retriever = BM25Retriever(corpus)
    rankings = [retriever.search(c["claim"], dcfg.get("k", 5)) for c in claims]
    preds = verify_many([c["claim"] for c in claims], rankings, {p["doc_id"]: p for p in corpus},
                        runner.nli(model_key), k=dcfg.get("k", 5), unit="sentence",
                        use_title=use_title_for(e2e["defaults"].get("use_title", False), "climate_fever"),
                        rule="max", threshold=float(dcfg.get("threshold", 0.5)))
    counts = Counter(p["label"] for p in preds)
    return {"model": model_key, "n": len(claims), "predicted": dict(counts),
            "mean_confidence": round(sum(p["confidence"] for p in preds) / max(len(preds), 1), 3)}


def run(config: dict[str, Any], processed_dir: Path = PROCESSED_DIR,
        nli_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    pred_dir = ROOT / config["predictions_dir"] / config["system"]
    out_dir = ROOT / config["output_dir"]
    rows: list[dict[str, Any]] = []
    for dataset in config["datasets"]:
        for split in config["splits"]:
            path = pred_dir / f"{dataset}_{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found: run `make evaluate` first")
            for r in read_jsonl(path):
                rows.append({**r, "dataset": dataset, "split": split,
                             "auto_category": category(r), **flags(r)})
    errors = [r for r in rows if r["auto_category"] is not None]
    flag_names = list(flags(rows[0]).keys()) if rows else []

    by_dataset: dict[str, Any] = {}
    for dataset in config["datasets"]:
        ds_rows = [r for r in rows if r["dataset"] == dataset]
        ds_err = [r for r in ds_rows if r["auto_category"]]
        ok = [r for r in ds_rows if not r["auto_category"]]
        cal, ece = calibration(ds_rows)
        by_length: dict[str, list[bool]] = defaultdict(list)
        for r in ds_rows:
            n = len(r["claim"].split())
            by_length["<10" if n < 10 else "10-19" if n < 20 else "20-29" if n < 30 else "30+"].append(r["correct"])
        by_dataset[dataset] = {
            "n_claims": len(ds_rows), "n_errors": len(ds_err),
            "categories": dict(Counter(r["auto_category"] for r in ds_err)),
            "flag_rate_errors": {f: round(sum(r[f] for r in ds_err) / max(len(ds_err), 1), 3) for f in flag_names},
            "flag_rate_correct": {f: round(sum(r[f] for r in ok) / max(len(ok), 1), 3) for f in flag_names},
            "accuracy_by_length": {k: {"n": len(by_length[k]),
                                       "accuracy": round(sum(by_length[k]) / len(by_length[k]), 3)}
                                   for k in ("<10", "10-19", "20-29", "30+") if by_length[k]},
            "calibration": cal, "ece": ece,
        }

    columns = ["dataset", "split", "id", "claim", "gold_label", "label", "confidence",
               "auto_category", *flag_names, "gold_docs", "evidence_docs", "evidence_text",
               "manual_category", "notes"]

    def to_csv(path: Path, items: Sequence[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for r in items:
                writer.writerow({**{c: r.get(c, "") for c in columns},
                                 "gold_docs": " ".join(e["doc_id"] for e in r.get("gold_evidence", [])),
                                 "evidence_docs": " ".join(e["doc_id"] for e in r.get("evidence") or []),
                                 "evidence_text": evidence_text(r),
                                 "manual_category": "", "notes": ""})

    to_csv(out_dir / "errors.csv", errors)
    sample = stratified_sample(errors, int(config.get("n_sample", 120)), int(config.get("seed", 42)))
    to_csv(out_dir / "errors_sample.csv", sample)

    disputed = run_disputed(config, processed_dir, nli_factory) if config.get("disputed", {}).get("enabled") else {}
    summary = {"system": config["system"], "splits": config["splits"], "n_errors": len(errors),
               "n_sample": len(sample), "datasets": by_dataset, "disputed": disputed}
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(summary_markdown(summary, errors, config), encoding="utf-8")
    print(f"{len(errors)} errors, {len(sample)} in the sample -> {out_dir}")
    return summary


def summary_markdown(summary: dict[str, Any], errors: Sequence[dict[str, Any]], config: dict[str, Any]) -> str:
    lines = [f"# Error analysis: `{summary['system']}` ({', '.join(summary['splits'])})", "",
             f"{summary['n_errors']} errors in total, {summary['n_sample']} in `errors_sample.csv` "
             "for the manual categories.", ""]
    for dataset, d in summary["datasets"].items():
        lines += [f"## {dataset}", "", f"{d['n_errors']} errors out of {d['n_claims']} claims.", "",
                  "| Category | Errors | Share |", "|---|---|---|"]
        for cat in CATEGORIES:
            n = d["categories"].get(cat, 0)
            lines.append(f"| {cat} | {n} | {n / max(d['n_errors'], 1):.1%} |")
        lines += ["", "| Flag | In errors | In correct predictions |", "|---|---|---|"]
        for f, v in d["flag_rate_errors"].items():
            lines.append(f"| {f} | {v:.1%} | {d['flag_rate_correct'][f]:.1%} |")
        lines += ["", "| Claim length (words) | Claims | Accuracy |", "|---|---|---|"]
        for k, v in d["accuracy_by_length"].items():
            lines.append(f"| {k} | {v['n']} | {v['accuracy']:.3f} |")
        lines += ["", f"Calibration (ECE = {d['ece']:.3f}):", "",
                  "| Confidence | Claims | Mean confidence | Accuracy |", "|---|---|---|---|"]
        for c in d["calibration"]:
            lines.append(f"| {c['bin']} | {c['n']} | {c['mean_confidence']:.3f} | {c['accuracy']:.3f} |")
        lines += ["", "Most confident errors per category:", ""]
        for cat in CATEGORIES:
            items = sorted((e for e in errors if e["dataset"] == dataset and e["auto_category"] == cat),
                           key=lambda e: -float(e.get("confidence", 0)))[: config.get("n_examples", 3)]
            for e in items:
                ev = evidence_text(e, 200)
                lines.append(f"- **{cat}** `{e['id']}` gold {e['gold_label']}, predicted {e['label']} "
                             f"({float(e['confidence']):.2f}): \"{e['claim']}\""
                             + (f" / evidence: \"{ev}\"" if ev else ""))
        lines.append("")
    if summary.get("disputed"):
        d = summary["disputed"]
        lines += ["## Climate-FEVER DISPUTED claims", "",
                  f"{d['n']} claims, model `{d['model']}`, predictions: {d['predicted']}, "
                  f"mean confidence {d['mean_confidence']}.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Error analysis of one system")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "error_analysis.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
