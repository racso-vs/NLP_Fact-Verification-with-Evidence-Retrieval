"""Phases 4-5: verification and end-to-end evaluation of several systems on both datasets.

Usage, from the repository root::

    python -m src.end_to_end --config configs/end_to_end.yaml

Each system of the config is either a baseline that reads no evidence (``type: majority`` or
``type: claim_only``) or a pipeline: rankings of a phase 3 retriever (read from its run
files, so nothing is retrieved again) -> evidence units -> NLI model -> aggregation.

* ``evidence: oracle`` puts the gold documents first: this measures the verifier alone (the
  upper bound of the pipeline), ``evidence: retrieved`` (default) is the real setting.
* ``threshold: tune`` chooses the aggregation threshold on the val split (best macro-F1);
  ``aggregation: learned`` fits the small logistic regression on the val split too.
  The test split is only used for the final numbers.

Outputs in ``output_dir``: ``predictions/<system>/<dataset>_<split>.jsonl`` (one line per
claim, used by the error analysis), ``<dataset>_<split>.json`` (metrics of every system),
``significance.json`` (McNemar tests of the ``compare`` pairs), ``tuning.json`` (chosen
thresholds and curves) and ``summary.md``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.baselines import ClaimOnlyBaseline, MajorityBaseline
from src.evaluation import (bootstrap_metric_ci, classification_metrics, evidence_metrics,
                            fever_score, gold_doc_ids, mcnemar_test)
from src.pipeline import decide, score_units
from src.preprocessing import LABELS, PROCESSED_DIR, ROOT, read_jsonl, write_jsonl
from src.utils import get_device, load_config, safe_name, set_seed, timer, write_json
from src.verification import (CachedNLI, LearnedAggregator, NLIModel, build_units, gold_sentences,
                              oracle_ranking, tune_threshold, unit_features)

Ranking = list[tuple[str, float]]
BASELINES = ("majority", "claim_only")


def use_title_for(value: bool | dict[str, bool], dataset: str) -> bool:
    return bool(value.get(dataset, False)) if isinstance(value, dict) else bool(value)


def load_rankings(runs_dir: Path, retrieval: str, dataset: str, split: str) -> dict[str, Ranking]:
    """claim id -> ranking from a phase 3 run file (phase 2 BM25 runs as a fallback)."""
    candidates = [runs_dir / retrieval / f"{dataset}_{split}.jsonl"]
    if retrieval == "bm25":
        candidates.append(ROOT / "results" / "bm25" / "runs" / f"{dataset}_{split}.jsonl")
    for path in candidates:
        if path.exists():
            return {row["id"]: list(zip(row["doc_ids"], row["scores"])) for row in read_jsonl(path)}
    raise FileNotFoundError(f"no run file for {retrieval} on {dataset}/{split} (looked at "
                            f"{[str(c) for c in candidates]}): run `make retrieval` first")


def system_settings(system: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """The settings of one system: its own values, else the defaults of the config."""
    return {**defaults, **system}


def evaluate_predictions(claims: Sequence[dict[str, Any]], preds: Sequence[dict[str, Any]],
                         n_bootstrap: int = 1000) -> dict[str, Any]:
    """All verification metrics for one system on one split."""
    gold = [c["label"] for c in claims]
    pred = [p["label"] for p in preds]
    m = classification_metrics(gold, pred)
    m["accuracy_ci95"] = list(bootstrap_metric_ci(gold, pred, "accuracy", n_bootstrap))
    m["macro_f1_ci95"] = list(bootstrap_metric_ci(gold, pred, "macro_f1", n_bootstrap))
    gold_docs = [gold_doc_ids(c) for c in claims]
    pred_docs = [{e["doc_id"] for e in p.get("evidence", [])} for p in preds]
    has_ev = [i for i, c in enumerate(claims) if c["evidence"]]
    if any(p.get("evidence") is not None for p in preds):
        m.update(evidence_metrics([gold_docs[i] for i in has_ev], [pred_docs[i] for i in has_ev]))
        m["fever_score"] = fever_score(gold, pred, gold_docs, pred_docs)
        units_docs = [{u["doc_id"] for u in p.get("units", [])} for p in preds]
        m["gold_doc_in_units"] = round(
            sum(bool(gold_docs[i] & units_docs[i]) for i in has_ev) / max(len(has_ev), 1), 4)
    return m


class Runner:
    """Holds the data, the NLI models and the caches shared by all systems."""

    def __init__(self, config: dict[str, Any], processed_dir: Path = PROCESSED_DIR,
                 nli_factory: Callable[[str, dict[str, Any], str], Any] | None = None) -> None:
        self.config = config
        self.processed_dir = processed_dir
        self.device = get_device(config.get("device", "auto"))
        self.runs_dir = ROOT / config.get("retrieval_runs", "results/retrieval/runs")
        self.cache_dir = ROOT / config.get("nli_cache", "results/cache/nli")
        self.nli_factory = nli_factory or self._default_nli
        self._nli: dict[str, Any] = {}
        self._data: dict[str, Any] = {}

    def _default_nli(self, path: str, cfg: dict[str, Any], device: str) -> Any:
        return NLIModel(path, device=device, max_length=cfg.get("max_length", 256),
                        batch_size=cfg.get("batch_size", 32), fp16=cfg.get("fp16", True))

    def model_path(self, key: str) -> str | None:
        """Path / id of a model of the config; None if it is a local folder that does not
        exist yet (for example the fine-tuned checkpoint before ``make train``)."""
        path = self.config["models"].get(key, key)
        local = ROOT / path
        if path.startswith(("models/", "./", "/")) and not local.exists() and not Path(path).exists():
            return None
        return str(local) if local.exists() else path

    def nli(self, key: str) -> Any:
        if key not in self._nli:
            path = self.model_path(key)
            model = self.nli_factory(path, self.config.get("nli", {}), self.device)
            cache = self.cache_dir / f"{safe_name(path)}.jsonl"
            weights = Path(path) / "model.safetensors"
            if cache.exists() and weights.exists() and weights.stat().st_mtime > cache.stat().st_mtime:
                print(f"{path} was trained again: its cached probabilities are deleted")
                cache.unlink()
            self._nli[key] = CachedNLI(model, cache)
        return self._nli[key]

    def data(self, dataset: str, split: str) -> list[dict[str, Any]]:
        key = f"{dataset}/{split}"
        if key not in self._data:
            self._data[key] = read_jsonl(self.processed_dir / dataset / f"claims_{split}.jsonl")
        return self._data[key]

    def corpus(self, dataset: str) -> dict[str, dict[str, Any]]:
        key = f"{dataset}/corpus"
        if key not in self._data:
            self._data[key] = {p["doc_id"]: p for p in
                               read_jsonl(self.processed_dir / dataset / "corpus.jsonl")}
        return self._data[key]

    def run_system(self, system: dict[str, Any], dataset: str,
                   splits: Sequence[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """Predictions of one system on the splits of one dataset, plus its tuning info."""
        s = system_settings(system, self.config.get("defaults", {}))
        if s.get("type") in BASELINES:
            train = self.data(dataset, "train")
            model = (MajorityBaseline() if s["type"] == "majority" else ClaimOnlyBaseline()).fit(train)
            preds = {sp: [{"label": lab} for lab in model.predict(self.data(dataset, sp))]
                     for sp in splits}
            return preds, {}

        by_id = self.corpus(dataset)
        use_title = use_title_for(s.get("use_title", False), dataset)
        k, unit, max_sent = int(s.get("k", 5)), s.get("unit", "sentence"), s.get("max_sentences", 5)
        all_splits = list(dict.fromkeys((["val"] if self._needs_val(s) else []) + list(splits)))

        units, probs, seconds = {}, {}, 0.0
        nli = self.nli(s["model"])
        for sp in all_splits:
            claims = self.data(dataset, sp)
            rankings = load_rankings(self.runs_dir, s["retrieval"], dataset, sp)
            ranks = [rankings[c["id"]] for c in claims]
            oracle = s.get("evidence", "retrieved") == "oracle"
            if oracle:
                ranks = [oracle_ranking(c, r) for c, r in zip(claims, ranks)]
            # oracle: the gold documents come first AND their gold sentences are always read
            units[sp] = [build_units(c["claim"], r, by_id, k, unit, max_sent, use_title,
                                     required_sentences=gold_sentences(c) if oracle else None)
                         for c, r in zip(claims, ranks)]
            with timer() as t:
                probs[sp] = score_units(nli, [c["claim"] for c in claims], units[sp])
            seconds += t["seconds"]

        rule = s.get("aggregation", "max")
        tuning: dict[str, Any] = {"nli_seconds": round(seconds, 1)}
        learned, threshold = None, s.get("threshold", 0.5)
        gold_val = [LABELS.index(c["label"]) for c in self.data(dataset, "val")] if "val" in units else []
        if rule == "learned":
            feats = np.stack([unit_features(p, u) for p, u in zip(probs["val"], units["val"])])
            learned = LearnedAggregator(seed=self.config.get("seed", 42)).fit(feats, gold_val)
            tuning["learned_on"] = "val"
        elif threshold == "tune":
            threshold, curve = tune_threshold(probs["val"], gold_val, rule)
            tuning.update({"threshold": threshold, "curve": curve})
        threshold = float(threshold) if threshold != "tune" else 0.5

        preds = {}
        for sp in splits:
            preds[sp] = []
            for us, p in zip(units[sp], probs[sp]):
                out = decide(us, p, rule if rule != "learned" else "max", threshold, learned)
                out["units"] = [{"doc_id": u["doc_id"], "sent_ids": u["sent_ids"], "rank": u["rank"]}
                                for u in us]
                preds[sp].append(out)
        return preds, tuning

    @staticmethod
    def _needs_val(s: dict[str, Any]) -> bool:
        return s.get("aggregation") == "learned" or s.get("threshold") == "tune"


def run(config: dict[str, Any], processed_dir: Path = PROCESSED_DIR,
        nli_factory: Callable[..., Any] | None = None,
        systems: Sequence[dict[str, Any]] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate the systems of the config (or the given ones). Returns
    "<dataset>_<split>" -> system name -> metrics."""
    set_seed(config.get("seed", 42))
    runner = Runner(config, processed_dir, nli_factory)
    out_dir = ROOT / config["output_dir"]
    splits = list(config["splits"])
    systems = list(systems if systems is not None else config["systems"])
    n_boot = int(config.get("bootstrap", 1000))
    all_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    correct: dict[str, dict[str, list[bool]]] = {}
    tuning_log: dict[str, Any] = {}

    for dataset in config["datasets"]:
        for system in systems:
            name = system["name"]
            settings = system_settings(system, config.get("defaults", {}))
            if settings.get("type") not in BASELINES and runner.model_path(settings["model"]) is None:
                missing = config["models"].get(settings["model"], settings["model"])
                print(f"[{dataset}] {name}: skipped, {missing} not found (run `make train` first)")
                continue
            preds, tuning = runner.run_system(system, dataset, splits)
            if tuning:
                tuning_log[f"{dataset}/{name}"] = tuning
            for split in splits:
                claims = runner.data(dataset, split)
                key = f"{dataset}_{split}"
                rows = []
                for c, p in zip(claims, preds[split]):
                    rows.append({"id": c["id"], "claim": c["claim"], "gold_label": c["label"],
                                 "gold_evidence": c["evidence"], **p,
                                 "correct": p["label"] == c["label"]})
                write_jsonl(out_dir / "predictions" / name / f"{key}.jsonl", rows)
                m = evaluate_predictions(claims, preds[split], n_boot)
                all_metrics.setdefault(key, {})[name] = m
                correct.setdefault(key, {})[name] = [r["correct"] for r in rows]
                print(f"[{key}] {name:24s} acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}"
                      + (f"  FEVER {m['fever_score']:.3f}" if "fever_score" in m else ""))

    for key, by_system in all_metrics.items():
        write_json(out_dir / f"{key}.json", by_system)
    significance = {}
    for key, by_system in correct.items():
        for a, b in config.get("compare", []):
            if a in by_system and b in by_system:
                significance[f"{key}: {a} vs {b}"] = mcnemar_test(by_system[a], by_system[b])
    write_json(out_dir / "significance.json", significance)
    write_json(out_dir / "tuning.json", tuning_log)
    (out_dir / "summary.md").write_text(summary_table(all_metrics, significance), encoding="utf-8")
    return all_metrics


def summary_table(all_metrics: dict[str, dict[str, dict[str, Any]]],
                  significance: dict[str, Any] | None = None) -> str:
    lines = ["| Dataset | Split | System | Accuracy (95% CI) | Macro-F1 (95% CI) | F1 S / R / NEI "
             "| Evidence F1 | FEVER |", "|---|---|---|---|---|---|---|---|"]
    for key, by_system in all_metrics.items():
        dataset, split = key.rsplit("_", 1)
        for name, m in by_system.items():
            a, f = m["accuracy_ci95"], m["macro_f1_ci95"]
            pc = " / ".join(f"{m['per_class'][lab]['f1']:.2f}" for lab in LABELS)
            ev = f"{m['evidence_f1']:.3f}" if "evidence_f1" in m else "-"
            fv = f"{m['fever_score']:.3f}" if "fever_score" in m else "-"
            lines.append(f"| {dataset} | {split} | {name} | {m['accuracy']:.3f} ({a[0]:.3f}-{a[1]:.3f}) "
                         f"| {m['macro_f1']:.3f} ({f[0]:.3f}-{f[1]:.3f}) | {pc} | {ev} | {fv} |")
    if significance:
        lines += ["", "McNemar tests (exact, two-sided):", "",
                  "| Comparison | A only right | B only right | p-value |", "|---|---|---|---|"]
        for name, r in significance.items():
            lines.append(f"| {name} | {r['a_only_correct']} | {r['b_only_correct']} | {r['p_value']:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verification and end-to-end evaluation")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "end_to_end.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
