"""Phase 3: compare BM25, dense, hybrid and re-ranked retrieval on both datasets.

Usage, from the repository root::

    python -m src.retrieval_experiments --config configs/retrieval.yaml

Systems (names used in the config, the result files and the rest of the project):
  * ``bm25``         sparse baseline (same settings as phase 2)
  * ``dense``        bi-encoder, cosine similarity
  * ``hybrid_wsum``  weighted fusion of bm25 and dense; ``alpha`` tuned on the val split
  * ``hybrid_rrf``   reciprocal rank fusion of bm25 and dense (nothing to tune)
  * ``rerank``       cross-encoder on the ``top_n`` candidates of ``rerank.first_stage``

Outputs, in ``output_dir``:
  * ``runs/<system>/<dataset>_<split>.jsonl``: top ``depth`` documents per claim (read by
    the verification and end-to-end scripts, so the retrievers do not run again);
  * ``<dataset>_<split>.json``: the metrics of every system;
  * ``alpha_<dataset>.json``: the validation curve used to choose ``alpha``;
  * ``summary.md``: one table with the main numbers, ready for the README / report.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from src.dense import DenseRetriever, SentenceTransformerEncoder
from src.evaluation import gold_doc_ids, retrieval_metrics
from src.fusion import rrf_fusion, weighted_fusion
from src.preprocessing import PROCESSED_DIR, ROOT, read_jsonl, write_jsonl
from src.rerank import CrossEncoderScorer, Reranker
from src.retrieval import BM25Retriever
from src.utils import get_device, load_config, safe_name, set_seed, timer, write_json

SYSTEMS = ("bm25", "dense", "hybrid_wsum", "hybrid_rrf", "rerank")
Ranking = list[tuple[str, float]]


def default_encoder(cfg: dict[str, Any], device: str) -> SentenceTransformerEncoder:
    return SentenceTransformerEncoder(cfg["model"], device=device,
                                      batch_size=cfg.get("batch_size", 64),
                                      max_seq_length=cfg.get("max_seq_length", 256))


def default_scorer(cfg: dict[str, Any], device: str) -> CrossEncoderScorer:
    return CrossEncoderScorer(cfg["model"], device=device, batch_size=cfg.get("batch_size", 32),
                              max_length=cfg.get("max_length", 512))


def evaluate(rankings: list[Ranking], claims: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    """Retrieval metrics on the claims that have gold evidence."""
    pairs = [([d for d, _ in r], gold_doc_ids(c)) for r, c in zip(rankings, claims) if c["evidence"]]
    return retrieval_metrics([p[0] for p in pairs], [p[1] for p in pairs], ks)


def tune_alpha(sparse: list[Ranking], dense: list[Ranking], claims: list[dict[str, Any]],
               alphas: list[float], depth: int) -> tuple[float, list[dict[str, float]]]:
    """Best ``alpha`` by MRR on these (validation) claims. Ties go to the alpha closest to 0.5."""
    curve = []
    for alpha in alphas:
        fused = [weighted_fusion(s, d, alpha, depth) for s, d in zip(sparse, dense)]
        m = evaluate(fused, claims, [10])
        curve.append({"alpha": alpha, "mrr": m["mrr"], "recall@10": m["recall@10"]})
    best = max(curve, key=lambda c: (c["mrr"], -abs(c["alpha"] - 0.5)))
    return best["alpha"], curve


def save_run(path: Path, claims: list[dict[str, Any]], rankings: list[Ranking]) -> None:
    write_jsonl(path, ({"id": c["id"], "label": c["label"], "doc_ids": [d for d, _ in r],
                        "scores": [round(s, 5) for _, s in r]} for c, r in zip(claims, rankings)))


def load_run(path: Path) -> dict[str, Ranking]:
    """claim id -> ranking, from a run file written by this module or by ``src.retrieval``."""
    return {row["id"]: list(zip(row["doc_ids"], row["scores"])) for row in read_jsonl(path)}


def run(
    config: dict[str, Any],
    encoder_factory: Callable[[dict[str, Any], str], Any] = default_encoder,
    scorer_factory: Callable[[dict[str, Any], str], Any] = default_scorer,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run the systems of the config. Returns "<dataset>_<split>" -> system -> metrics."""
    set_seed(config.get("seed", 42))
    out_dir = ROOT / config["output_dir"]
    device = get_device(config.get("device", "auto"))
    ks, depth = list(config["ks"]), int(config["depth"])
    systems = list(config["systems"])
    unknown = set(systems) - set(SYSTEMS)
    if unknown:
        raise ValueError(f"unknown systems {sorted(unknown)}; choose from {SYSTEMS}")
    first_stage = config.get("rerank", {}).get("first_stage", "hybrid_rrf")
    need = set(systems) | ({first_stage} if "rerank" in systems else set())
    need_bm25 = need & {"bm25", "hybrid_wsum", "hybrid_rrf"}
    need_dense = need & {"dense", "hybrid_wsum", "hybrid_rrf"}

    splits = list(config["splits"])
    encoder = encoder_factory(config["dense"], device) if need_dense else None
    scorer = scorer_factory(config["rerank"], device) if "rerank" in systems else None
    all_metrics: dict[str, dict[str, dict[str, Any]]] = {}

    for dataset in config["datasets"]:
        corpus = read_jsonl(processed_dir / dataset / "corpus.jsonl")
        by_id = {p["doc_id"]: p for p in corpus}
        claims = {s: read_jsonl(processed_dir / dataset / f"claims_{s}.jsonl") for s in splits}
        rankings: dict[str, dict[str, list[Ranking]]] = {}
        seconds: dict[str, float] = {}

        if need_bm25:
            bm = config["bm25"]
            retriever = BM25Retriever(corpus, k1=bm["k1"], b=bm["b"],
                                      use_title=config.get("use_title", True),
                                      remove_stopwords=bm.get("remove_stopwords", True))
            with timer() as t:
                rankings["bm25"] = {s: [retriever.search(c["claim"], depth) for c in claims[s]]
                                    for s in splits}
            seconds["bm25"] = t["seconds"]

        if need_dense:
            dcfg = config["dense"]
            cache = out_dir / "cache" / f"{dataset}_{safe_name(dcfg['model'])}.npy"
            with timer() as t:
                dense = DenseRetriever(corpus, encoder, use_title=config.get("use_title", True),
                                       query_prefix=dcfg.get("query_prefix", ""),
                                       passage_prefix=dcfg.get("passage_prefix", ""),
                                       cache_path=cache)
            print(f"[{dataset}] dense index ready in {t['seconds']:.1f}s")
            with timer() as t:
                rankings["dense"] = {s: dense.search_many([c["claim"] for c in claims[s]], depth)
                                     for s in splits}
            seconds["dense"] = t["seconds"]

        if need & {"hybrid_wsum"}:
            hcfg = config.get("hybrid", {})
            alpha = float(hcfg.get("alpha", 0.5))
            if "val" in splits and hcfg.get("alphas"):
                alpha, curve = tune_alpha(rankings["bm25"]["val"], rankings["dense"]["val"],
                                          claims["val"], list(hcfg["alphas"]), depth)
                write_json(out_dir / f"alpha_{dataset}.json", {"best_alpha": alpha, "curve": curve})
                print(f"[{dataset}] best alpha on val: {alpha}")
            rankings["hybrid_wsum"] = {
                s: [weighted_fusion(b, d, alpha, depth)
                    for b, d in zip(rankings["bm25"][s], rankings["dense"][s])] for s in splits}

        if need & {"hybrid_rrf"}:
            k_rrf = int(config.get("hybrid", {}).get("rrf_k", 60))
            rankings["hybrid_rrf"] = {
                s: [rrf_fusion([b, d], k_rrf, depth)
                    for b, d in zip(rankings["bm25"][s], rankings["dense"][s])] for s in splits}

        if "rerank" in systems:
            rcfg = config["rerank"]
            reranker = Reranker(scorer, by_id, top_n=int(rcfg.get("top_n", 50)),
                                use_title=config.get("use_title", True))
            with timer() as t:
                rankings["rerank"] = {
                    s: reranker.rerank_many([c["claim"] for c in claims[s]],
                                            rankings[first_stage][s]) for s in splits}
            seconds["rerank"] = t["seconds"]

        for split in splits:
            name = f"{dataset}_{split}"
            all_metrics[name] = {}
            for system in systems:
                save_run(out_dir / "runs" / system / f"{name}.jsonl", claims[split],
                         rankings[system][split])
                metrics = evaluate(rankings[system][split], claims[split], ks)
                metrics["seconds_all_splits"] = round(seconds.get(system, 0.0), 2)
                all_metrics[name][system] = metrics
                kp = 10 if 10 in ks else max(ks)
                print(f"[{name}] {system:12s} MRR {metrics['mrr']:.3f}  "
                      f"R@{kp} {metrics[f'recall@{kp}']:.3f}  Hit@{kp} {metrics[f'hit@{kp}']:.3f}")
            write_json(out_dir / f"{name}.json", all_metrics[name])

    (out_dir / "summary.md").write_text(summary_table(all_metrics, config), encoding="utf-8")
    return all_metrics


def summary_table(all_metrics: dict[str, dict[str, dict[str, Any]]], config: dict[str, Any]) -> str:
    """Markdown table: one row per dataset, split and system."""
    lines = [f"Dense model: `{config.get('dense', {}).get('model')}`, re-ranker: "
             f"`{config.get('rerank', {}).get('model')}` on the top "
             f"{config.get('rerank', {}).get('top_n')} of `{config.get('rerank', {}).get('first_stage')}`.",
             "",
             "| Dataset | Split | System | MRR (95% CI) | R@1 | R@5 | R@10 | R@50 | Hit@10 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, by_system in all_metrics.items():
        dataset, split = name.rsplit("_", 1)
        for system, m in by_system.items():
            low, high = m.get("mrr_ci95", [0, 0])
            cells = [f"{m.get(f'recall@{k}', float('nan')):.3f}" for k in (1, 5, 10, 50)]
            lines.append(f"| {dataset} | {split} | {system} | {m['mrr']:.3f} ({low:.3f}-{high:.3f}) "
                         f"| {' | '.join(cells)} | {m.get('hit@10', float('nan')):.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 3 retrieval experiments")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "retrieval.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
