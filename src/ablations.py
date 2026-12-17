"""Phase 6: ablations, one factor at a time around a base system.

Usage, from the repository root::

    python -m src.ablations --config configs/ablations.yaml

For every axis of the config (retriever, number of documents k, aggregation rule, evidence
unit, ...), each value is tried while everything else stays like the base system. All the
NLI probabilities come from the shared cache, so after ``make evaluate`` most ablations cost
almost nothing. The choices are made on the val split; the test split is reported next to it.

Outputs in ``output_dir``: the usual end-to-end files plus ``ablations.md`` / ``ablations.json``
(macro-F1 and accuracy of every value, and the difference with the base system).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from src.end_to_end import Runner, run as run_end_to_end
from src.preprocessing import PROCESSED_DIR, ROOT
from src.utils import load_config, write_json


def make_systems(base: dict[str, Any], axes: dict[str, list[Any]]) -> tuple[list[dict[str, Any]], dict[str, list[tuple[Any, str]]]]:
    """The base system plus one system per (axis, value) that differs from the base.

    Returns the systems and, for each axis, the list of (value, system name).
    """
    systems = [dict(base, name="base")]
    by_axis: dict[str, list[tuple[Any, str]]] = {}
    for axis, values in axes.items():
        by_axis[axis] = []
        for value in values:
            if base.get(axis) == value:
                by_axis[axis].append((value, "base"))
                continue
            name = f"{axis}={value}"
            systems.append(dict(base, name=name, **{axis: value}))
            by_axis[axis].append((value, name))
    return systems, by_axis


def run(config: dict[str, Any], processed_dir: Path = PROCESSED_DIR,
        nli_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    e2e = load_config(ROOT / config["base_config"]) if isinstance(config.get("base_config"), str) \
        else dict(config["base_config"])
    e2e.update({"output_dir": config["output_dir"], "splits": config.get("splits", e2e["splits"]),
                "datasets": config.get("datasets", e2e["datasets"]), "compare": []})
    e2e["defaults"] = {}

    base = dict(config["base"])
    if Runner(e2e, processed_dir).model_path(base["model"]) is None:
        print(f"model {base['model']!r} not found, ablations use {base['fallback_model']!r}")
        base["model"] = base["fallback_model"]
    base.pop("fallback_model", None)

    systems, by_axis = make_systems(base, config["axes"])
    metrics = run_end_to_end(e2e, processed_dir, nli_factory, systems=systems)

    table: dict[str, Any] = {}
    lines = [f"Base system: {base}", "",
             "| Dataset | Axis | Value | Val macro-F1 | Δ val | Test macro-F1 | Δ test | Test accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for dataset in e2e["datasets"]:
        val, test = metrics.get(f"{dataset}_val", {}), metrics.get(f"{dataset}_test", {})
        for axis, values in by_axis.items():
            for value, name in values:
                if name not in val and name not in test:
                    continue
                row = {"val_macro_f1": val.get(name, {}).get("macro_f1"),
                       "test_macro_f1": test.get(name, {}).get("macro_f1"),
                       "test_accuracy": test.get(name, {}).get("accuracy")}
                table.setdefault(dataset, {}).setdefault(axis, {})[str(value)] = row

                def fmt(x: float | None) -> str:
                    return "-" if x is None else f"{x:.3f}"

                def delta(x: float | None, ref: float | None) -> str:
                    return "-" if x is None or ref is None else f"{x - ref:+.3f}"

                lines.append(
                    f"| {dataset} | {axis} | {value}{' (base)' if name == 'base' else ''} "
                    f"| {fmt(row['val_macro_f1'])} | {delta(row['val_macro_f1'], val.get('base', {}).get('macro_f1'))} "
                    f"| {fmt(row['test_macro_f1'])} | {delta(row['test_macro_f1'], test.get('base', {}).get('macro_f1'))} "
                    f"| {fmt(row['test_accuracy'])} |")
    out_dir = ROOT / config["output_dir"]
    write_json(out_dir / "ablations.json", {"base": base, "results": table})
    (out_dir / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One-factor-at-a-time ablations")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "ablations.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()
