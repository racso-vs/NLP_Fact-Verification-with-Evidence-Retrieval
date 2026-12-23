"""All the figures of the report, from the result files. Run from the repository root."""
import ast
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("report/figures")
BLUE, ORANGE, GREY, LIGHT, LINE = "#1f4fd1", "#c8570b", "#6b7a92", "#b4c3f0", "#d7e0ef"
NAMES = {"scifact": "SciFact", "climate_fever": "Climate-FEVER"}
plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5})


def load(path):
    return json.load(open(path))


def save(fig, name):
    fig.tight_layout(pad=0.5, w_pad=1.6)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def two(height=2.2, **kwargs):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, height), **kwargs)
    return fig, dict(zip(NAMES, axes))


def recall():
    fig, axes = two(sharey=True)
    ks = [1, 5, 10, 20, 50]
    for d, ax in axes.items():
        data = load(f"results/retrieval/{d}_test.json")
        for key, name, color, style in (("rerank", "Both, then cross-encoder", BLUE, "o-"),
                                        ("hybrid_wsum", "Both, weighted scores", ORANGE, "s--"),
                                        ("bm25", "BM25", GREY, "^:")):
            ax.plot(range(5), [data[key][f"recall@{k}"] for k in ks], style, color=color, label=name)
        ax.set(title=NAMES[d], xlabel="Documents kept", ylim=(0, 1.02))
        ax.set_xticks(range(5), ks)
    axes["scifact"].set_ylabel("Recall")
    axes["scifact"].legend(loc="lower right", fontsize=8.5)
    save(fig, "recall")


def alpha():
    fig, axes = two(1.9)
    for d, ax in axes.items():
        data = load(f"results/retrieval/alpha_{d}.json")
        xs, ys = zip(*[(c["alpha"], c["mrr"]) for c in data["curve"]])
        ax.plot(xs, ys, "o-", color=BLUE)
        best = data["best_alpha"]
        ax.plot(best, max(ys), "o", ms=10, mfc="none", mec=ORANGE, mew=1.8)
        ax.annotate(f"chosen: {best}", (best, max(ys)), xytext=(0, -24), textcoords="offset points", ha="center",
                    fontsize=8.5, bbox={"fc": "white", "ec": "none", "pad": 1})
        ax.set(title=NAMES[d], xlabel="Weight of the embeddings (0 = BM25 only)")
        ax.margins(y=0.22)
    axes["scifact"].set_ylabel("MRR, validation")
    save(fig, "alpha")


def training():
    rows, epochs = [], []
    for line in open("report/training_log.txt"):
        m = re.match(r"epoch (\d)/3, step (\d+)/(\d+), loss ([\d.]+)", line)
        if m:
            rows.append((int(m[1]), int(m[2]), int(m[3]), float(m[4])))
        elif line.startswith("{"):
            epochs.append(ast.literal_eval(line))
    xs, ys, last = [], [], (0, 0, 0.0)
    for epoch, step, total, mean in rows:  # the log has the mean since the start of the epoch
        prev_step, prev_mean = (last[1], last[2]) if last[0] == epoch else (0, 0.0)
        ys.append((mean * step - prev_mean * prev_step) / (step - prev_step))
        xs.append(epoch - 1 + step / total)
        last = (epoch, step, mean)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.2))
    a.plot(xs, ys, "o-", color=BLUE, ms=3.5)
    a.set(title="Training loss", xlabel="Epoch", ylim=(0, None), xticks=[0, 1, 2, 3])
    for key, name, color, style in (("val_pair_accuracy", "Accuracy", GREY, "^:"),
                                    ("val_pair_macro_f1", "Macro-F1", BLUE, "o-")):
        b.plot([1, 2, 3], [e[key] for e in epochs], style, color=color, label=name)
        for e in epochs:
            b.annotate(f"{e[key]:.3f}", (e["epoch"], e[key]), xytext=(0, 6), textcoords="offset points",
                       ha="center", fontsize=8.5)
    b.set(title="Score on the validation pairs", xlabel="Epoch", ylim=(0.6, 0.95), xlim=(0.7, 3.3), xticks=[1, 2, 3])
    b.legend(loc="upper right", ncol=2, fontsize=8.5)
    save(fig, "training")


def threshold():
    fig, axes = two(sharey=True)
    tuning = load("results/end_to_end/tuning.json")
    for d, ax in axes.items():
        for key, name, color, style in (("finetuned_rerank", "After training", BLUE, "o-"),
                                        ("zeroshot_rerank", "Before training", GREY, "^:")):
            t = tuning[f"{d}/{key}"]
            xs, ys = zip(*[(c["threshold"], c["macro_f1"]) for c in t["curve"]])
            ax.plot(xs, ys, style, color=color, ms=4, label=name)
            ax.plot(t["threshold"], max(ys), "o", ms=10, mfc="none", mec=ORANGE, mew=1.8)
        ax.set(title=NAMES[d], xlabel="Threshold", ylim=(0.3, 0.8))
    axes["scifact"].set_ylabel("Macro-F1, validation")
    axes["climate_fever"].legend(loc="upper left", fontsize=8.5)
    save(fig, "threshold")


def verdict():
    systems = [("majority", "Most frequent label"), ("claim_only", "Claim only"),
               ("zeroshot_rerank", "Before training"), ("finetuned_bm25", "Trained, BM25"),
               ("finetuned_rerank", "Trained, main system"), ("finetuned_oracle", "Trained, gold documents")]
    fig, axes = two(2.2, sharey=True)
    for d, ax in axes.items():
        data = load(f"results/end_to_end/{d}_test.json")
        for i, (key, _) in enumerate(systems):
            m, y = data[key], len(systems) - i
            ax.plot(m["macro_f1_ci95"], [y, y], color=LIGHT, lw=5, solid_capstyle="round")
            ax.plot(m["macro_f1"], y, "o", color=BLUE, ms=6)
            ax.text(1.0, y, f"{m['macro_f1']:.3f}", va="center", ha="right")
        n = data["majority"]["n"]
        ax.set(xlim=(0.1, 1.01), ylim=(0.4, len(systems) + 0.6), title=f"{NAMES[d]} ({n} claims)",
               xticks=[0.2, 0.4, 0.6, 0.8])
        ax.set_yticks(range(len(systems), 0, -1), [n for _, n in systems])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
    save(fig, "verdict")


def reading():
    data = load("results/ablations/ablations.json")["results"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.1), sharey=True)
    for d, color, style in (("scifact", BLUE, "o-"), ("climate_fever", ORANGE, "s--")):
        k = data[d]["k"]
        a.plot(range(4), [k[x]["test_macro_f1"] for x in ("1", "3", "5", "10")], style, color=color, label=NAMES[d])
    a.set(title="Documents read", ylabel="Macro-F1, test", ylim=(0.4, 0.8))
    a.set_xticks(range(4), ["1", "3", "5", "10"])
    a.legend(loc="lower right", fontsize=8.5)
    s = data["scifact"]["max_sentences"]
    b.plot(range(4), [s[x]["test_macro_f1"] for x in ("1", "3", "5", "None")], "o-", color=BLUE)
    b.set(title="Sentences read per abstract (SciFact)")
    b.set_xticks(range(4), ["1", "3", "5", "all"])
    save(fig, "reading")


def answers():
    """How many times each answer is given on the test claims, before and after training."""
    fig, axes = two(1.75, sharey=True)
    labels = [("SUPPORTS", "Supported", BLUE), ("REFUTES", "Refuted", ORANGE), ("NOT_ENOUGH_INFO", "Not enough", "#9aa8bf")]
    for d, ax in axes.items():
        data = load(f"results/end_to_end/{d}_test.json")
        before, after = data["zeroshot_rerank"]["confusion"], data["finetuned_rerank"]["confusion"]
        rows = [("Correct labels", {k: sum(after[k].values()) for k, *_ in labels}),
                ("After training", {k: sum(after[g][k] for g in after) for k, *_ in labels}),
                ("Before training", {k: sum(before[g][k] for g in before) for k, *_ in labels})]
        for y, (_, counts) in enumerate(rows):
            left = 0
            for key, name, color in labels:
                n = counts[key]
                ax.barh(y, n, left=left, color=color, edgecolor="white", lw=1.5, height=0.66, label=name if y == 0 else None)
                ax.text(left + n / 2, y, n, ha="center", va="center", color="white" if color != "#9aa8bf" else "black", fontsize=9)
                left += n
        ax.set_yticks(range(3), [r[0] for r in rows])
        ax.set(title=NAMES[d], xticks=[])
        ax.grid(visible=False)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    handles, names = axes["scifact"].get_legend_handles_labels()
    fig.tight_layout(pad=0.5, w_pad=1.6, rect=(0, 0.12, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=8.5)
    fig.savefig(OUT / "answers.pdf")
    plt.close(fig)


def calibration():
    fig, axes = two(2.1, sharey=True)
    data = load("results/error_analysis/summary.json")["datasets"]
    for d, ax in axes.items():
        cal = data[d]["calibration"]
        ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
        ax.text(0.17, 0.24, "perfect", color="#45536c", fontsize=8.5, rotation=33, ha="center")
        ax.plot([c["mean_confidence"] for c in cal], [c["accuracy"] for c in cal], "o-", color=BLUE)
        for c in cal:
            ax.annotate(c["n"], (c["mean_confidence"], c["accuracy"]), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8.5)
        ax.set(title=NAMES[d], xlabel="Average confidence", xlim=(0, 1.04), ylim=(0, 1.04))
    axes["scifact"].set_ylabel("Share of correct answers")
    save(fig, "calibration")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for figure in (recall, alpha, training, threshold, verdict, reading, answers, calibration):
        figure()
