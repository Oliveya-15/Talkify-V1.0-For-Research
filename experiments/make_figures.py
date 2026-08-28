"""
Generates every figure used in the paper, strictly from the CSV/JSON files
already written by run_experiment.py, threshold_sensitivity.py, and
length_effect.py. Run those three scripts first.

    python3 experiments/make_figures.py
"""
import json
import os
import sys
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def fig_recall_mrr_comparison():
    with open(os.path.join(RESULTS_DIR, "main_results.json")) as f:
        d = json.load(f)
    b, c = d["baseline_summary"], d["cleaned_summary"]
    metrics = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr"]
    labels = ["Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR"]
    b_vals = [b[m] for m in metrics]
    c_vals = [c[m] for m in metrics]

    x = range(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - w/2 for i in x], b_vals, width=w, label="Baseline (no cleaning)", color="#c0524a")
    ax.bar([i + w/2 for i in x], c_vals, width=w, label="Cleaned", color="#3a7ca5")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Retrieval accuracy: Baseline vs. Cleaned pipeline (n=72 questions)")
    for i, v in enumerate(b_vals):
        ax.text(i - w/2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(c_vals):
        ax.text(i + w/2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "recall_mrr_comparison.png"))
    plt.close(fig)


def fig_contamination_comparison():
    with open(os.path.join(RESULTS_DIR, "main_results.json")) as f:
        d = json.load(f)
    b, c = d["baseline_summary"], d["cleaned_summary"]
    labels = ["Baseline\n(no cleaning)", "Cleaned"]
    contam_ratio = [b["mean_contamination_ratio_top5"] * 100, c["mean_contamination_ratio_top5"] * 100]
    contam_count = [b["mean_contaminated_chunks_in_top5"], c["mean_contaminated_chunks_in_top5"]]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2))
    axes[0].bar(labels, contam_ratio, color=["#c0524a", "#3a7ca5"])
    axes[0].set_ylabel("Mean % boilerplate characters\nin top-5 retrieved chunks")
    axes[0].set_title("(a) Contamination ratio")
    for i, v in enumerate(contam_ratio):
        axes[0].text(i, v + 0.05, f"{v:.2f}%", ha="center")

    axes[1].bar(labels, contam_count, color=["#c0524a", "#3a7ca5"])
    axes[1].set_ylabel("Mean # contaminated chunks\nper query (of top-5, ratio\u226530%)")
    axes[1].set_title("(b) Contaminated chunk count")
    for i, v in enumerate(contam_count):
        axes[1].text(i, v + 0.01, f"{v:.2f}", ha="center")

    fig.suptitle("Boilerplate contamination of retrieved chunks (n=72 questions)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "contamination_comparison.png"))
    plt.close(fig)


def fig_threshold_sensitivity():
    rows = []
    with open(os.path.join(RESULTS_DIR, "threshold_sensitivity.csv")) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    thresholds = [float(r["threshold"]) for r in rows]
    pct_removed = [float(r["pct_chars_removed"]) for r in rows]
    recall5 = [float(r["recall@5"]) for r in rows]
    mrr = [float(r["mrr"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(thresholds, pct_removed, "o-", color="#c0524a", label="% characters removed")
    ax1.set_xlabel("Repetition threshold (fraction of pages a line must repeat on)")
    ax1.set_ylabel("% of document characters removed", color="#c0524a")
    ax1.tick_params(axis="y", labelcolor="#c0524a")

    ax2 = ax1.twinx()
    ax2.plot(thresholds, recall5, "s--", color="#3a7ca5", label="Recall@5")
    ax2.plot(thresholds, mrr, "^--", color="#2e7d32", label="MRR")
    ax2.set_ylabel("Retrieval metric", color="#3a7ca5")
    ax2.set_ylim(0, 1.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    ax1.set_title("Threshold sensitivity: cleaning aggressiveness vs. retrieval accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "threshold_sensitivity.png"))
    plt.close(fig)


def fig_length_effect():
    rows = []
    with open(os.path.join(RESULTS_DIR, "length_effect.csv")) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    pages = [int(r["num_pages"]) for r in rows]
    pct = [float(r["pct_chars_removed"]) for r in rows]
    names = [r["document"].replace("_", " ").replace(".pdf", "") for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(pages, pct, s=60, color="#3a7ca5", zorder=3)
    for x, y, n in zip(pages, pct, names):
        ax.annotate(n, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Document length (pages)")
    ax.set_ylabel("% of document characters flagged as boilerplate")
    ax.set_title("Document length vs. boilerplate contamination (n=14 documents)")
    with open(os.path.join(RESULTS_DIR, "length_effect_correlation.txt")) as f:
        corr_text = f.read()
    ax.text(0.02, 0.95, corr_text.replace("\n", "\n"), transform=ax.transAxes,
            fontsize=8, va="top", bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "length_effect.png"))
    plt.close(fig)


def fig_order_invariant_ablation():
    rows = []
    with open(os.path.join(RESULTS_DIR, "order_invariant_ablation.csv")) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    labels = ["Sequential\n(order_invariant=False)", "Token-sorted\n(order_invariant=True)"]
    sigs = [int(r["num_signatures"]) for r in rows]
    pct = [float(r["pct_chars_removed"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].bar(labels, sigs, color=["#9e9e9e", "#3a7ca5"])
    axes[0].set_ylabel("# boilerplate signatures detected")
    axes[0].set_title("(a) Signatures found")
    for i, v in enumerate(sigs):
        axes[0].text(i, v + 0.2, str(v), ha="center")

    axes[1].bar(labels, pct, color=["#9e9e9e", "#3a7ca5"])
    axes[1].set_ylabel("% of characters removed")
    axes[1].set_title("(b) Characters removed")
    for i, v in enumerate(pct):
        axes[1].text(i, v + 0.02, f"{v:.2f}%", ha="center")

    fig.suptitle("Effect of order-invariant normalization on detection")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "order_invariant_ablation.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_recall_mrr_comparison()
    fig_contamination_comparison()
    fig_threshold_sensitivity()
    fig_length_effect()
    fig_order_invariant_ablation()
    print("Saved 5 figures to figures/")
