"""
Threshold-sensitivity ablation: sweeps the cleaning heuristic's repetition
threshold and re-runs the full baseline-vs-cleaned comparison at each
setting, plus an ablation on the order_invariant normalization flag.

Run from the project root:
    python3 experiments/threshold_sensitivity.py

Outputs:
    results/threshold_sensitivity.csv
    results/order_invariant_ablation.csv
"""
import os
import sys
import csv
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pdf_processing.extract import extract_document
from src.cleaning.boilerplate import clean_document, CleaningConfig
from src.chunking.chunk import chunk_pages
from src.retrieval.tfidf_index import build_tfidf_index
from src.evaluation.metrics import recall_at_k, reciprocal_rank

DATA_DIR = "data/documents"
QA_PATH = "data/questions/qa_pairs.json"
RESULTS_DIR = "results"
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def build_and_eval(doc_filenames, qa_list, config):
    all_chunks = []
    total_signatures = 0
    total_removed_chars = 0
    total_orig_chars = 0
    for fname in doc_filenames:
        doc = extract_document(os.path.join(DATA_DIR, fname), source_name=fname)
        pages_text, report, removed_stats = clean_document(doc, config)
        chunks = chunk_pages(pages_text, fname)
        all_chunks.extend(chunks)
        total_signatures += len(report.signatures)
        total_removed_chars += sum(r for r, _ in removed_stats.values())
        total_orig_chars += sum(o for _, o in removed_stats.values())

    index = build_tfidf_index(all_chunks)

    recalls = {k: [] for k in [1, 3, 5, 10]}
    mrrs = []
    for qa in qa_list:
        ranked = [c for c, _ in index.search(qa["question"], k=10)]
        for k in recalls:
            recalls[k].append(recall_at_k(ranked, qa["document"], qa["gold_pages"], k))
        mrrs.append(reciprocal_rank(ranked, qa["document"], qa["gold_pages"]))

    n = len(qa_list)
    return dict(
        num_signatures=total_signatures,
        pct_chars_removed=100 * total_removed_chars / total_orig_chars if total_orig_chars else 0.0,
        num_chunks=len(all_chunks),
        **{f"recall@{k}": sum(v) / n for k, v in recalls.items()},
        mrr=sum(mrrs) / n,
    )


def main():
    doc_filenames = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".pdf"))
    with open(QA_PATH) as f:
        qa_list = json.load(f)

    print("=== Threshold sensitivity sweep ===")
    rows = []
    for thr in THRESHOLDS:
        config = CleaningConfig(repetition_threshold=thr)
        stats = build_and_eval(doc_filenames, qa_list, config)
        stats["threshold"] = thr
        rows.append(stats)
        print(f"threshold={thr}: signatures={stats['num_signatures']} "
              f"chars_removed={stats['pct_chars_removed']:.2f}% "
              f"recall@5={stats['recall@5']:.3f} mrr={stats['mrr']:.3f}")

    with open(os.path.join(RESULTS_DIR, "threshold_sensitivity.csv"), "w", newline="") as f:
        fieldnames = ["threshold", "num_signatures", "pct_chars_removed", "num_chunks",
                      "recall@1", "recall@3", "recall@5", "recall@10", "mrr"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    print("\n=== order_invariant normalization ablation (threshold=0.5) ===")
    ab_rows = []
    for oi in [False, True]:
        config = CleaningConfig(repetition_threshold=0.5, order_invariant=oi)
        stats = build_and_eval(doc_filenames, qa_list, config)
        stats["order_invariant"] = oi
        ab_rows.append(stats)
        print(f"order_invariant={oi}: signatures={stats['num_signatures']} "
              f"chars_removed={stats['pct_chars_removed']:.2f}%")

    with open(os.path.join(RESULTS_DIR, "order_invariant_ablation.csv"), "w", newline="") as f:
        fieldnames = ["order_invariant", "num_signatures", "pct_chars_removed", "num_chunks",
                      "recall@1", "recall@3", "recall@5", "recall@10", "mrr"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in ab_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    print("\nSaved results/threshold_sensitivity.csv and results/order_invariant_ablation.csv")


if __name__ == "__main__":
    main()
