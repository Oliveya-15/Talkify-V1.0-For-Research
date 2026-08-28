"""
Main experiment: Baseline (no cleaning) vs Cleaned (boilerplate removed)
RAG retrieval pipelines, evaluated over the same combined multi-document
index (this mirrors how Talkify is actually used -- multiple PDFs uploaded
and indexed together in one session).

Run from the project root:
    python3 experiments/run_experiment.py

Outputs:
    results/main_results.json        -- per-question results, both pipelines
    results/main_summary.csv         -- aggregate Recall@k / MRR table
    results/contamination.csv        -- per-document boilerplate stats
"""
import json
import os
import sys
import csv
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pdf_processing.extract import extract_document
from src.cleaning.boilerplate import clean_document, raw_pages_text, boilerplate_char_mask, CleaningConfig
from src.chunking.chunk import chunk_pages
from src.retrieval.tfidf_index import build_tfidf_index
from src.evaluation.metrics import recall_at_k, reciprocal_rank

DATA_DIR = "data/documents"
QA_PATH = "data/questions/qa_pairs.json"
RESULTS_DIR = "results"
K_VALUES = [1, 3, 5, 10]

os.makedirs(RESULTS_DIR, exist_ok=True)


def _chunk_level_contamination(chunks, mask_by_page):
    """Precise, chunk-level contamination ratios (not a page-level average):
    for every chunk, locates its exact text within its source page's full
    text and measures what fraction of ITS OWN characters were marked as
    boilerplate by the cleaning detector. Returns {chunk_id: ratio}."""
    ratios = {}
    cursors = {}  # (source, page) -> search cursor, so repeated/overlapping chunks resolve in order
    for c in chunks:
        page_text, mask = mask_by_page.get((c.source, c.page), (None, None))
        if page_text is None or len(c.text) == 0:
            ratios[c.chunk_id] = 0.0
            continue
        key = (c.source, c.page)
        start = cursors.get(key, 0)
        idx = page_text.find(c.text, start)
        if idx == -1:
            idx = page_text.find(c.text)  # fallback: search from the beginning
        if idx == -1:
            ratios[c.chunk_id] = 0.0
            continue
        end = idx + len(c.text)
        cursors[key] = idx + 1  # allow overlap-driven re-finds to advance
        span_mask = mask[idx:end]
        ratios[c.chunk_id] = float(span_mask.mean()) if len(span_mask) else 0.0
    return ratios


def build_pipeline(doc_filenames, config: CleaningConfig, cleaned: bool):
    """Extracts + (optionally) cleans + chunks every document, returns a
    combined TF-IDF index plus per-document contamination bookkeeping and a
    chunk_id -> contamination_ratio map (chunk-level, precise)."""
    all_chunks = []
    contamination = {}  # doc filename -> dict of stats
    chunk_contam_ratio = {}  # chunk_id -> ratio (only meaningful for baseline)

    for fname in doc_filenames:
        path = os.path.join(DATA_DIR, fname)
        doc = extract_document(path, source_name=fname)

        # boilerplate_char_mask always reflects what the CLEANED pipeline
        # would remove -- used both to actually clean (if cleaned=True) and,
        # for the baseline, purely as a labeling function to measure how
        # much boilerplate leaked into baseline chunks.
        mask_by_page_raw, report = boilerplate_char_mask(doc, config)

        if cleaned:
            pages_text, _, removed_stats = clean_document(doc, config)
        else:
            pages_text = raw_pages_text(doc)
            _, _, removed_stats = clean_document(doc, config)

        chunks = chunk_pages(pages_text, fname)
        all_chunks.extend(chunks)

        if not cleaned:
            mask_by_page = {(fname, pg): v for pg, v in mask_by_page_raw.items()}
            ratios = _chunk_level_contamination(chunks, mask_by_page)
            chunk_contam_ratio.update(ratios)

        total_removed = sum(r for r, _ in removed_stats.values())
        total_orig = sum(o for _, o in removed_stats.values())
        contamination[fname] = dict(
            num_pages=doc.num_pages,
            num_signatures=len(report.signatures),
            total_removed_chars=total_removed,
            total_orig_chars=total_orig,
            pct_removed=(100 * total_removed / total_orig) if total_orig else 0.0,
        )

    index = build_tfidf_index(all_chunks)
    return index, contamination, chunk_contam_ratio


def evaluate_pipeline(index, qa_list, chunk_contam_ratio, k_values=K_VALUES, contamination_threshold=0.3):
    per_question = []
    for qa in qa_list:
        ranked = [c for c, _ in index.search(qa["question"], k=max(k_values))]
        row = {"id": qa["id"], "document": qa["document"]}
        for k in k_values:
            row[f"recall@{k}"] = recall_at_k(ranked, qa["document"], qa["gold_pages"], k)
        row["mrr"] = reciprocal_rank(ranked, qa["document"], qa["gold_pages"])

        top5 = ranked[:5]
        ratios = [chunk_contam_ratio.get(c.chunk_id, 0.0) for c in top5]
        row["contaminated_in_top5"] = sum(1 for r in ratios if r >= contamination_threshold)
        row["mean_contamination_ratio_top5"] = sum(ratios) / len(ratios) if ratios else 0.0
        row["top5_sources"] = [(c.source, c.page) for c in top5]
        per_question.append(row)
    return per_question


def summarize(per_question, k_values=K_VALUES):
    n = len(per_question)
    summary = {}
    for k in k_values:
        summary[f"recall@{k}"] = sum(r[f"recall@{k}"] for r in per_question) / n
    summary["mrr"] = sum(r["mrr"] for r in per_question) / n
    summary["mean_contaminated_chunks_in_top5"] = sum(r["contaminated_in_top5"] for r in per_question) / n
    summary["mean_contamination_ratio_top5"] = sum(r["mean_contamination_ratio_top5"] for r in per_question) / n
    summary["n_questions"] = n
    return summary


def main():
    doc_filenames = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".pdf"))
    with open(QA_PATH) as f:
        qa_list = json.load(f)

    print(f"Documents: {len(doc_filenames)} | Questions: {len(qa_list)}")

    default_config = CleaningConfig()  # header=0.12, footer=0.10, threshold=0.5, order_invariant=True

    t0 = time.time()
    print("Building BASELINE pipeline (no cleaning)...")
    baseline_index, baseline_contam, baseline_chunk_ratios = build_pipeline(doc_filenames, default_config, cleaned=False)
    print(f"  {len(baseline_index.chunks)} chunks indexed in {time.time()-t0:.1f}s")

    t0 = time.time()
    print("Building CLEANED pipeline (boilerplate removed)...")
    cleaned_index, cleaned_contam, cleaned_chunk_ratios = build_pipeline(doc_filenames, default_config, cleaned=True)
    print(f"  {len(cleaned_index.chunks)} chunks indexed in {time.time()-t0:.1f}s")

    print("Evaluating BASELINE...")
    baseline_results = evaluate_pipeline(baseline_index, qa_list, baseline_chunk_ratios)
    print("Evaluating CLEANED...")
    cleaned_results = evaluate_pipeline(cleaned_index, qa_list, cleaned_chunk_ratios)

    baseline_summary = summarize(baseline_results)
    cleaned_summary = summarize(cleaned_results)

    print("\n=== BASELINE ===")
    for k_, v in baseline_summary.items():
        print(f"  {k_}: {v}")
    print("\n=== CLEANED ===")
    for k_, v in cleaned_summary.items():
        print(f"  {k_}: {v}")

    with open(os.path.join(RESULTS_DIR, "main_results.json"), "w") as f:
        json.dump({
            "baseline_per_question": baseline_results,
            "cleaned_per_question": cleaned_results,
            "baseline_summary": baseline_summary,
            "cleaned_summary": cleaned_summary,
            "num_chunks_baseline": len(baseline_index.chunks),
            "num_chunks_cleaned": len(cleaned_index.chunks),
        }, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "main_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        metrics = list(baseline_summary.keys())
        writer.writerow(["metric", "baseline", "cleaned", "abs_change", "rel_change_pct"])
        for m in metrics:
            b, c = baseline_summary[m], cleaned_summary[m]
            abs_change = c - b
            rel = (abs_change / b * 100) if b else float("nan")
            writer.writerow([m, round(b, 4), round(c, 4), round(abs_change, 4), round(rel, 2)])

    with open(os.path.join(RESULTS_DIR, "contamination.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["document", "num_pages", "num_boilerplate_signatures", "pct_chars_removed"])
        for fname in doc_filenames:
            stats = cleaned_contam[fname]
            writer.writerow([fname, stats["num_pages"], stats["num_signatures"], round(stats["pct_removed"], 2)])

    print("\nSaved results/main_results.json, results/main_summary.csv, results/contamination.csv")


if __name__ == "__main__":
    main()
