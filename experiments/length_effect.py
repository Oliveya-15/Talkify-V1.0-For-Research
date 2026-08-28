"""
Does document length (page count) correlate with how much of the document
is boilerplate? Runs over the full 14-document set (language-agnostic
character-level measurement, so the two French documents are included here
even though they have no QA coverage).

Run from the project root:
    python3 experiments/length_effect.py

Outputs:
    results/length_effect.csv
    Prints Pearson and Spearman correlation coefficients.
"""
import os
import sys
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import pearsonr, spearmanr
from src.pdf_processing.extract import extract_document
from src.cleaning.boilerplate import clean_document, CleaningConfig

DATA_DIR = "data/documents"
RESULTS_DIR = "results"


def main():
    doc_filenames = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".pdf"))
    config = CleaningConfig()  # default: threshold=0.5

    rows = []
    for fname in doc_filenames:
        doc = extract_document(os.path.join(DATA_DIR, fname), source_name=fname)
        _, report, removed_stats = clean_document(doc, config)
        total_removed = sum(r for r, _ in removed_stats.values())
        total_orig = sum(o for _, o in removed_stats.values())
        pct = 100 * total_removed / total_orig if total_orig else 0.0
        rows.append(dict(document=fname, num_pages=doc.num_pages,
                          num_signatures=len(report.signatures), pct_chars_removed=pct))

    pages = [r["num_pages"] for r in rows]
    pct = [r["pct_chars_removed"] for r in rows]

    pear_r, pear_p = pearsonr(pages, pct)
    spear_r, spear_p = spearmanr(pages, pct)

    print("document, pages, pct_chars_removed")
    for r in sorted(rows, key=lambda x: x["num_pages"]):
        print(f"  {r['document']}: {r['num_pages']}p, {r['pct_chars_removed']:.2f}%")

    print(f"\nPearson r = {pear_r:.3f} (p={pear_p:.3f})")
    print(f"Spearman rho = {spear_r:.3f} (p={spear_p:.3f})")

    with open(os.path.join(RESULTS_DIR, "length_effect.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["document", "num_pages", "num_signatures", "pct_chars_removed"])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(RESULTS_DIR, "length_effect_correlation.txt"), "w") as f:
        f.write(f"Pearson r = {pear_r:.4f} (p={pear_p:.4f})\n")
        f.write(f"Spearman rho = {spear_r:.4f} (p={spear_p:.4f})\n")
        f.write(f"n = {len(rows)} documents\n")

    print("\nSaved results/length_effect.csv and results/length_effect_correlation.txt")


if __name__ == "__main__":
    main()
