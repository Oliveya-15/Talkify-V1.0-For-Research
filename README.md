# Talkify Research Edition — Does Boilerplate Text Hurt RAG Retrieval?

This is [Talkify](https://github.com/Oliveya-15/Talkify-Deployed) — the original PDF-chat
Streamlit app — extended with a small, controlled research study: does removing repeating
PDF headers/footers/boilerplate before chunking change retrieval accuracy in a RAG pipeline?

The original **Chat** mode is unchanged. A new **Research mode** tab lets you upload a PDF,
toggle a lightweight cleaning heuristic on/off, and compare retrieval behavior side by side.
The `research/paper.docx` document reports a full controlled experiment on 14 real PDFs and
72 hand-verified questions.

**Headline, honest result:** cleaning eliminates boilerplate contamination of retrieved
chunks entirely (4.96% → 0%), but produces **no statistically significant change** in
Recall@k or MRR under TF-IDF retrieval (Wilcoxon p = 0.61). Full details, figures, and
discussion are in the paper.

## Project structure

```
app.py                      # Streamlit app: original Chat mode + new Research mode
htmlTemplates.py, *.png     # Reused from original Talkify
requirements.txt
src/
  pdf_processing/extract.py # pdfplumber-based extraction with per-line bounding boxes
  cleaning/boilerplate.py   # the header/footer/boilerplate detector + cleaner
  chunking/chunk.py         # same chunking config as Talkify (1000/200)
  embeddings/embed.py       # spaCy fallback (see "Retrieval backend" below)
  retrieval/tfidf_index.py  # TF-IDF retrieval index (primary, used in the paper's results)
  retrieval/index.py        # FAISS + embeddings index (secondary/alternate backend)
  evaluation/metrics.py     # Recall@k, MRR
data/
  documents/                # 14 real PDFs used in the study
  metadata/documents.csv    # provenance for every document
  questions/qa_pairs.json   # 72 hand-verified QA pairs (document + gold page per question)
experiments/
  run_experiment.py         # main Baseline vs Cleaned comparison
  threshold_sensitivity.py  # threshold sweep + order-invariant ablation
  length_effect.py          # document length vs contamination correlation
  make_figures.py           # regenerates every figure from the saved results
results/                    # CSV/JSON outputs of the experiments above (already generated)
figures/                    # PNG figures used in the paper (already generated)
research/
  build_paper.js            # docx-js script that generates the paper
  paper.docx                # the final research paper
```

## Running the app locally (Windows/Mac/Linux)

```bash
python -m venv venv
venv\Scripts\activate            # Windows: venv\Scripts\activate.bat / macOS-Linux: source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_md   # needed for Research mode's default embedding backend
streamlit run app.py
```

**Chat mode** needs a `GROQ_API_KEY` in a `.env` file (get a free key at console.groq.com) —
exactly as the original Talkify did. **Research mode does not need any API key** — it runs
entirely offline using TF-IDF / spaCy.

## Reproducing the experiments

```bash
python experiments/run_experiment.py          # -> results/main_results.json, main_summary.csv, contamination.csv
python experiments/threshold_sensitivity.py    # -> results/threshold_sensitivity.csv, order_invariant_ablation.csv
python experiments/length_effect.py            # -> results/length_effect.csv
python experiments/make_figures.py             # -> figures/*.png (regenerated from the CSVs above)
```

All of this runs on CPU only, in a few minutes total, with no GPU and no paid API calls.

## Rebuilding the paper

```bash
cd research
npm install docx      # if not already available
node build_paper.js   # -> research/paper.docx
```

## A few honest notes on deviations from a "pure" reproduction of Talkify

These are also documented inline in the code and in the paper's Methodology/Limitations
sections — flagged here too so they're not missed:

1. **Extraction library.** The research pipeline uses `pdfplumber` instead of Talkify's
   original `PyPDF2`, for both the Baseline and Cleaned pipeline, specifically because
   pdfplumber exposes per-line bounding boxes that the cleaning step needs to know where a
   line sits on the page. Using the same extractor for both pipelines keeps extraction itself
   a controlled variable — the *only* thing that differs between them is the cleaning step.
   Talkify's live Chat mode is untouched and still uses PyPDF2.

2. **Retrieval backend.** Talkify's Chat mode embeds with
   `sentence-transformers/all-MiniLM-L6-v2` via Hugging Face. The sandboxed environment this
   research project was built in has network access to PyPI/npm/GitHub but not to
   `huggingface.co`, so the reproducible experiment scripts use **TF-IDF cosine similarity**
   instead — which also turned out to be a better fit for this dataset's numeric/fact-lookup
   questions than an offline dense-vector alternative (spaCy word vectors) that was piloted
   and rejected for weaker retrieval quality. `src/embeddings/embed.py` documents this in
   full and includes a `sentence-transformers` code path for anyone running with normal
   internet access.

3. **Dataset provenance.** All 14 PDFs come from the public test-fixture corpora of
   well-known open-source PDF libraries (pdfplumber, Unstructured, camelot, PyMuPDF), which
   bundle real-world documents (not synthetic ones) specifically for testing extraction
   robustness. Every file was individually screened for copyright/reproduction restrictions;
   one candidate was dropped after this check. See `data/metadata/documents.csv` for full
   provenance of every included document.

## What's genuinely real here vs. what's disclosed as a substitution

Every number in `results/` and `research/paper.docx` comes from code in this repository
actually being run — nothing was invented or hand-typed. The two deviations above (extractor
library, retrieval backend) are deliberate, disclosed engineering choices made for controlled
comparison and environment constraints, not shortcuts hidden from the results.
