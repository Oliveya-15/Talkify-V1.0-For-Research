const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType,
  ImageRun, PageBreak, Header, Footer, PageNumber,
  LevelFormat, VerticalAlign,
} = require("docx");
const fs = require("fs");
const path = require("path");

const FIG = path.join(__dirname, "..", "figures");

// ---------- style helpers ----------
const FONT = "Calibri";
const BODY_SIZE = 22; // 11pt
const SMALL_SIZE = 18; // 9pt

function p(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 130, ...(opts.spacing || {}) },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    children: [new TextRun({ text, font: FONT, size: opts.size || BODY_SIZE, bold: opts.bold, italics: opts.italics })],
  });
}

function rich(runs, opts = {}) {
  return new Paragraph({
    spacing: { after: 130, ...(opts.spacing || {}) },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    children: runs.map(r => new TextRun({ text: r.text, font: FONT, size: opts.size || BODY_SIZE, bold: r.bold, italics: r.italics })),
  });
}

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 140 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 200, after: 110 } });
}

function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 80, after: 260 },
    children: [new TextRun({ text, font: FONT, size: SMALL_SIZE, italics: true })],
  });
}

function bulletItem(text) {
  return new Paragraph({
    numbering: { reference: "bullet-list", level: 0 },
    spacing: { after: 90 },
    alignment: AlignmentType.JUSTIFIED,
    children: [new TextRun({ text, font: FONT, size: BODY_SIZE })],
  });
}

function refItem(text) {
  return new Paragraph({
    spacing: { after: 160 },
    indent: { left: 360, hanging: 360 },
    alignment: AlignmentType.JUSTIFIED,
    children: [new TextRun({ text, font: FONT, size: BODY_SIZE })],
  });
}

function cellText(text, opts = {}) {
  return new TableCell({
    width: { size: opts.width || 2000, type: WidthType.DXA },
    shading: opts.shading ? { type: ShadingType.CLEAR, color: "auto", fill: opts.shading } : undefined,
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.LEFT,
      children: [new TextRun({ text: String(text), font: FONT, size: opts.size || SMALL_SIZE, bold: opts.bold })],
    })],
  });
}

function makeTable(headerRow, rows, colWidths) {
  const headerCells = headerRow.map((t, i) => cellText(t, { width: colWidths[i], bold: true, shading: "D9E2F3", align: AlignmentType.CENTER }));
  const bodyRows = rows.map((r, ri) => new TableRow({
    children: r.map((t, i) => cellText(t, { width: colWidths[i], align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, shading: ri % 2 === 1 ? "F2F2F2" : undefined })),
  }));
  return new Table({
    width: { size: colWidths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [new TableRow({ children: headerCells, tableHeader: true }), ...bodyRows],
  });
}

function figureImage(filename, w, h) {
  const data = fs.readFileSync(path.join(FIG, filename));
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 220, after: 40 },
    children: [new ImageRun({ type: "png", data, transformation: { width: w, height: h } })],
  });
}

// ============================================================
// TITLE PAGE
// ============================================================
const titlePage = [
  new Paragraph({ spacing: { before: 1800 }, children: [] }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 400 },
    children: [new TextRun({
      text: "Does Boilerplate Text Hurt Retrieval-Augmented Generation? An Empirical Study of Header and Footer Noise in PDF-Based RAG",
      font: FONT, size: 32, bold: true,
    })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 700 },
    children: [new TextRun({ text: "Oliveya Choudhury", font: FONT, size: 26 })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 80 },
    children: [new TextRun({ text: "Master of Computer Applications, MAKAUT", font: FONT, size: 22, italics: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 80 },
    children: [new TextRun({ text: "choudhuryoliveya15@gmail.com", font: FONT, size: 22, italics: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 1400 },
    children: [new TextRun({ text: "August 2026", font: FONT, size: 22 })],
  }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ============================================================
// ABSTRACT
// ============================================================
const abstractSection = [
  h1("Abstract"),
  p("Real-world PDFs fed into Retrieval-Augmented Generation (RAG) pipelines routinely carry repeating headers, footers, page numbers, and letterhead text that get extracted along with the actual content. Practitioners have informally flagged this as a nuisance, but its effect on retrieval accuracy has not been isolated and measured in a controlled way. This paper builds a lightweight, explainable, position- and repetition-based heuristic that detects and removes such boilerplate before chunking, and compares it against an otherwise identical baseline pipeline across 14 real multi-page PDFs (183 pages total; government reports, technical standards, academic papers, software documentation, and corporate disclosures) and 72 hand-verified question-answer pairs, each anchored to a specific document and page."),
  p("Removing boilerplate eliminates contamination of retrieved chunks entirely, from a mean of 4.96% boilerplate-character content in the top-5 retrieved chunks down to 0%. However, it produces no statistically significant change in Recall@k or Mean Reciprocal Rank (MRR) under TF-IDF retrieval (Wilcoxon signed-rank test on paired MRR, p = 0.61), a pattern that holds even within the subset of documents where boilerplate was actually detected. A threshold-sensitivity sweep over the cleaning heuristic's repetition threshold and an ablation on an order-invariant line-matching fix -- motivated by a real verso/recto footer-ordering failure discovered during development -- both reinforce this picture: retrieval accuracy stays essentially flat regardless of how aggressively boilerplate is removed, while the amount of text removed varies substantially."),
  p("A plausible explanation is that TF-IDF's inverse-document-frequency weighting already discounts highly repetitive terms, so removing them explicitly changes what is stored in a chunk far more than it changes how that chunk is ranked. The result is a modest but honest empirical contribution: header/footer cleaning is a cheap, effective way to keep retrieved context free of noise -- useful for token economy and answer readability -- but its benefit should not be assumed to show up as a retrieval-accuracy improvement, at least not under keyword-based retrieval."),
  rich([{ text: "Keywords: ", bold: true }, { text: "Retrieval-Augmented Generation; PDF text extraction; document preprocessing; boilerplate removal; header/footer detection; information retrieval evaluation; TF-IDF" }]),
];

// ============================================================
// INTRODUCTION / PROBLEM / MOTIVATION / RQs
// ============================================================
const introSection = [
  h1("1. Introduction"),
  p("Retrieval-Augmented Generation (RAG) has become the default way to let a large language model answer questions grounded in a specific set of documents: text is extracted from source files, split into chunks, embedded, indexed, and at query time the most relevant chunks are retrieved and passed to the model as context (Lewis et al., 2020). A large share of real deployments -- including student projects, internal knowledge-base assistants, and document-chat tools -- point this pipeline at PDFs, because PDF is the default export format for reports, standards, forms, circulars, and papers."),
  p("Most tutorials and small RAG projects extract PDF text the simplest way possible: read every page, concatenate the text, and chunk it. This is exactly what the author's own earlier project, Talkify (a PDF chat assistant built with PyPDF2, LangChain, and FAISS), does. This naive approach has a quiet cost. Multi-page PDFs -- government circulars, technical standards, annual reports, academic papers -- very often carry a repeating header or footer on every page: a document title, a page number, a classification-society clause reference, a company name, a \"Page X of Y\" line. Naive extraction folds this repeating text into the page's content, and naive chunking then folds it into whichever chunk happens to start or end near the top or bottom of a page."),
  p("This is a well-known nuisance in practitioner discussion of RAG pipelines, but -- as the literature review in Section 2 sets out in detail -- no small, controlled study has isolated exactly how much this affects retrieval, holding everything else in the pipeline constant, and evaluated a lightweight, explainable fix for it. That is the gap this paper fills."),
  h2("1.1 Problem Statement"),
  p("When a PDF page contains K characters of repeating header/footer template text embedded among its C characters of real content, a naive chunker has no way to distinguish the two: both end up in the same chunk, both get indexed together, and both are retrieved together whenever that chunk is selected. In the worst case, a chunk near a page boundary can be dominated by boilerplate rather than content. Three consequences follow: (a) retrieval slots (the top-k results shown to the generator) may be wasted on low-information chunks; (b) even when the right chunk is retrieved, its representation is diluted, and the generator's context window carries noise that costs tokens and can distract the model; and (c) in principle, a boilerplate-heavy chunk could be scored higher than it deserves and push a genuinely relevant chunk out of the top-k."),
  h2("1.2 Motivation"),
  p("The motivation is directly practical rather than theoretical. Talkify, like most small RAG-over-PDF projects, is routinely pointed at exactly the kind of documents studied here: circulars, standards, reports, and papers with repeating letterhead-style headers and footers. Before this project, the effect of that repeating text on retrieval quality had never actually been measured -- it was simply assumed to be harmless or assumed to be a problem, without evidence either way. This paper replaces that assumption with a measurement."),
  h2("1.3 Research Questions"),
  bulletItem("RQ1. How much of a real multi-page PDF's extracted text is boilerplate header/footer content, and how does this vary across document types and lengths?"),
  bulletItem("RQ2. Does removing this boilerplate before chunking change retrieval accuracy (Recall@k, MRR), compared to an otherwise identical baseline pipeline?"),
  bulletItem("RQ3. How much boilerplate contamination remains in the top-k retrieved chunks when cleaning is not applied, and does cleaning eliminate it?"),
  bulletItem("RQ4. How sensitive is a lightweight, repetition-based cleaning heuristic to its threshold parameter, and does more or less aggressive cleaning change retrieval accuracy?"),
  bulletItem("RQ5. Does boilerplate contamination scale with document length (page count)?"),
];

// ============================================================
// RELATED WORK / RESEARCH GAP
// ============================================================
const relatedWorkSection = [
  h1("2. Related Work"),
  p("RAG systems ground a language model's answer in retrieved passages rather than parametric memory alone (Lewis et al., 2020). Retrieval itself can be dense, using learned embeddings such as Dense Passage Retrieval (Karpukhin et al., 2020), or sparse, using classical term-weighting methods such as TF-IDF or BM25 (Robertson & Zaragoza, 2009). Karpukhin et al. (2020) note that sparse term-matching methods remain a strong, hard-to-beat baseline for retrieval tasks that hinge on specific keywords or entities -- a point directly relevant to the retrieval-backend choice made in this paper (Section 3.5.1) and revisited in the Discussion."),
  p("Removing repeating, low-information \u201cboilerplate\u201d text is a long-studied problem for HTML pages, where it is usually called main-content extraction. Kohlschutter, Fankhauser and Nejdl (2010) show that shallow, cheap text features (such as link density and text density per DOM block) are enough to separate article text from navigation and template chrome. Pomikalek (2011) formalizes this into jusText, a widely used rule-based boilerplate remover. Later work moved to learned approaches: Vogels, Ganea and Eickhoff (2018) frame boilerplate removal as structured prediction over the DOM tree (Web2Text), and Leonhardt, Anand and Khosla (2020) frame it as neural sequence labeling over a page's text blocks (BoilerNet). All four of these methods, however, depend on HTML/DOM structure -- CSS classes, tag nesting, link density -- that simply does not exist in a PDF. A PDF exposes only characters and their coordinates on a page; there is no DOM to featurize."),
  p("On the PDF side, header/footer handling shows up as an implementation detail inside larger RAG systems rather than as a variable that is isolated and measured. Hoang and Nguyen (2025) build a PDF-based RAG question-answering pipeline that includes DBSCAN-based clustering of repeated header/footer text as one preprocessing step among several -- alongside image captioning, table extraction, RAPTOR-style hierarchical indexing, and LLM fine-tuning -- and report end-to-end gains for their full system against a naive baseline that differs from it in all of these dimensions simultaneously. Their design is closely related to this paper's cleaning step, but their evaluation does not isolate what header/footer removal alone contributes; their header/footer clustering step is also reported to occasionally misidentify boundaries on documents with inconsistent formatting, which is consistent with the threshold-sensitivity behaviour found in Section 5.1 of this paper."),
  p("Zhang et al. (2024) study a related but distinct extraction-stage problem: how errors introduced by Optical Character Recognition (OCR) cascade through a RAG pipeline (their OHRBench benchmark). They explicitly motivate this by observing that prior work on RAG robustness mostly studies noise at the retrieval or chunk-relevance stage, while noise introduced earlier, during document extraction, is comparatively unexplored. Repeating structural boilerplate -- the subject of this paper -- is a different kind of extraction-stage noise from the character-level and formatting noise OCR introduces, but the two papers share the same underlying observation: extraction-stage noise in RAG pipelines is under-studied relative to retrieval-stage noise."),
  h2("2.1 Research Gap"),
  p("Putting these threads together: main-content extraction is mature for HTML but does not transfer to PDFs, which lack DOM structure; PDF-focused RAG systems do implement header/footer handling, but as one ingredient folded into a larger system rather than a variable isolated and measured on its own; and the broader RAG-robustness literature has, by its own account, focused more on retrieval-stage noise than on this kind of extraction-stage noise. No existing study, to the knowledge gathered for this paper, holds extraction, chunking, embedding, and retrieval constant and varies only the presence of a header/footer-cleaning step to measure its isolated effect on retrieval accuracy, on real PDFs, with a controlled ablation. This paper does exactly that. The claim is deliberately modest: this is a focused empirical/ablation study of one specific, common preprocessing choice, not a new detection algorithm and not a claim of being the first work to ever mention PDF headers and footers."),
];

// ============================================================
// METHODOLOGY
// ============================================================
const methodologySection = [
  h1("3. Methodology"),
  p("The study uses a controlled two-pipeline comparison. Both pipelines are built from the same extended Talkify codebase and share every stage except one: whether a boilerplate-cleaning step runs between extraction and chunking. Everything else -- the extractor, the chunker's configuration, the embedding/retrieval method, and the evaluation set -- is held fixed, so that any difference in outcomes can be attributed to the cleaning step rather than to some other confound."),
  h2("3.1 Baseline Pipeline"),
  p("The baseline pipeline extracts every page's text with no cleaning applied, splits it into chunks, and indexes the chunks. This mirrors what Talkify's original PyPDF2-based extractor effectively does in production: whatever text is on the page, including any repeating header or footer, is passed straight through to the chunker."),
  h2("3.2 Proposed Cleaning Method"),
  p("The cleaning step is deliberately simple, deterministic, and fully inspectable -- no machine learning model is involved anywhere in it. It works in four steps:"),
  bulletItem("1. Position filtering. Only lines that fall inside a header band (the top 12% of the page height by default) or a footer band (the bottom 10% by default) are ever considered as candidates. Lines in the body of the page are never touched, regardless of their text."),
  bulletItem("2. Normalization. Each candidate line is lowercased, its whitespace is collapsed, and every run of digits is replaced with a single '#' placeholder, so that \"Page 3 of 20\" and \"Page 4 of 21\" normalize to the same template."),
  bulletItem("3. Order-invariant matching. The normalized line's whitespace-separated tokens are additionally sorted alphabetically before being compared. This was added after a real failure found while testing on the 23-page marine-engineering rules document in the dataset (doc03): its footer alternates between \"48 Bureau Veritas January 2020\" and \"January 2020 Bureau Veritas 49\" on facing pages, a common verso/recto print layout. Left-to-right normalization alone caught this footer on only 12 of 23 pages (52%); sorting tokens before comparison catches it on all 23 pages (100%). Section 5.2 reports this as a controlled ablation, not just an anecdote."),
  bulletItem("4. Repetition thresholding. Across the whole document, each normalized line's coverage -- the fraction of pages on which it (or a normalized duplicate) appears in the same band -- is computed. If that fraction is at or above a configurable repetition threshold (0.5 by default, i.e. the line must repeat on at least half the pages, and on at least 2 pages), every instance of the line is removed before chunking."),
  p("Because step 1 restricts the detector to header/footer bands only, ordinary repeated content in the body of a document -- for example, a section heading that legitimately recurs -- is never at risk of being removed; this was verified directly on the Cython documentation in the dataset (doc07), whose per-section running footers change with the section title and were correctly left alone rather than being over-aggressively flagged."),
  h2("3.3 System Architecture"),
  p("The research pipeline extends Talkify's existing codebase rather than replacing it. The original chat mode (app.py's PyPDF2 extraction, LangChain chunking, FAISS vector store, and Groq-hosted LLaMA-3.3-70B conversational chain) is preserved unmodified for end users. A new src/ package adds: pdf_processing (a pdfplumber-based extractor that additionally records each line's vertical position on the page, since position information is what the cleaning step needs and PyPDF2 does not expose it); cleaning (the heuristic described above); chunking (reusing Talkify's exact RecursiveCharacterTextSplitter configuration -- 1000-character chunks, 200-character overlap -- so chunking is never a confound); retrieval (a TF-IDF cosine-similarity index, see Section 3.5.1); and evaluation (Recall@k, MRR, and contamination-ratio metrics). A new \u201cResearch mode\u201d tab was added to the Streamlit app alongside the original chat interface, letting a user upload a PDF, toggle cleaning on or off, inspect exactly which lines were flagged as boilerplate, and compare retrieved chunks side by side for a typed question."),
  h2("3.4 Dataset"),
  p("The dataset consists of 14 real, publicly available, multi-page PDFs (183 pages in total), deliberately drawn from a mix of document types so that no single genre dominates the findings: a U.S. Department of Labor WARN Act layoff report, a U.S. Federal Register regulatory notice, a marine-engineering classification-society rulebook, two academic papers (LayoutParser and Dense Passage Retrieval), open-source software reference documentation (Cython), a Quebec municipal transport master plan and a municipal committee's meeting minutes (both in French), a corporate annual report excerpt, an airline traffic-statistics report, a UK utility tariff sheet, a bank home-loan rate sheet, a training-course outline, and a machine-learning paper on computational creativity. Every document was obtained from the test-fixture corpora of well-known open-source PDF-processing libraries (pdfplumber, Unstructured, camelot, PyMuPDF), which bundle real-world documents specifically so that extraction code can be tested against realistic, messy layouts rather than synthetic ones. Every candidate file was individually screened for restrictive copyright notices before inclusion; one candidate (a database-distributed journal article carrying an explicit \u201cfurther reproduction prohibited\u201d notice) was found during this screening and excluded. Full provenance -- source repository, original filename, and document type -- is recorded in data/metadata/documents.csv for reproducibility."),
  p("Two of the fourteen documents are in French. They are included in the language-agnostic, character-level contamination and length-correlation analyses (Sections 4 and 5.3) but were not used for the English-language question-answering evaluation, since writing and verifying QA pairs requires the author to read and confirm answers directly against the source text."),
  p("Seventy-two question-answer pairs were written by hand, one document at a time, after reading that document's actual extracted text. Every question records the exact document and page (or pages) on which its answer genuinely appears; no question was written from memory or general knowledge. This (document, page) pair is what the evaluation metrics in Section 3.6 use as the relevance judgment."),
  h2("3.5 Experimental Setup"),
  p("Four experiments were run, all over the same 14-document dataset and (where applicable) the same 72-question evaluation set, entirely on a single CPU with no GPU and no paid API calls, consistent with the project's resource constraints:"),
  bulletItem("Main comparison. Baseline vs. Cleaned pipeline, combined into one multi-document index each (mirroring how Talkify is actually used, with several PDFs uploaded and indexed together in one session), evaluated on all 72 questions."),
  bulletItem("Threshold sensitivity. The cleaning heuristic's repetition threshold was swept across {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9} and the full comparison re-run at each setting."),
  bulletItem("Order-invariant ablation. The cleaning heuristic was re-run with and without the token-sorting fix described in Section 3.2, at the default 0.5 threshold."),
  bulletItem("Length-correlation analysis. For all 14 documents (including the two French-language ones), page count was correlated against the percentage of characters flagged as boilerplate."),
  h2("3.5.1 A Note on the Retrieval Backend"),
  p("Talkify's production chat mode embeds chunks with sentence-transformers/all-MiniLM-L6-v2, downloaded from Hugging Face on first use. The sandboxed environment this research pipeline was built and run in has outbound network access to package registries (PyPI, npm, GitHub) but not to huggingface.co, so the reproducible experiment scripts in this repository use TF-IDF cosine similarity (scikit-learn) as the retrieval method instead. This substitution is disclosed rather than hidden, and it is not purely a workaround: this dataset's questions are mostly short factual lookups over numeric and tabular content (rates, dates, docket numbers, totals), and a pilot run with an offline-installable dense-vector alternative (averaged spaCy word vectors, chosen because it does not require huggingface.co) retrieved the correct chunk far less reliably on exactly this kind of query than TF-IDF did. TF-IDF is also fully transparent and requires no external model weights at all, which fits the project's own constraint of using methods a single MCA student can completely understand. Section 6 (Discussion) and Section 7 (Limitations) return to what this choice does and does not imply for the results."),
  h2("3.6 Evaluation Metrics"),
  bulletItem("Recall@k. For a question with gold document D and gold page(s) P, Recall@k = 1 if at least one of the top-k retrieved chunks comes from D and one of the pages in P, else 0, averaged over all questions. k in {1, 3, 5, 10} is reported."),
  bulletItem("Mean Reciprocal Rank (MRR). The reciprocal of the rank of the first relevant chunk (by the same document/page criterion) in the ranked list, averaged over all questions; 0 if no relevant chunk appears in the top 10."),
  bulletItem("Contamination ratio. For every chunk in the baseline pipeline, the fraction of that specific chunk's own characters that fall inside a line the cleaning detector would have flagged as boilerplate, found by locating the chunk's exact text within its source page and measuring the overlap with the detector's character-level boilerplate mask. This is computed per chunk, not averaged at the page level -- an earlier, page-averaged version of this metric was found during development to dilute the signal for pages containing several chunks and was replaced with this precise, chunk-level version."),
  bulletItem("Contaminated-chunk count. Of the top-5 retrieved chunks for a question, how many have a contamination ratio >= 30%, averaged over all questions."),
];

// ============================================================
// RESULTS
// ============================================================
const resultsSection = [
  h1("4. Results"),
  h2("4.1 Retrieval Accuracy: Baseline vs. Cleaned"),
  p("Table 1 and Figure 1 show Recall@k and MRR for both pipelines over all 72 questions. Recall@10 is identical (0.792) between pipelines; the other metrics move by only 1\u20134 percentage points, and not consistently in the same direction -- Recall@1 is very slightly higher after cleaning (+1.4 points) while Recall@3 is very slightly lower (\u22122.8 points). A Wilcoxon signed-rank test on the 72 paired per-question MRR values found no statistically significant difference (statistic = 11.0, p = 0.61)."),
  makeTable(
    ["Metric", "Baseline", "Cleaned", "Abs. change", "Rel. change"],
    [
      ["Recall@1", "0.542", "0.556", "+0.014", "+2.6%"],
      ["Recall@3", "0.722", "0.694", "\u22120.028", "\u22123.8%"],
      ["Recall@5", "0.764", "0.750", "\u22120.014", "\u22121.8%"],
      ["Recall@10", "0.792", "0.792", "0.000", "0.0%"],
      ["MRR", "0.640", "0.638", "\u22120.002", "\u22120.3%"],
    ],
    [2400, 1800, 1800, 1800, 1700]
  ),
  caption("Table 1. Retrieval accuracy, Baseline vs. Cleaned pipeline, n = 72 questions."),
  figureImage("recall_mrr_comparison.png", 420, 270),
  caption("Figure 1. Recall@k and MRR, Baseline vs. Cleaned pipeline."),
  p("Restricting the comparison to the 31 questions belonging to the six documents where the cleaning detector actually found and removed boilerplate (rather than all 72, most of which come from documents with no detectable header/footer repetition) does not change this picture: Recall@1 rises slightly (0.613 \u2192 0.645), Recall@3 and Recall@5 fall slightly (0.871 \u2192 0.806 and 0.871 \u2192 0.839), Recall@10 is unchanged (0.903), and MRR is essentially unchanged (0.742 \u2192 0.743). Even where cleaning had the most to remove, it did not move ranking accuracy in a consistent direction."),
  h2("4.2 Contamination of Retrieved Chunks"),
  p("Table 1 measures whether the right chunk gets retrieved. A separate question is how much boilerplate rides along in whatever gets retrieved. Here the effect of cleaning is unambiguous. Averaged over all 72 questions, the top-5 retrieved chunks in the baseline pipeline were 4.96% boilerplate characters by content, and 0.36 of the 5 retrieved chunks per question (about 1 in 14) were contaminated above the 30% threshold. In the cleaned pipeline both figures are exactly 0%, by construction: boilerplate text was removed before chunking, so it cannot appear in any retrieved chunk."),
  figureImage("contamination_comparison.png", 440, 217),
  caption("Figure 2. Boilerplate contamination of top-5 retrieved chunks, Baseline vs. Cleaned."),
  h2("4.3 Contamination by Document"),
  p("Boilerplate was not evenly distributed across the dataset. At the default 0.5 repetition threshold, only 6 of the 14 documents had any header/footer lines cross the detection threshold at all; the other 8 had none (Table 2). Where boilerplate was present, its severity varied widely, from 0.34% of characters (the LayoutParser paper's short author-name footer) to 14.45% (a two-page bank rate sheet whose header and disclaimer footer occupy a large fraction of a very short document)."),
  makeTable(
    ["Document", "Pages", "Boilerplate signatures", "% characters removed"],
    [
      ["doc15_home_loan_rates.pdf", "2", "10", "14.45%"],
      ["doc09_reliance_annual_report.pdf", "3", "7", "9.30%"],
      ["doc02_federal_register.pdf", "15", "5", "5.35%"],
      ["doc12_energy_tariff.pdf", "2", "3", "2.68%"],
      ["doc03_diesel_engine_rules.pdf", "23", "2", "1.21%"],
      ["doc04_layoutparser_paper.pdf", "16", "1", "0.34%"],
      ["8 other documents", "2\u201365", "0", "0.00%"],
    ],
    [3600, 1200, 2400, 2300]
  ),
  caption("Table 2. Boilerplate contamination by document (default threshold = 0.5), sorted by severity."),
];

// ============================================================
// ABLATION / THRESHOLD SENSITIVITY
// ============================================================
const ablationSection = [
  h1("5. Ablation and Threshold-Sensitivity Analysis"),
  h2("5.1 Threshold Sensitivity"),
  p("The repetition threshold controls how conservative the cleaning heuristic is: a line must repeat on at least this fraction of pages to be flagged. Sweeping the threshold from 0.2 (very permissive) to 0.9 (very strict) changes how much text is removed -- from 2.25% of characters at 0.2 down to 1.26% at 0.9 -- but leaves Recall@5 completely flat at 0.750 across every setting tested, and MRR flat within a 0.003 band (0.638\u20130.641). This threshold, in other words, is a knob that changes how much boilerplate is stripped without ever noticeably changing retrieval accuracy in either direction."),
  makeTable(
    ["Threshold", "Signatures found", "% chars removed", "Recall@5", "MRR"],
    [
      ["0.2", "35", "2.25%", "0.750", "0.638"],
      ["0.3", "34", "2.16%", "0.750", "0.638"],
      ["0.4", "31", "1.63%", "0.750", "0.638"],
      ["0.5 (default)", "28", "1.49%", "0.750", "0.638"],
      ["0.6", "26", "1.42%", "0.750", "0.638"],
      ["0.7", "19", "1.26%", "0.750", "0.641"],
      ["0.8", "19", "1.26%", "0.750", "0.641"],
      ["0.9", "19", "1.26%", "0.750", "0.641"],
    ],
    [2200, 2200, 2000, 1700, 1600]
  ),
  caption("Table 3. Threshold-sensitivity sweep."),
  figureImage("threshold_sensitivity.png", 420, 252),
  caption("Figure 3. Cleaning aggressiveness (left axis) vs. retrieval accuracy (right axis) across thresholds."),
  h2("5.2 Order-Invariant Normalization Ablation"),
  p("Section 3.2 described a real detection failure found while building this pipeline: the 23-page marine-engineering rules document's footer alternates word order between facing pages (a verso/recto print layout), and plain sequential text normalization only matched it on 52% of pages -- a clear undercount. Sorting each line's tokens alphabetically before comparison fixes this. Table 4 confirms the effect at the aggregate, whole-dataset level: token-sorted (order-invariant) normalization finds one additional boilerplate signature overall (28 vs. 27) and removes noticeably more text (1.49% vs. 1.17% of characters) than sequential normalization, at the same threshold. As with the threshold sweep, this difference in how much is cleaned does not translate into a meaningfully different Recall@5 (0.722 sequential vs. 0.750 order-invariant) or MRR (0.622 vs. 0.638) -- consistent with the paper's central finding that the amount of cleaning and the retrieval-accuracy outcome are only weakly coupled under this retrieval method."),
  makeTable(
    ["Normalization", "Signatures found", "% chars removed", "Recall@5", "MRR"],
    [
      ["Sequential (order_invariant=False)", "27", "1.17%", "0.722", "0.622"],
      ["Token-sorted (order_invariant=True, default)", "28", "1.49%", "0.750", "0.638"],
    ],
    [4000, 2000, 1800, 1600]
  ),
  caption("Table 4. Order-invariant normalization ablation, threshold = 0.5."),
  figureImage("order_invariant_ablation.png", 420, 220),
  caption("Figure 4. Effect of order-invariant normalization on detection (aggregate, all 14 documents)."),
  h2("5.3 Document Length vs. Contamination"),
  p("A natural hypothesis is that longer documents accumulate more wasted boilerplate simply by having more repeated pages. This dataset does not support that hypothesis: the correlation between page count and the percentage of characters flagged as boilerplate is weak and negative (Pearson r = \u22120.276, p = 0.340; Spearman rho = \u22120.169, p = 0.564; n = 14), and neither is statistically significant. If anything, the trend runs the other way in this sample -- the two most contaminated documents (14.45% and 9.30%) are both very short (2 and 3 pages), while the longest document in the dataset (65 pages) has no detected boilerplate at all. A plausible mechanical reason is that a fixed-size header and footer occupy a fixed number of characters regardless of document length, so they represent a larger proportion of a short document's total content than of a long one's. With only 14 documents this is not a strong statistical claim, but it is at minimum evidence against assuming the opposite without checking."),
  figureImage("length_effect.png", 400, 267),
  caption("Figure 5. Document length vs. boilerplate contamination (n = 14 documents; two French-language documents included)."),
];

// ============================================================
// DISCUSSION / LIMITATIONS / CONCLUSION / FUTURE WORK
// ============================================================
const discussionSection = [
  h1("6. Discussion"),
  p("Two findings sit side by side and need to be reconciled. First, the cleaning step does exactly what it is designed to do: it removes boilerplate characters from the indexed text, and as a direct, almost tautological consequence, retrieved chunks in the cleaned pipeline contain zero measured boilerplate, down from a mean of 4.96% in the baseline. Second, this makes essentially no measurable difference to whether the right chunk gets retrieved: Recall@k and MRR are statistically indistinguishable between the two pipelines, overall and within the subset of documents that actually had boilerplate to remove."),
  p("The most likely explanation lies in how TF-IDF weights terms. A line of text that repeats on most or all pages of a document is, by definition, a high-document-frequency term pattern; TF-IDF's inverse-document-frequency weighting already discounts such terms heavily relative to the rare, specific terms that a factual question's query actually depends on (a docket number, a percentage rate, a person's name). If a boilerplate phrase was already contributing little to a chunk's similarity score before cleaning, removing it explicitly cannot change the ranking outcome by much, even though it visibly changes what characters are physically present in the chunk. This reading also fits the threshold-sensitivity result (Section 5.1): removing more or less boilerplate text changes the character-level cleaning outcome substantially while leaving the ranking outcome almost untouched, exactly as expected if the removed text was already near-inert for TF-IDF scoring purposes."),
  p("This reframes, rather than eliminates, the practical value of cleaning. The benefit demonstrated here is context hygiene, not ranking accuracy: a generator that receives cleaned chunks is not spending part of its limited context window, and part of the person's token budget, on repeated page numbers and letterhead text. For long documents retrieved many times across a session, or for cost-sensitive deployments, this is a real, measurable saving (4.96% of retrieved-context characters in the baseline, eliminated) even though it would not show up as an improvement on a retrieval leaderboard. Whether it also affects answer quality at the generation stage -- for instance, whether an LLM is more likely to quote or be distracted by repeated boilerplate when it appears in context -- was not tested here and is flagged as future work (Section 9)."),
  p("It is also worth being explicit about what this paper does not show. It does not show that header/footer cleaning is useless under every retrieval method. TF-IDF's automatic frequency discount is a property of that specific retriever; a dense embedding method without an equivalent mechanism (most sentence-transformer models have no built-in analogue of inverse document frequency) might weight a boilerplate-heavy chunk differently, and could plausibly show a larger effect. An early pilot with an offline dense-vector alternative (averaged spaCy word vectors) was attempted during this project but showed substantially lower absolute retrieval accuracy on this dataset's numeric, fact-lookup-heavy questions than TF-IDF did, which makes it an unfair and inconclusive point of comparison rather than a clean second data point; this is left, honestly, as unresolved and is the paper's top future-work priority."),

  h1("7. Limitations"),
  bulletItem("Small dataset. 14 documents and 72 questions are enough to detect a large effect but not a small one; the null results reported here should be read as \"no large effect detected on this dataset,\" not as a definitive proof of no effect anywhere."),
  bulletItem("Retrieval backend substitution. The reported Recall@k and MRR figures are specific to TF-IDF cosine similarity, adopted here partly because of a sandboxing network constraint (no access to huggingface.co to download Talkify's production sentence-transformers model) and partly because it suits this dataset's fact-lookup questions and is fully explainable. The qualitative picture -- cleaning eliminates contamination but is only weakly coupled to ranking accuracy -- should not be assumed to transfer unchanged to dense embedding retrieval without testing it directly."),
  bulletItem("Coarse relevance judgment. A retrieved chunk is judged relevant if it comes from the correct document and page, not by exact-answer-span overlap. This is simpler to verify by hand across 72 questions but is coarser than gold-span QA evaluation."),
  bulletItem("Line-level, not section-aware, cleaning. The heuristic correctly leaves alone running headers that change with document structure (verified on the Cython documentation's per-chapter footers), but it has no notion of section boundaries and would not detect boilerplate that repeats only within one section of a very long document."),
  bulletItem("No generation-stage evaluation. This study is retrieval-only; it does not measure whether a downstream LLM's final answer quality, verbosity, or hallucination rate is affected by boilerplate-contaminated context, since that would require Talkify's Groq API access, which was not available in the sandboxed environment used to run these experiments."),
  bulletItem("Two tunable parameters. The header/footer band size and the repetition threshold are fixed, hand-chosen heuristics; a learned or PDF-layout-model-based detector might perform differently, at the cost of the explainability this project deliberately prioritized."),
  bulletItem("Arbitrary contamination cutoff. The \u201ccontaminated-chunk count\u201d metric uses a 30% character-ratio cutoff, chosen for interpretability; the continuous contamination-ratio metric avoids this arbitrariness and is reported alongside it for that reason."),

  h1("8. Conclusion"),
  p("This paper set out to answer a specific, narrow, honestly-scoped question: does removing repeating header/footer/boilerplate text from PDFs before chunking change retrieval accuracy in a RAG pipeline? Building on an existing PDF-chat project (Talkify), it implemented a lightweight, fully explainable cleaning heuristic, assembled a small dataset of 14 real multi-page PDFs with 72 hand-verified questions, and ran a controlled comparison plus three supporting ablations. The honest answer the data supports is: cleaning reliably and completely removes boilerplate contamination from retrieved context (4.96% \u2192 0%), but it does not produce a statistically significant change in Recall@k or MRR under TF-IDF retrieval, a result that held up under a threshold sweep, a normalization ablation, and a subgroup analysis restricted to the documents most affected. This is a modest, mixed finding rather than a clean success story, and it is reported as such, because that is what the experiments actually showed."),

  h1("9. Future Work"),
  bulletItem("Repeat the main comparison with Talkify's actual production embedding model (sentence-transformers/all-MiniLM-L6-v2) on a machine with normal internet access, to test directly whether dense retrieval shows a larger effect than TF-IDF did here."),
  bulletItem("Grow the dataset (more documents, more questions per document) to increase statistical power behind the null/mixed findings reported here."),
  bulletItem("Extend the evaluation to the generation stage: does boilerplate-contaminated context measurably change an LLM's final answer quality, length, or citation accuracy, even when it does not change which chunk is retrieved?"),
  bulletItem("Extend the cleaning heuristic to handle section-varying running headers (e.g. chapter-title-style footers that change partway through a long document), which the current line-level, whole-document repetition test cannot detect."),
  bulletItem("Measure token-cost and latency savings directly, since the context-hygiene benefit identified in Section 6 predicts a real but currently unmeasured saving at the generation stage."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ============================================================
// REFERENCES
// ============================================================
const referencesSection = [
  h1("References"),
  refItem("Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense Passage Retrieval for Open-Domain Question Answering. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 6769\u20136781."),
  refItem("Kohlschutter, C., Fankhauser, P., & Nejdl, W. (2010). Boilerplate Detection Using Shallow Text Features. In Proceedings of the Third ACM International Conference on Web Search and Data Mining (WSDM 2010), pages 441\u2013450."),
  refItem("Hoang, T. T. U., & Nguyen, V. A. (2025). PDF Retrieval Augmented Question Answering. arXiv preprint arXiv:2506.18027."),
  refItem("Leonhardt, J., Anand, A., & Khosla, M. (2020). Boilerplate Removal using a Neural Sequence Labeling Model. In Companion Proceedings of the Web Conference 2020 (WWW '20 Companion), pages 226\u2013229."),
  refItem("Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis, M., Yih, W., Rocktaschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In Advances in Neural Information Processing Systems (NeurIPS 2020), volume 33, pages 9459\u20139474."),
  refItem("Pomikalek, J. (2011). Removing Boilerplate and Duplicate Content from Web Corpora. PhD thesis, Masaryk University, Faculty of Informatics, Brno, Czech Republic."),
  refItem("Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333\u2013389."),
  refItem("Shen, Z., Zhang, R., Dell, M., Lee, B. C. G., Carlson, J., & Li, W. (2021). LayoutParser: A Unified Toolkit for Deep Learning Based Document Image Analysis. arXiv preprint arXiv:2103.15348."),
  refItem("Vogels, T., Ganea, O.-E., & Eickhoff, C. (2018). Web2Text: Deep Structured Boilerplate Removal. In Advances in Information Retrieval: 40th European Conference on IR Research (ECIR 2018), pages 167\u2013179."),
  refItem("Zhang, J., Zhang, Q., Wang, B., Ouyang, L., Wen, Z., Li, Y., Chow, K.-H., He, C., & Zhang, W. (2024). OCR Hinders RAG: Evaluating the Cascading Impact of OCR on Retrieval-Augmented Generation. arXiv preprint arXiv:2412.02592. (Published at ICCV 2025.)"),
];

// ============================================================
// ASSEMBLE DOCUMENT
// ============================================================
const doc = new Document({
  numbering: {
    config: [{
      reference: "bullet-list",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }],
    }],
  },
  sections: [
    {
      properties: {
        page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } },
      },
      headers: {
        default: new Header({
          children: [new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [new TextRun({ text: "Boilerplate Noise in PDF-Based RAG", font: FONT, size: SMALL_SIZE, italics: true })],
          })],
        }),
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SMALL_SIZE })],
          })],
        }),
      },
      children: [
        ...titlePage,
        ...abstractSection,
        ...introSection,
        ...relatedWorkSection,
        ...methodologySection,
        ...resultsSection,
        ...ablationSection,
        ...discussionSection,
        ...referencesSection,
      ],
    },
  ],
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(path.join(__dirname, "paper.docx"), buffer);
  console.log("Wrote research/paper.docx");
});
