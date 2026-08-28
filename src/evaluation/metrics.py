"""
Evaluation metrics for the retrieval experiment.

Relevance judgment: because the QA dataset records, for every question, the
(document, page or pages) where the answer genuinely appears, a retrieved
chunk is treated as relevant if it comes from the gold document AND one of
the gold pages. This is coarser than exact-span matching but is honest,
cheap to verify by hand, and matches how Talkify already tracks metadata
(source file + page per chunk) -- see app.py's get_pdf_documents().
"""
from dataclasses import dataclass
from typing import List, Sequence, Tuple
from src.chunking.chunk import Chunk


def is_relevant(chunk: Chunk, gold_doc: str, gold_pages: Sequence[int]) -> bool:
    return chunk.source == gold_doc and chunk.page in set(gold_pages)


def recall_at_k(ranked_chunks: List[Chunk], gold_doc: str, gold_pages: Sequence[int], k: int) -> float:
    top_k = ranked_chunks[:k]
    return 1.0 if any(is_relevant(c, gold_doc, gold_pages) for c in top_k) else 0.0


def reciprocal_rank(ranked_chunks: List[Chunk], gold_doc: str, gold_pages: Sequence[int]) -> float:
    for rank, c in enumerate(ranked_chunks, start=1):
        if is_relevant(c, gold_doc, gold_pages):
            return 1.0 / rank
    return 0.0


def chunk_boilerplate_ratio(chunk_text: str, chunk_original_len: int, removed_chars_for_page: int, page_total_chars: int) -> float:
    """Approximates how much of a chunk's *source page* was boilerplate,
    used as a proxy contamination score for that chunk. See experiments/
    run_experiment.py for how this is attached to baseline-pipeline chunks.
    """
    if page_total_chars == 0:
        return 0.0
    return removed_chars_for_page / page_total_chars
