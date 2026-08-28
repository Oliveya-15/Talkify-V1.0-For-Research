"""
Lightweight, explainable header/footer/boilerplate detector.

METHOD (documented in full in the paper, Section "Proposed Cleaning Method"):

  1. For every line on every page, look only at lines that fall inside a
     "header band" (top X% of page height) or a "footer band" (bottom Y%
     of page height). Lines in the middle of the page are never touched.
  2. Normalize each candidate line's text: lowercase, collapse whitespace,
     and replace every run of digits with a single '#' placeholder. This
     is what lets "Page 3 of 20" and "Page 4 of 20" be recognized as the
     same repeating template even though the literal numbers differ.
  3. Count, across the whole document, what fraction of pages contain that
     normalized line (in the same band). If the fraction is at or above a
     configurable repetition threshold (default 50% of pages, and at least
     2 pages), the line is flagged as boilerplate.
  4. Every instance of a flagged line is removed before chunking. Nothing
     outside the header/footer bands is ever touched, so ordinary content
     that happens to repeat (e.g. a repeated section title in the body) is
     never mistaken for boilerplate.

No machine learning model is used anywhere in this step -- it is a
deterministic, inspectable rule with two tunable parameters (band size and
repetition threshold), which is what Section "Threshold Sensitivity /
Ablation" of the paper varies.
"""
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from src.pdf_processing.extract import ExtractedDocument, Line

_DIGIT_RUN = re.compile(r"\d+")
_WHITESPACE = re.compile(r"\s+")


def normalize_line(text: str, order_invariant: bool = True) -> str:
    """Normalize a line for repetition matching.

    order_invariant=True additionally sorts the whitespace-separated tokens
    alphabetically before rejoining. This was added after an early pilot run
    on a real technical-standard document (see paper, Section "Proposed
    Cleaning Method") whose footer alternates between "48 Bureau Veritas
    January 2020" and "January 2020 Bureau Veritas 49" on facing pages
    (a common verso/recto print layout) -- plain left-to-right normalization
    treats these as two different lines and only catches the boilerplate on
    about half the pages. Sorting tokens makes both forms collapse to the
    same signature. order_invariant=False keeps the simpler, strictly
    sequential behavior and is kept only for the ablation in the paper.
    """
    t = text.strip().lower()
    t = _DIGIT_RUN.sub("#", t)
    t = _WHITESPACE.sub(" ", t).strip()
    if order_invariant:
        t = " ".join(sorted(t.split(" ")))
    return t


@dataclass
class CleaningConfig:
    header_band: float = 0.12       # top 12% of page height
    footer_band: float = 0.10       # bottom 10% of page height
    repetition_threshold: float = 0.5   # must repeat on >=50% of pages
    min_pages_seen: int = 2             # must appear on at least 2 pages
    min_line_chars: int = 2             # ignore near-empty lines
    order_invariant: bool = True        # see normalize_line() docstring


@dataclass
class BoilerplateReport:
    signatures: Set[str]
    # normalized_line -> (fraction_of_pages, example_original_text, page_numbers)
    details: Dict[str, Tuple[float, str, List[int]]]
    total_pages: int


def detect_boilerplate(doc: ExtractedDocument, config: CleaningConfig = CleaningConfig()) -> BoilerplateReport:
    total_pages = doc.num_pages
    band_line_pages: Dict[str, List[int]] = defaultdict(list)
    example_text: Dict[str, str] = {}

    for page in doc.pages:
        h = page.height
        seen_this_page = set()
        for line in page.lines:
            if line.top is None:
                continue
            if len(line.text) < config.min_line_chars:
                continue
            in_header = line.top <= config.header_band * h
            in_footer = line.top >= (1 - config.footer_band) * h
            if not (in_header or in_footer):
                continue
            norm = normalize_line(line.text, config.order_invariant)
            if not norm or norm in seen_this_page:
                continue
            seen_this_page.add(norm)
            band_line_pages[norm].append(page.page_number)
            example_text.setdefault(norm, line.text)

    signatures = set()
    details = {}
    for norm, pages_list in band_line_pages.items():
        frac = len(pages_list) / total_pages if total_pages else 0
        details[norm] = (frac, example_text[norm], pages_list)
        if frac >= config.repetition_threshold and len(pages_list) >= config.min_pages_seen:
            signatures.add(norm)

    return BoilerplateReport(signatures=signatures, details=details, total_pages=total_pages)


def clean_document(doc: ExtractedDocument, config: CleaningConfig = CleaningConfig()):
    """Returns (cleaned_pages_text, report, removed_char_count_per_page).

    cleaned_pages_text: list of {"page_number": int, "text": str}
    removed_char_count_per_page: {page_number: (removed_chars, original_chars)}
    """
    report = detect_boilerplate(doc, config)
    cleaned_pages = []
    removed_stats = {}

    for page in doc.pages:
        h = page.height
        kept_lines: List[str] = []
        original_chars = 0
        removed_chars = 0
        for line in page.lines:
            original_chars += len(line.text) + 1
            is_candidate = line.top is not None and (
                line.top <= config.header_band * h or line.top >= (1 - config.footer_band) * h
            )
            norm = normalize_line(line.text, config.order_invariant) if is_candidate else None
            if is_candidate and norm in report.signatures:
                removed_chars += len(line.text) + 1
                continue
            kept_lines.append(line.text)
        cleaned_pages.append({"page_number": page.page_number, "text": "\n".join(kept_lines)})
        removed_stats[page.page_number] = (removed_chars, original_chars)

    return cleaned_pages, report, removed_stats


def raw_pages_text(doc: ExtractedDocument):
    """Baseline pipeline's page text: same extractor, no cleaning applied."""
    return [{"page_number": p.page_number, "text": p.raw_text} for p in doc.pages]


def boilerplate_char_mask(doc: ExtractedDocument, config: CleaningConfig = CleaningConfig()):
    """For each page, returns the *exact same joined text* chunk_pages()
    will split (i.e. "\\n".join(line texts), matching Page.raw_text), plus a
    parallel boolean array marking which characters belong to a detected
    boilerplate line. This lets experiments compute *chunk-level* (not just
    page-averaged) contamination: a chunk's contamination ratio is the
    fraction of its own characters that fall in a masked span, found by
    locating the chunk's text within this page text.
    """
    report = detect_boilerplate(doc, config)
    result = {}
    for page in doc.pages:
        pieces = []
        mask_pieces = []
        n_lines = len(page.lines)
        for i, line in enumerate(page.lines):
            is_candidate = line.top is not None and (
                line.top <= config.header_band * page.height
                or line.top >= (1 - config.footer_band) * page.height
            )
            norm = normalize_line(line.text, config.order_invariant) if is_candidate else None
            is_boilerplate = is_candidate and norm in report.signatures
            pieces.append(line.text)
            mask_pieces.append(np.full(len(line.text), is_boilerplate, dtype=bool))
            if i < n_lines - 1:  # matches "\n".join(...) exactly: separator only between lines
                pieces.append("\n")
                mask_pieces.append(np.zeros(1, dtype=bool))
        text = "".join(pieces)
        mask = np.concatenate(mask_pieces) if mask_pieces else np.zeros(0, dtype=bool)
        result[page.page_number] = (text, mask)
    return result, report
