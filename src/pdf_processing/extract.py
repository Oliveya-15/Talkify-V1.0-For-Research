"""
PDF extraction for the research pipeline.

Both the baseline and cleaned pipelines use THIS extractor (built on
pdfplumber) rather than Talkify's original PyPDF2-based extractor, for one
deliberate reason: pdfplumber exposes per-line bounding boxes (top/bottom
y-coordinates), and the cleaning step needs to know *where on the page* a
line sits to decide whether it is in a header/footer band. Using the same
extractor for both pipelines keeps extraction itself a controlled variable
-- the only thing that differs between "baseline" and "cleaned" is whether
the cleaning step (src/cleaning/boilerplate.py) is applied afterwards.

Talkify's live chat mode (app.py) is untouched and still uses PyPDF2; this
module is additive, used only by the research pipeline and research mode UI.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import pdfplumber


@dataclass
class Line:
    text: str
    top: Optional[float]      # distance from top of page, in points
    bottom: Optional[float]
    page_height: float


@dataclass
class Page:
    page_number: int          # 1-indexed
    height: float
    width: float
    lines: List[Line] = field(default_factory=list)

    @property
    def raw_text(self) -> str:
        return "\n".join(l.text for l in self.lines)


@dataclass
class ExtractedDocument:
    source: str                # filename / document id
    pages: List[Page] = field(default_factory=list)

    @property
    def num_pages(self) -> int:
        return len(self.pages)


def extract_document(pdf_path: str, source_name: Optional[str] = None) -> ExtractedDocument:
    """Extract a PDF into pages of position-aware lines using pdfplumber.

    Falls back to plain (position-less) text extraction for any page where
    pdfplumber's line grouping fails or returns nothing -- this happens
    occasionally on malformed/edge-case PDFs, and the cleaning step simply
    treats such lines as "no known position" and never removes them.
    """
    source_name = source_name or pdf_path
    doc = ExtractedDocument(source=source_name)

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            h, w = page.height, page.width
            page_obj = Page(page_number=i, height=h, width=w)
            try:
                extracted_lines = page.extract_text_lines(layout=False, strip=True)
            except Exception:
                extracted_lines = []

            if extracted_lines:
                for l in extracted_lines:
                    text = (l.get("text") or "").strip()
                    if not text:
                        continue
                    page_obj.lines.append(
                        Line(text=text, top=l.get("top"), bottom=l.get("bottom"), page_height=h)
                    )
            else:
                # fallback: no positional info available for this page
                text = page.extract_text() or ""
                for line_text in text.split("\n"):
                    line_text = line_text.strip()
                    if line_text:
                        page_obj.lines.append(
                            Line(text=line_text, top=None, bottom=None, page_height=h)
                        )
            doc.pages.append(page_obj)
    return doc
