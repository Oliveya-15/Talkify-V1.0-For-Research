"""
Chunking -- deliberately identical configuration to Talkify's original
get_text_chunks() (app.py), so that chunking is held constant and is never
a confound between the baseline and cleaned pipelines.
"""
from dataclasses import dataclass
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: str


def chunk_pages(pages_text: List[Dict], source_name: str) -> List[Chunk]:
    """pages_text: list of {"page_number": int, "text": str}"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=SEPARATORS,
    )
    chunks = []
    for page in pages_text:
        if not page["text"].strip():
            continue
        pieces = splitter.split_text(page["text"])
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    text=piece,
                    source=source_name,
                    page=page["page_number"],
                    chunk_id=f"{source_name}::p{page['page_number']}::c{i}",
                )
            )
    return chunks
