"""
Thin FAISS wrapper for the research pipeline (direct faiss + sentence-
transformers, decoupled from the LangChain conversational chain). Talkify's
own chat mode keeps using the LangChain FAISS wrapper unchanged; this
lightweight index exists so the evaluation scripts can retrieve ranked
chunks with scores in a simple, reproducible way.
"""
from dataclasses import dataclass
from typing import List, Tuple
import faiss
import numpy as np

from src.chunking.chunk import Chunk
from src.embeddings.embed import embed_texts


@dataclass
class ChunkIndex:
    chunks: List[Chunk]
    index: "faiss.Index"

    def search(self, query: str, k: int = 10) -> List[Tuple[Chunk, float]]:
        q = embed_texts([query])
        scores, idxs = self.index.search(q, min(k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results


def build_index(chunks: List[Chunk]) -> ChunkIndex:
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)   # cosine similarity via normalized inner product
    index.add(vectors)
    return ChunkIndex(chunks=chunks, index=index)
