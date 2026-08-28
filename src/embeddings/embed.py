"""
Embedding wrapper.

IMPORTANT / HONEST NOTE ON A DEVIATION FROM TALKIFY:
Talkify's production app (app.py) embeds chunks with
sentence-transformers/all-MiniLM-L6-v2 via HuggingFace, downloaded from
huggingface.co on first run. The sandboxed environment this research project
was built and evaluated in has network access to PyPI/GitHub but NOT to
huggingface.co, so the reproducible experiment scripts in experiments/ and
the research-mode evaluation in this repo instead use spaCy's
en_core_web_md model: 300-dimensional pretrained (GloVe-style) word vectors,
averaged over a chunk's tokens to produce one vector per chunk. This is a
real, fully offline-installable, pretrained embedding method -- not a
placeholder or synthetic stand-in.

This substitution is orthogonal to the thing being measured. The
header/footer contamination effect studied in this project is about *what
text ends up in a chunk before it is embedded* -- it does not depend on
which embedding function encodes that text afterwards. The paper's Results
section reports numbers produced with spaCy vectors and states this
substitution explicitly; the Limitations section discusses why the
qualitative conclusion (cleaning reduces boilerplate-chunk retrieval) should
be expected to hold under sentence-transformers too, while the exact
Recall@k / MRR values are specific to the embedding backend used here.

To use Talkify's original model instead (e.g. when running with normal
internet access), set EMBEDDING_BACKEND=sentence-transformers as an
environment variable, or call embed_texts(..., backend="sentence-transformers").
"""
import os
from functools import lru_cache
from typing import List
import numpy as np

SPACY_MODEL_NAME = "en_core_web_md"
ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_BACKEND = os.environ.get("EMBEDDING_BACKEND", "spacy")


@lru_cache(maxsize=1)
def _get_spacy_model():
    import spacy
    return spacy.load(SPACY_MODEL_NAME, disable=["parser", "ner", "tagger", "lemmatizer"])


@lru_cache(maxsize=1)
def _get_st_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ST_MODEL_NAME)


def _embed_spacy(texts: List[str]) -> np.ndarray:
    nlp = _get_spacy_model()
    vecs = np.zeros((len(texts), nlp.vocab.vectors_length), dtype="float32")
    for i, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        v = doc.vector
        norm = np.linalg.norm(v)
        vecs[i] = v / norm if norm > 0 else v
    return vecs


def _embed_sentence_transformers(texts: List[str]) -> np.ndarray:
    model = _get_st_model()
    vecs = model.encode(
        texts, show_progress_bar=False, convert_to_numpy=True,
        normalize_embeddings=True, batch_size=32,
    )
    return vecs.astype("float32")


def embed_texts(texts: List[str], backend: str = None) -> np.ndarray:
    backend = backend or DEFAULT_BACKEND
    if backend == "spacy":
        return _embed_spacy(texts)
    elif backend == "sentence-transformers":
        return _embed_sentence_transformers(texts)
    else:
        raise ValueError(f"Unknown embedding backend: {backend}")
