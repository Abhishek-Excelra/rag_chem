"""
Embeddings service.

An *embedding* converts text into a fixed-length list of floats (a vector)
that captures meaning. Texts with similar meaning produce vectors that are
close to each other in that high-dimensional space.

Here we use Ollama's local embedding model (e.g. `nomic-embed-text`) via
LangChain's `OllamaEmbeddings` wrapper. No cloud calls, no API keys.
"""

from functools import lru_cache
from typing import List

from langchain_ollama import OllamaEmbeddings

from app.core.config import settings


@lru_cache(maxsize=1)
def get_embedder() -> OllamaEmbeddings:
    """Return a cached embeddings client (one per process)."""
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of documents (used during ingestion)."""
    return get_embedder().embed_documents(texts)


def embed_query(text: str) -> List[float]:
    """Embed a single user query (used at retrieval time)."""
    return get_embedder().embed_query(text)
