"""
Embeddings service.

What's an embedding (in 30 seconds)?
  Take a piece of text -> run it through a small neural network ->
  get back a fixed-length list of floats (typically 384 / 768 / 1024
  numbers). That list is a "point" in a high-dimensional space, and
  pieces of text with similar meaning land near each other.

  "aspirin"           -> [ 0.12, -0.04, 0.88, ... ]   (~768 dims)
  "acetylsalicylic"   -> [ 0.11, -0.03, 0.85, ... ]   <- nearby
  "Eiffel Tower"      -> [-0.42,  0.71, 0.02, ... ]   <- far away

Why two functions (embed_documents vs embed_query)?
  Some embedding models internally treat documents and queries
  slightly differently (different prefix tokens). LangChain exposes
  both modes; we use them consistently — documents at ingest time,
  queries at search time.

We use Ollama locally so this all runs offline, no API keys.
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
