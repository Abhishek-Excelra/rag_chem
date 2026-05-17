"""
Vector store (ChromaDB) helpers.

ChromaDB stores `(id, embedding, document_text, metadata)` rows and lets us
query by *vector similarity*. We use the low-level `chromadb` client directly
(instead of LangChain's wrapper) so the flow is explicit and easy to read.

The DB is persisted to disk under `settings.chroma_persist_dir` so it
survives between runs.
"""

from functools import lru_cache
from typing import List, Dict, Any

import chromadb

from app.core.config import settings


@lru_cache(maxsize=1)
def get_client() -> chromadb.PersistentClient:
    """One persistent Chroma client per process."""
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_collection():
    """
    Get (or create) the collection where we store our chemistry docs.
    A "collection" is roughly equivalent to a SQL table.
    """
    client = get_client()
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},  # cosine distance for similarity
    )


def add_documents(
    ids: List[str],
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
) -> None:
    """Insert (or upsert) documents with their precomputed embeddings."""
    collection = get_collection()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def similarity_search(query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
    """
    Return the top-K most similar documents to the query vector.

    Each result has: text, metadata, score (distance — lower is better).
    """
    collection = get_collection()
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    # Chroma returns parallel lists; flatten the first (and only) query.
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]

    return [
        {"text": d, "metadata": m or {}, "score": float(s)}
        for d, m, s in zip(docs, metas, dists)
    ]
