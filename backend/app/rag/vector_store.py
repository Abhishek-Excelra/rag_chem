"""
Vector store (ChromaDB) helpers.

What is a vector DB?
  A regular database finds rows by exact match (WHERE id = 5). A vector
  DB finds rows by *similarity*: "give me the rows whose embedding is
  closest to THIS query embedding". That's what enables semantic search.

What does Chroma store per row?
  - id:        unique key (e.g. "aspirin")
  - embedding: list of floats (produced by Ollama's embedding model)
  - document:  the original text (so we can show it back to the LLM)
  - metadata:  arbitrary JSON-ish dict (name, category, smiles, ...)

Where does it live?
  On disk, under the folder configured by `settings.chroma_persist_dir`
  (default: ./chroma_db/). It's auto-created on first use. The folder
  contains a SQLite file + binary index files. You can delete the whole
  folder to "reset" the DB; running ingest.py rebuilds it.

We use Chroma's low-level Python client directly (not LangChain's
wrapper) so the moving parts are visible.
"""

from functools import lru_cache
from typing import List, Dict, Any

import chromadb

from app.core.config import settings


@lru_cache(maxsize=1)
def get_client() -> chromadb.PersistentClient:
    """
    `PersistentClient` writes to disk (vs. `EphemeralClient` which is
    in-memory). lru_cache makes sure we reuse one client per process —
    creating multiple would open multiple file handles.
    """
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_collection():
    """
    A "collection" ≈ a SQL table. Every doc inside shares the same
    distance metric and embedding dimension.

    `hnsw:space="cosine"` means similarity is measured with cosine
    distance (good default for text embeddings).
    """
    client = get_client()
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    ids: List[str],
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
) -> None:
    """
    Insert / overwrite documents.

    `upsert` = insert if id is new, replace if it already exists. Used by
    `ingest.py` so re-running the script is safe and idempotent.
    """
    collection = get_collection()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def similarity_search(query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
    """
    The actual "retrieval" call.

    We pass in a query vector; Chroma walks its HNSW index and returns
    the K nearest stored vectors along with their text + metadata +
    distance (smaller distance = more similar).
    """
    collection = get_collection()
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    # Chroma returns parallel lists wrapped in an outer list (one entry
    # per query). We only sent one query, so unwrap [0].
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]

    # Re-shape into a friendlier list of dicts for the rest of the app.
    return [
        {"text": d, "metadata": m or {}, "score": float(s)}
        for d, m, s in zip(docs, metas, dists)
    ]
