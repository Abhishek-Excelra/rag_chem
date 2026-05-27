"""
Ingestion script — run this BEFORE starting the API for the first time.

What it does (the "indexing" half of RAG):

    data/sample_docs.json
            │  read JSON
            ▼
    list of texts ────────────► Ollama embedder ─► list of vectors
                                                       │
                                                       ▼
                                          ChromaDB collection
                                          (saved to ./chroma_db/)

After this script runs once, the API can answer queries by searching
that collection. You only need to re-run ingest when:
  - you edit data/sample_docs.json
  - you change the embedding model (different model = different vector
    space; you must re-embed everything)
  - you delete the chroma_db/ folder

Run with:
    python ingest.py
"""

import json
from pathlib import Path

from app.services.embeddings import embed_texts
from app.rag.vector_store import add_documents, get_collection


DATA_FILE = Path(__file__).parent / "data" / "sample_docs.json"


def main() -> None:
    print(f"Loading docs from {DATA_FILE}")
    with DATA_FILE.open("r", encoding="utf-8") as f:
        docs = json.load(f)

    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    metas = [d.get("metadata", {}) for d in docs]

    print(f"Embedding {len(texts)} documents via Ollama... (this may take a moment)")
    vectors = embed_texts(texts)

    print("Writing to ChromaDB...")
    add_documents(ids=ids, texts=texts, embeddings=vectors, metadatas=metas)

    count = get_collection().count()
    print(f"Done. Collection now contains {count} documents.")


if __name__ == "__main__":
    main()
