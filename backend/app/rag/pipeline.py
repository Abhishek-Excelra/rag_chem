"""
The RAG pipeline — this is the heart of the project.

Flow:
  1. embed the user query
  2. retrieve top-K similar documents from ChromaDB
  3. build a prompt with the retrieved context
  4. send prompt to the local Ollama LLM
  5. return the answer + the documents we used
"""

from typing import List, Dict, Any

from app.core.config import settings
from app.services.embeddings import embed_query
from app.services.llm import generate
from app.rag.vector_store import similarity_search


SYSTEM_INSTRUCTIONS = (
    "You are a helpful chemistry assistant. "
    "Answer the user's question using ONLY the context provided below. "
    "If the context is not enough, say you don't know. "
    "Keep the answer concise and clear."
)


def retrieve(query: str, top_k: int | None = None) -> List[Dict[str, Any]]:
    """Step 1 + 2: embed the query and fetch nearest documents."""
    k = top_k or settings.top_k
    query_vec = embed_query(query)
    return similarity_search(query_vec, top_k=k)


def build_prompt(query: str, docs: List[Dict[str, Any]]) -> str:
    """Step 3: stitch system instructions + retrieved context + question."""
    if docs:
        context_block = "\n\n".join(
            f"[Doc {i+1}] {d['text']}" for i, d in enumerate(docs)
        )
    else:
        context_block = "(no relevant documents found)"

    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"=== Context ===\n{context_block}\n\n"
        f"=== Question ===\n{query}\n\n"
        f"=== Answer ==="
    )


def answer(query: str) -> Dict[str, Any]:
    """Run the full RAG flow and return answer + sources."""
    docs = retrieve(query)                  # retrieval
    prompt = build_prompt(query, docs)      # prompt assembly
    text = generate(prompt)                 # generation
    return {"answer": text, "retrieved": docs}
