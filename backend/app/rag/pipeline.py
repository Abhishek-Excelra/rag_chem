"""
============================================================
   THE HEART OF RAG  ⬅  read this carefully
============================================================
RAG = Retrieval-Augmented Generation. The idea is simple:

  "LLMs are good at writing language but don't know YOUR data.
   So before asking the LLM, fetch relevant snippets from
   your own knowledge base and paste them into the prompt."

Three stages happen here:

  RETRIEVAL                          GENERATION
  ┌────────────────────┐             ┌──────────────────┐
  │ user query         │             │ prompt = system  │
  │   │ embed_query    │             │   + context docs │
  │   ▼                │             │   + user query   │
  │ query vector       │             │   │              │
  │   │ similarity     │             │   ▼              │
  │   ▼                │ ─────────►  │ Ollama LLM       │
  │ top-K documents    │   context   │   │              │
  └────────────────────┘             │   ▼ answer text  │
                                     └──────────────────┘

Functions in this file mirror those steps:
  retrieve()      -> embed + vector search
  build_prompt()  -> stitch context + question
  answer()        -> orchestrate everything (the function the API calls)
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
    """
    RETRIEVAL step.

    1. Turn the user's text into a vector (embedding).
    2. Ask ChromaDB for the K closest stored vectors.

    Why? Because the LLM has no idea what's in our database. We need
    to *find* the relevant facts first and feed them in as context.
    """
    k = top_k or settings.top_k
    query_vec = embed_query(query)              # text -> [0.12, -0.04, ...]
    return similarity_search(query_vec, top_k=k)  # nearest neighbors


def build_prompt(query: str, docs: List[Dict[str, Any]]) -> str:
    """
    PROMPT-ASSEMBLY step.

    A "prompt" is just the big string we send to the LLM. The structure
    we use here is a common RAG template:

        <system instructions>
        === Context ===
        [Doc 1] ...
        [Doc 2] ...
        === Question ===
        <user query>
        === Answer ===

    The LLM then continues writing after "=== Answer ===".
    Putting retrieved docs INSIDE the prompt is what "augments" the
    generation — that's the 'A' in RAG.
    """
    if docs:
        context_block = "\n\n".join(
            f"[Doc {i+1}] {d['text']}" for i, d in enumerate(docs)
        )
    else:
        # No matches: tell the model explicitly so it doesn't hallucinate.
        context_block = "(no relevant documents found)"

    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"=== Context ===\n{context_block}\n\n"
        f"=== Question ===\n{query}\n\n"
        f"=== Answer ==="
    )


def answer(query: str) -> Dict[str, Any]:
    """
    Orchestrator. This is what the HTTP endpoint calls.

    Returns both the final answer AND the documents we retrieved, so
    the frontend can show "sources" (great for debugging and trust).
    """
    docs = retrieve(query)                  # 1. retrieval
    prompt = build_prompt(query, docs)      # 2. prompt assembly
    text = generate(prompt)                 # 3. generation (LLM call)
    return {"answer": text, "retrieved": docs}
