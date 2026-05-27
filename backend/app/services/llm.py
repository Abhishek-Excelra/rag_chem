"""
LLM service.

Wraps Ollama's local chat model (e.g. `llama3.1:8b` or `deepseek-r1:8b`).
This is where *generation* happens in the RAG flow: we give the model a
prompt that includes the retrieved context and the user's question, and
the model returns a natural-language answer.

Knobs to play with later (good learning experiments):
  - temperature: 0 = deterministic/factual, 1 = creative/random
  - model:       swap llama3.1:8b for deepseek-r1:8b, mistral, phi3, etc.
  - num_ctx:     context window size (how many tokens the model can see)
"""

from functools import lru_cache

from langchain_ollama import ChatOllama

from app.core.config import settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    """Return a cached chat LLM client."""
    return ChatOllama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        temperature=0.2,  # low temp -> more factual, less creative
    )


def generate(prompt: str) -> str:
    """Send a single prompt to the LLM and return plain text."""
    response = get_llm().invoke(prompt)
    # ChatOllama returns an AIMessage; `.content` is the string we want.
    return response.content if hasattr(response, "content") else str(response)
