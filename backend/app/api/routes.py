"""
HTTP layer.

This file ONLY does HTTP plumbing:
  - parse JSON body into a Pydantic model (validation)
  - call the RAG pipeline (the real work)
  - return the result as JSON

Endpoints:
  GET  /api/health  -> simple liveness check
  POST /api/query   -> runs the full RAG flow on the user's query

Why keep this thin? Separation of concerns. The pipeline logic
(`app.rag.pipeline`) doesn't know about HTTP, so we could reuse it
from a CLI, a test, or a different framework without changes.
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, RetrievedDoc
from app.rag.pipeline import answer as rag_answer

# An APIRouter is just a group of endpoints. main.py mounts it.
# `prefix="/api"` means every route below is reachable under /api/...
router = APIRouter(prefix="/api", tags=["rag"])


@router.get("/health")
def health() -> dict:
    """Used by frontend / monitoring to check the server is alive."""
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """
    Main RAG endpoint.

    Request body  : { "query": "..." }
    Response body : { "answer": "...", "retrieved": [ {text, metadata, score}, ... ] }
    """
    # Defensive trim + empty check. Pydantic already validated the type.
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="query must not be empty")

    try:
        # All of the RAG magic happens here. See app/rag/pipeline.py.
        result = rag_answer(q)
    except Exception as e:
        # Common causes:
        #   - Ollama not running (connection refused on :11434)
        #   - model not pulled (`ollama pull llama3.1:8b`)
        #   - chroma_db/ folder empty (run `python ingest.py`)
        raise HTTPException(status_code=500, detail=f"RAG failed: {e}") from e

    # Convert the pipeline's plain-dict output into our Pydantic response
    # model so FastAPI can serialize it and document the schema.
    return QueryResponse(
        answer=result["answer"],
        retrieved=[RetrievedDoc(**d) for d in result["retrieved"]],
    )
