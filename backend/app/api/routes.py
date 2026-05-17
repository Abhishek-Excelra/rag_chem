"""
API routes.

We expose a single POST endpoint /api/query that:
  - takes { "query": "..." }
  - runs the RAG pipeline
  - returns { "answer": "...", "retrieved": [...] }
"""

from fastapi import APIRouter, HTTPException

from app.models.schemas import QueryRequest, QueryResponse, RetrievedDoc
from app.rag.pipeline import answer as rag_answer

router = APIRouter(prefix="/api", tags=["rag"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="query must not be empty")

    try:
        result = rag_answer(q)
    except Exception as e:
        # Surface a friendly error (e.g. Ollama not running, model not pulled).
        raise HTTPException(status_code=500, detail=f"RAG failed: {e}") from e

    return QueryResponse(
        answer=result["answer"],
        retrieved=[RetrievedDoc(**d) for d in result["retrieved"]],
    )
