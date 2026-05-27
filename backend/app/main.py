"""
============================================================
   ENTRYPOINT  ⬅  START HERE
============================================================
This is the file uvicorn loads. The command:

    uvicorn app.main:app --reload --port 8000

means: "in module `app.main`, find a variable called `app`
and serve it as an ASGI web application".

What this file does:
  1. Creates the FastAPI `app` object.
  2. Adds CORS so the React dev server (port 5173) can call us.
  3. Includes the API router defined in `app/api/routes.py`.

Reading order to learn the project:
  main.py (here)
    -> app/api/routes.py        (HTTP endpoints)
       -> app/rag/pipeline.py   (the RAG flow itself)
          -> app/services/embeddings.py  (text -> vector)
          -> app/rag/vector_store.py     (vector DB search)
          -> app/services/llm.py         (LLM generation)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings

# `app` is the ASGI application uvicorn serves. FastAPI auto-builds
# Swagger docs at /docs and ReDoc at /redoc.
app = FastAPI(
    title="RAG Chem (Learning Demo)",
    description="Tiny RAG demo using Ollama + ChromaDB + LangChain.",
    version="0.1.0",
)

# CORS = Cross-Origin Resource Sharing. Browsers block JS from calling
# a different origin (host:port) by default. Our React dev server runs
# on http://localhost:5173 and our API on http://localhost:8000, so we
# must whitelist the frontend explicitly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount all endpoints defined in app/api/routes.py (prefix: /api).
app.include_router(router)


@app.get("/")
def root() -> dict:
    """Tiny landing endpoint so you can confirm the server is up."""
    return {
        "name": "rag-chem",
        "docs": "/docs",
        "query_endpoint": "/api/query",
    }
