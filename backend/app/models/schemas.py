"""
Pydantic models = the "shape" of JSON going in/out of the API.
FastAPI uses these for validation and automatic Swagger docs.
"""

from typing import List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., description="SMILES string or chemistry-related text")


class RetrievedDoc(BaseModel):
    text: str
    metadata: dict
    score: float  # smaller distance = more similar (Chroma default)


class QueryResponse(BaseModel):
    answer: str
    retrieved: List[RetrievedDoc]
