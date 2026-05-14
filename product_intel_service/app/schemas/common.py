"""Schémas communs (réponses génériques, health)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])


class VectorizeRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)


class VectorizeResponse(BaseModel):
    vectors: list[list[float]]
    dimension: int


class ErrorResponse(BaseModel):
    detail: str
    code: str | None = None


class DuplicatePair(BaseModel):
    product_id_a: int
    product_id_b: int
    score: float
    embedding_score: float | None = None
    decision: str | None = Field(
        default=None,
        description="fusionner | variantes_legitimes | rejeter",
    )
    reason: str | None = Field(default=None, description="Justification courte pour l’admin")


class DuplicatesRunResponse(BaseModel):
    clusters_found: int
    candidate_pairs: list[DuplicatePair]
    rejected_pairs: list[DuplicatePair] = Field(default_factory=list)
