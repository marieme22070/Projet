"""Vectorisation de textes bruts."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.common import VectorizeRequest, VectorizeResponse

router = APIRouter(tags=["vectorize"])


@router.post("/vectorize", response_model=VectorizeResponse)
def vectorize(req: VectorizeRequest, request: Request) -> VectorizeResponse:
    emb = request.app.state.embedding_service
    vecs = emb.encode(req.texts, normalize=False)
    return VectorizeResponse(vectors=vecs.tolist(), dimension=int(vecs.shape[1]))
