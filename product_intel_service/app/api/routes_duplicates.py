"""Détection de doublons sur le catalogue."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.common import DuplicatePair, DuplicatesRunResponse

router = APIRouter(tags=["duplicates"])


@router.post("/duplicates/run", response_model=DuplicatesRunResponse)
def run_duplicates(request: Request) -> DuplicatesRunResponse:
    svc = request.app.state.cluster_service
    out = svc.detect_duplicates()
    pairs = [DuplicatePair(**p) for p in out["candidate_pairs"]]
    rejected = [DuplicatePair(**p) for p in out.get("rejected_pairs", [])]
    return DuplicatesRunResponse(
        clusters_found=out["clusters_found"],
        candidate_pairs=pairs,
        rejected_pairs=rejected,
    )
