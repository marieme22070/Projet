"""Routes de compatibilité clients (/articles/*, /clustering/*)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.core.logging import get_logger
from app.schemas.common import DuplicatesRunResponse, DuplicatePair
from app.schemas.link import LinkRequest, LinkResponse
from app.api.routes_link import link as link_post

router = APIRouter(tags=["articles"])
logger = get_logger(__name__)


@router.post("/articles/auto-link", response_model=LinkResponse)
def articles_auto_link(req: LinkRequest, request: Request) -> LinkResponse:
    return link_post(req, request)


@router.post("/articles/batch-reindex")
def articles_batch_reindex(request: Request) -> dict:
    if not settings.enable_embeddings:
        return {"status": "skipped", "reason": "embeddings_disabled"}
    catalog = request.app.state.catalog_repo
    try:
        catalog.build_and_save_embeddings()
        n = len(catalog.list_products())
        logger.info("batch_reindex_ok n_products=%s", n)
        return {"status": "ok", "n_products": n, "path": str(settings.embeddings_index_path)}
    except Exception as e:
        logger.exception("batch_reindex_failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/clustering/run", response_model=DuplicatesRunResponse)
def clustering_run(request: Request) -> DuplicatesRunResponse:
    svc = request.app.state.cluster_service
    out = svc.detect_duplicates()
    pairs = [DuplicatePair(**p) for p in out["candidate_pairs"]]
    rejected = [DuplicatePair(**p) for p in out.get("rejected_pairs", [])]
    return DuplicatesRunResponse(
        clusters_found=out["clusters_found"],
        candidate_pairs=pairs,
        rejected_pairs=rejected,
    )
