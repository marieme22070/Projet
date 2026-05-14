from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import settings

router = APIRouter(tags=["drafts"])


class DraftActionRequest(BaseModel):
    draft_id: str


@router.get("/drafts")
def list_drafts(request: Request) -> list[dict]:
    if not settings.enable_drafts:
        return []
    return request.app.state.draft_service.list()


@router.post("/drafts/validate")
def validate_draft(req: DraftActionRequest, request: Request) -> dict:
    row = request.app.state.draft_service.set_status(req.draft_id, "validated")
    if row is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return {"status": "ok", "draft": row}


@router.post("/drafts/reject")
def reject_draft(req: DraftActionRequest, request: Request) -> dict:
    row = request.app.state.draft_service.set_status(req.draft_id, "rejected")
    if row is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return {"status": "ok", "draft": row}


@router.delete("/drafts")
def delete_all_drafts(request: Request) -> dict:
    """Supprime tous les brouillons (fichier local ``drafts.json``)."""
    if not settings.enable_drafts:
        return {"status": "ok", "removed": 0}
    n = request.app.state.draft_service.clear_all()
    return {"status": "ok", "removed": n}

