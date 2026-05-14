"""POST /predict-category — classification hiérarchique (parent, catégorie, sous-cat heuristique)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.core.logging import get_logger
from app.schemas.predict_category import (
    CategoryPrediction,
    PredictCategoryRequest,
    PredictCategoryResponse,
    SubcategoryPrediction,
    TaxonPrediction,
)

router = APIRouter(tags=["predict-category"])
logger = get_logger(__name__)


@router.post("/predict-category", response_model=PredictCategoryResponse)
def predict_category(req: PredictCategoryRequest, request: Request) -> PredictCategoryResponse:
    svc = getattr(request.app.state, "hierarchy_classifier", None)
    if svc is None or not getattr(svc, "loaded", False):
        raise HTTPException(
            status_code=503,
            detail="Modèle hiérarchique non chargé. Exécutez scripts/train_hierarchy_catalogue.py "
            "et redémarrez le service.",
        )
    try:
        raw = svc.predict(
            name_fr=req.name_fr or "",
            name_ar=req.name_ar or "",
            description_fr=req.description_fr or "",
            description_ar=req.description_ar or "",
            top_k=req.top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    p = raw["parent_category"]
    c = raw["category"]
    s = raw["subcategory"]
    return PredictCategoryResponse(
        parent_category=TaxonPrediction(
            id=p.get("id"),
            name_fr=p.get("name_fr") or "",
            name_ar=p.get("name_ar") or "",
            confidence=float(p.get("confidence") or 0.0),
        ),
        category=CategoryPrediction(
            id=c.get("id"),
            name_fr=c.get("name_fr") or "",
            name_ar=c.get("name_ar") or "",
            parent_id=c.get("parent_id"),
            confidence=float(c.get("confidence") or 0.0),
        ),
        subcategory=SubcategoryPrediction(
            name_fr=s.get("name_fr") or "",
            name_ar=s.get("name_ar") or "",
            source=s.get("source") or "heuristic_brand_tail",
        ),
        top_parent_categories=[
            TaxonPrediction(
                id=x.get("id"),
                name_fr=x.get("name_fr") or "",
                name_ar=x.get("name_ar") or "",
                confidence=float(x.get("confidence") or 0.0),
            )
            for x in raw.get("top_parent_categories") or []
        ],
        top_categories=[
            CategoryPrediction(
                id=x.get("id"),
                name_fr=x.get("name_fr") or "",
                name_ar=x.get("name_ar") or "",
                parent_id=x.get("parent_id"),
                confidence=float(x.get("confidence") or 0.0),
            )
            for x in raw.get("top_categories") or []
        ],
        low_confidence=bool(raw.get("low_confidence")),
        suggest_new_taxonomy_review=bool(raw.get("suggest_new_taxonomy_review")),
        models=dict(raw.get("models") or {}),
        text_preview=(raw.get("text_used") or "")[:500] or None,
    )
