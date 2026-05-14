"""Enregistrement des corrections JSON + validation + auto-retraining contrôlé."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import settings
from app.core.logging import get_logger
from app.schemas.feedback import (
    ClassificationFeedbackBatchRequest,
    ClassificationFeedbackRequest,
    ClassificationFeedbackResponse,
    LinkFeedbackBatchRequest,
    LinkFeedbackRequest,
    LinkFeedbackResponse,
    ValidatePendingFeedbackRequest,
    ValidatePendingFeedbackResponse,
)
from app.services.data_loader import DataLoader
from app.services.memory_service import classification_lookup_key
from app.services.training_service import train_with_validated_feedback

router = APIRouter(tags=["feedback"])
logger = get_logger(__name__)


def _try_auto_retrain(request: Request) -> bool:
    fb = request.app.state.feedback
    if not fb.should_auto_retrain():
        logger.info("retraining skipped (conditions non atteintes)")
        return False
    logger.info("retraining started")
    loader = DataLoader()
    data = loader.load_all()
    feedback_rows = fb.export_feedback_training_rows()
    train_with_validated_feedback(
        products=data.products,
        subcategories=data.subcategories,
        feedback_rows=feedback_rows,
        out_category=settings.category_model_path,
        out_subcategory=settings.subcategory_model_path,
        subcat_to_cat_path=settings.artifacts_dir / "models" / "subcategory_to_category.joblib",
    )
    request.app.state.classifier.load_from_disk()
    request.app.state.auto_trained_recent = True
    fb.mark_retrained_now()
    logger.info("retraining finished")
    return True


@router.post("/feedback/classification", response_model=ClassificationFeedbackResponse)
def feedback_classification(req: ClassificationFeedbackRequest, request: Request) -> ClassificationFeedbackResponse:
    fb = request.app.state.feedback
    out = fb.record_classification_correction(
        name=req.name,
        description=req.description,
        name_fr=req.name_fr,
        description_fr=req.description_fr,
        pack_name=req.pack_name,
        corrected_category_id=req.corrected_category_id,
        corrected_subcategory_id=req.corrected_subcategory_id,
        corrected_parent_id=req.corrected_parent_id,
        source=req.source,
        corrected_category_name=req.corrected_category_name,
        corrected_subcategory_name=req.corrected_subcategory_name,
    )
    logger.info(
        "feedback_classification_saved source=%s category_id=%s subcategory_id=%s",
        req.source,
        req.corrected_category_id,
        req.corrected_subcategory_id,
    )
    key = classification_lookup_key(
        {
            "name": req.name,
            "description": req.description,
            "name_fr": req.name_fr,
            "description_fr": req.description_fr,
            "pack_name": req.pack_name,
        }
    )
    preview = (key[:120] + "...") if len(key) > 120 else key
    auto_trained = _try_auto_retrain(request)
    return ClassificationFeedbackResponse(
        status="ok",
        action=str(out.get("memory_action") or "insert"),
        pending_action=str(out.get("pending_action") or "insert"),
        retrain_needed=bool(out.get("retrain_needed", False)),
        auto_trained=auto_trained,
        normalized_key_preview=preview,
    )


@router.post("/feedback/classification/batch", response_model=list[ClassificationFeedbackResponse])
def feedback_classification_batch(req: ClassificationFeedbackBatchRequest, request: Request) -> list[ClassificationFeedbackResponse]:
    out: list[ClassificationFeedbackResponse] = []
    for item in req.items:
        out.append(feedback_classification(item, request))
    return out


@router.post("/feedback/link", response_model=LinkFeedbackResponse)
def feedback_link(req: LinkFeedbackRequest, request: Request) -> LinkFeedbackResponse:
    fb = request.app.state.feedback
    prov = {
        "name": req.name,
        "description": req.description,
        "name_fr": req.name_fr,
        "description_fr": req.description_fr,
        "pack_name": req.pack_name,
    }
    out = fb.record_link_validation(prov, req.corrected_parent_id, source=req.source)
    auto_trained = _try_auto_retrain(request)
    return LinkFeedbackResponse(
        status="ok",
        action=str(out.get("memory_action") or "insert"),
        retrain_needed=bool(out.get("retrain_needed", False)),
        auto_trained=auto_trained,
    )


@router.post("/feedback/link/batch", response_model=list[LinkFeedbackResponse])
def feedback_link_batch(req: LinkFeedbackBatchRequest, request: Request) -> list[LinkFeedbackResponse]:
    out: list[LinkFeedbackResponse] = []
    for item in req.items:
        out.append(feedback_link(item, request))
    return out


@router.post("/feedback/pending/validate", response_model=ValidatePendingFeedbackResponse)
def validate_pending(req: ValidatePendingFeedbackRequest, request: Request) -> ValidatePendingFeedbackResponse:
    fb = request.app.state.feedback
    ok = fb.validate_pending_feedback(req.feedback_id)
    count = fb.validated_feedback_count()
    auto_trained = _try_auto_retrain(request)
    return ValidatePendingFeedbackResponse(
        status="ok" if ok else "not_found",
        validated=ok,
        validated_feedback_count=count,
        retrain_needed=bool(fb.should_auto_retrain()),
        auto_trained=auto_trained,
    )
