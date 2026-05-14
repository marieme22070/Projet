"""Extraction d'attributs techniques."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.extract import ExtractRequest, ExtractResponse
from app.services.attribute_extractor import extract_attributes

router = APIRouter(tags=["extract"])


@router.post("/extract-attributes", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    attrs, conf, src = extract_attributes(
        req.name,
        req.description,
        predicted_category_id=req.predicted_category_id,
        predicted_subcategory_id=req.predicted_subcategory_id,
    )
    return ExtractResponse(attributes=attrs, confidence_by_attribute=conf, source_by_attribute=src)
