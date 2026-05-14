"""Requête / réponse POST /predict-category (classification hiérarchique)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictCategoryRequest(BaseModel):
    name_fr: str | None = None
    name_ar: str | None = None
    description_fr: str | None = None
    description_ar: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class TaxonPrediction(BaseModel):
    id: int | None = None
    name_fr: str = ""
    name_ar: str = ""
    confidence: float = 0.0


class CategoryPrediction(BaseModel):
    id: int | None = None
    name_fr: str = ""
    name_ar: str = ""
    parent_id: int | None = None
    confidence: float = 0.0


class SubcategoryPrediction(BaseModel):
    name_fr: str = ""
    name_ar: str = ""
    source: str = "heuristic_brand_tail"


class PredictCategoryResponse(BaseModel):
    parent_category: TaxonPrediction
    category: CategoryPrediction
    subcategory: SubcategoryPrediction
    top_parent_categories: list[TaxonPrediction] = []
    top_categories: list[CategoryPrediction] = []
    low_confidence: bool = False
    suggest_new_taxonomy_review: bool = False
    models: dict[str, str | None] = {}
    text_preview: str | None = Field(default=None, description="Aperçu du texte utilisé pour le modèle")
