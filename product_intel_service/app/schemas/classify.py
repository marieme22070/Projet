"""Requêtes / réponses classification."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    pack_name: str | None = None
    predict_subcategory: bool = False


class CategoryCandidate(BaseModel):
    category_id: int
    category_name: str
    category_name_ar: str | None = None
    score: float


class SubcategoryCandidate(BaseModel):
    subcategory_id: int
    subcategory_name: str
    subcategory_name_ar: str | None = None
    category_id: int
    score: float


class ClassifyResponse(BaseModel):
    predicted_category_id: int | None
    predicted_category_name: str | None
    predicted_category_name_ar: str | None = None
    category_confidence: float
    predicted_subcategory_id: int | None
    predicted_subcategory_name: str | None
    predicted_subcategory_name_ar: str | None = None
    subcategory_confidence: float
    top_categories: list[CategoryCandidate]
    top_subcategories: list[SubcategoryCandidate]
    source: str = Field(default="model", description="memory | model")
    memory_score: float | None = Field(default=None, description="Score fuzzy 0–100 si source=memory")
    memory_match_type: str | None = Field(default=None, description="exact | fuzzy si source=memory")
    auto_trained: bool = Field(default=False, description="True si auto-retraining récent déclenché")
    completeness_score: int = Field(default=0, description="Score de complétude 0-100")
    # Seuils dynamiques (optionnel ; rétrocompatible)
    confidence_status: str | None = Field(default=None, description="confident | ambiguous | uncertain")
    confidence_reason: str | None = Field(
        default=None,
        description="high_confidence | ambiguous_gap | low_score | medium_confidence",
    )
    top1_top2_gap: float | None = Field(default=None, description="Écart top1-top2 sur la catégorie")
    category_confidence_status: str | None = None
    category_confidence_reason: str | None = None
    subcategory_confidence_status: str | None = None
    subcategory_confidence_reason: str | None = None
    subcategory_top1_top2_gap: float | None = None
    parent_category: str | None = Field(
        default=None,
        description="Groupe optionnel (ex. Produits laitiers) déduit des libellés ; null si non pertinent",
    )
    classification_source: str | None = Field(
        default=None,
        description="memory | model | model_keyword | model_keyword_tie",
    )
