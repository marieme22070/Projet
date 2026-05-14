"""Schémas POST /feedback/* (corrections Hajety / admin)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassificationFeedbackRequest(BaseModel):
    """Correction après audit (compatible Hajety : parent_id = produit catalogue)."""

    name: str | None = None
    description: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    pack_name: str | None = None
    corrected_category_id: int = Field(..., description="ID catégorie validé")
    corrected_subcategory_id: int | None = Field(None, description="ID sous-catégorie validé")
    corrected_category_name: str | None = Field(None, description="Libellé catégorie (correction admin)")
    corrected_subcategory_name: str | None = Field(None, description="Libellé sous-catégorie (correction admin)")
    corrected_parent_id: int | None = Field(None, description="product_id catalogue Hajety si connu")
    source: str = Field(default="admin_feedback", description="admin_feedback | corrected | validated")


class ClassificationFeedbackResponse(BaseModel):
    status: str
    action: str  # insert | update
    pending_action: str | None = None
    retrain_needed: bool = False
    auto_trained: bool = False
    normalized_key_preview: str = Field(..., description="Préfixe de la clé normalisée (debug)")


class LinkFeedbackRequest(BaseModel):
    """Mémoriser une liaison fournisseur → parent catalogue validée."""

    name: str | None = None
    description: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    pack_name: str | None = None
    corrected_parent_id: int = Field(..., description="product_id catalogue validé")
    source: str = Field(default="validated", description="validated | admin_feedback | corrected")


class LinkFeedbackResponse(BaseModel):
    status: str
    action: str
    retrain_needed: bool = False
    auto_trained: bool = False


class ValidatePendingFeedbackRequest(BaseModel):
    feedback_id: str


class ValidatePendingFeedbackResponse(BaseModel):
    status: str
    validated: bool
    validated_feedback_count: int
    retrain_needed: bool
    auto_trained: bool = False


class ClassificationFeedbackBatchRequest(BaseModel):
    items: list[ClassificationFeedbackRequest]


class LinkFeedbackBatchRequest(BaseModel):
    items: list[LinkFeedbackRequest]
