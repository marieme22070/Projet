"""Extraction d'attributs techniques."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    predicted_category_id: int | None = None
    predicted_subcategory_id: int | None = None


class ExtractResponse(BaseModel):
    attributes: dict[str, str | None]
    confidence_by_attribute: dict[str, float]
    source_by_attribute: dict[str, str] | None = Field(
        default=None,
        description="regex | heuristic (optionnel pour debug)",
    )
