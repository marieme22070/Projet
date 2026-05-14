"""Représentations produit (catalogue central et fournisseur)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class CatalogProduct(BaseModel):
    """Produit issu du catalogue central (products.json)."""

    product_id: int
    name: str | None = None
    pack_name: str | None = None
    description: str | None = None
    category_id: int | None = None
    subcategory_id: int | None = None
    category_name: str | None = None
    subcategory_name: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    supplier_name: str | None = None
    supplier_code: str | None = None
    selling_price: float | None = None
    purchasing_price: float | None = None
    unit_type: int | str | None = None
    status: str | None = None

    model_config = {"extra": "allow"}

    @field_validator("name", "pack_name", "description", "name_fr", "description_fr", mode="before")
    @classmethod
    def _strip_strings(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v


class ProviderProductInput(BaseModel):
    """Produit importé côté fournisseur pour matching."""

    name: str | None = None
    description: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    pack_name: str | None = None
    selling_price: float | None = None
    supplier_name: str | None = None
    supplier_code: str | None = None

    model_config = {"extra": "ignore"}
