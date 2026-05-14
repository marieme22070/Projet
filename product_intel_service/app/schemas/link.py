"""Requêtes / réponses liaison produit."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.schemas.product import ProviderProductInput

_PRODUCT_FIELDS = frozenset(ProviderProductInput.model_fields.keys())


class LinkRequest(BaseModel):
    provider_product: ProviderProductInput
    top_k: int = Field(default=5, ge=1, le=50)

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_or_alias_nested_body(cls, data: Any) -> Any:
        """Clients often POST flat JSON ({name, description, ...}) without provider_product."""
        if not isinstance(data, dict):
            return data
        if "provider_product" in data:
            return data
        for key in ("product", "article"):
            nested = data.get(key)
            if isinstance(nested, dict):
                out: dict[str, Any] = {"provider_product": dict(nested)}
                if "top_k" in data:
                    out["top_k"] = data["top_k"]
                return out
        top_k = data.get("top_k")
        prov: dict[str, Any] = {k: data[k] for k in _PRODUCT_FIELDS if k in data}
        name_alt = data.get("title") or data.get("product_name") or data.get("label")
        if name_alt and not prov.get("name"):
            prov = {**prov, "name": name_alt}
        if prov:
            out = {"provider_product": prov}
            if top_k is not None:
                out["top_k"] = top_k
            return out
        return data


class MatchCandidate(BaseModel):
    product_id: int
    score: float
    name: str | None = None
    category_id: int | None = None
    subcategory_id: int | None = None
    embedding_score: float | None = Field(default=None, description="Similarité cosinus brute (0–1)")
    lexical_score: float | None = Field(default=None, description="RapidFuzz token_set_ratio normalisé")
    rerank_final_score: float | None = Field(default=None, description="Score fusionné avant décision")


class LinkThresholds(BaseModel):
    auto_link: float
    audit: float
    effective_auto_link: float | None = Field(default=None, description="Seuil auto effectif (dynamique)")
    effective_audit: float | None = Field(default=None, description="Seuil audit effectif (dynamique)")


class LinkResponse(BaseModel):
    decision: str  # auto_link | audit | draft
    best_match: MatchCandidate | None = None
    candidates: list[MatchCandidate]
    thresholds: LinkThresholds
    decision_reason: str | None = Field(
        default=None,
        description="high_confidence | ambiguous_gap | low_score",
    )
    link_top1_top2_gap: float | None = Field(default=None, description="Écart score top1 − top2 après rerank")
    source: str = Field(default="model", description="memory | model")
    memory_score: float | None = Field(default=None, description="0–100 si source=memory")
    memory_match_type: str | None = Field(default=None, description="exact | fuzzy si source=memory")
    auto_trained: bool = Field(default=False, description="True si auto-retraining récent déclenché")
