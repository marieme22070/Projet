"""Analyse texte produit (nom + descriptions) pour pipelines hybrides."""

from __future__ import annotations

from typing import Any

from app.services.classification_sanity import combined_classify_blob


def merged_product_text(body: dict[str, Any]) -> str:
    """Texte unique FR/AR pour scoring mots-clés ou similarité."""
    return combined_classify_blob(body)
