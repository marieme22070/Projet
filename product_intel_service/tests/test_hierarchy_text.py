from __future__ import annotations

from app.services.hierarchy_text import apply_synonyms, build_hierarchy_training_text, clean_product_text
from app.services.smart_subcategory import infer_smart_subcategory


def test_clean_product_text() -> None:
    assert "calcium" in clean_product_text("Lait UHT 1L (riche en calcium!!!)")


def test_synonyms() -> None:
    t = apply_synonyms("produit laitier entier", {})
    assert "produits" in t or "laitier" in t


def test_build_hierarchy_training_text_weights_description() -> None:
    s = build_hierarchy_training_text(
        "Lait",
        "",
        "entier UHT calcium",
        "",
        description_weight=2,
    )
    assert s.count("calcium") >= 2


def test_infer_smart_subcategory() -> None:
    sf, _ = infer_smart_subcategory(
        "Lait entier Mouchoix 1L",
        "",
        "Lait",
        "",
    )
    assert "lait" in sf.lower()
    assert "mouchoix" in sf.lower()
