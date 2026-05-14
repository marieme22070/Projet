from __future__ import annotations

import pandas as pd

from app.services.catalogue_xlsx_dataset import (
    build_taxonomy_maps,
    embedded_taxonomy_artifact_extras,
    fold_header,
    load_products_from_bilingual_catalogue_xlsx,
    load_products_from_catalogue_xlsx,
)


def test_fold_header_accents() -> None:
    assert fold_header("  Désignation ") == "designation"
    assert fold_header("Nom catégorie") == "nom_categorie"


def test_load_products_from_catalogue_xlsx_minimal(tmp_path) -> None:
    path = tmp_path / "mini.xlsx"
    df = pd.DataFrame(
        [
            {
                "Désignation": "Samsung Galaxy A15 128 Go Noir",
                "nom_categorie": "Electro",
                "sous_categorie": "Phones",
                "description": "Smartphone",
            }
        ]
    )
    df.to_excel(path, index=False, engine="openpyxl")

    categories = [{"category_id": 1, "name": "Electro", "category_name_fr": "Electro"}]
    subcategories = [
        {"subcategory_id": 10, "category_id": 1, "name": "Phones", "subcategory_name_fr": "Phones"}
    ]
    products, stats = load_products_from_catalogue_xlsx(path, categories, subcategories)
    assert len(products) == 1
    assert products[0]["category_id"] == 1
    assert products[0]["subcategory_id"] == 10
    assert "galaxy" in products[0]["text_input"].lower()
    assert stats["rows_labeled"] == 1
    assert stats["skipped_no_category_subcategory"] == 0


def test_build_taxonomy_maps() -> None:
    c, s = build_taxonomy_maps(
        [{"category_id": 2, "category_name_fr": "Maison"}],
        [{"subcategory_id": 20, "category_id": 2, "subcategory_name_fr": "Linge"}],
    )
    assert c["maison"] == 2
    assert s["linge"] == (20, 2)


def test_load_products_from_bilingual_catalogue_xlsx(tmp_path) -> None:
    path = tmp_path / "bilingual.xlsx"
    df = pd.DataFrame(
        [
            {
                "Nom (FR)": "Beurre demi-sel",
                "Nom (AR)": "زبدة مملحة",
                "Catégorie": "Beurre",
                "Catégorie (AR)": "زبدة",
            },
            {
                "Nom (FR)": "Lait entier 1L",
                "Nom (AR)": "حليب كامل",
                "Catégorie": "Lait",
                "Catégorie (AR)": "حليب",
            },
        ]
    )
    df.to_excel(path, index=False, engine="openpyxl")

    products, synthetic, display, stats = load_products_from_bilingual_catalogue_xlsx(path)
    assert len(products) == 2
    assert len(display) == 2
    assert stats["mode"] == "bilingual_embedded_taxonomy"
    assert {p["category_id"] for p in products} == {1, 2}
    assert all(p["subcategory_id"] == p["category_id"] for p in products)
    assert len(synthetic) == 2
    ce, se = embedded_taxonomy_artifact_extras(display)
    assert ce["taxonomy_source"] == "embedded"
    assert se["subcats_by_category"][1] == [1]
