"""
Construction des features textuelles et pseudo-features pour classification.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from app.services.text_normalizer import normalize_free_text, normalize_product_text
from app.utils.text_utils import join_non_empty, safe_str


def _fold_latin(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _training_category_blob(row: dict[str, Any]) -> str:
    """Libellés catégorie tels que dans le fichier Excel (FR + AR)."""
    fr = safe_str(
        row.get("category_fr")
        or row.get("categorie_fr")
        or row.get("category_name_fr")
        or row.get("Categorie")
        or row.get("Catégorie")
    ).strip()
    ar = safe_str(
        row.get("category_ar")
        or row.get("categorie_ar")
        or row.get("category_name_ar")
        or row.get("Catégorie (AR)")
    ).strip()
    parts = [p for p in (fr, ar) if p]
    return " ".join(parts).strip()


def expand_text_with_matching_taxonomy_labels(
    normalized_text: str,
    category_display: dict[int, dict[str, str]] | None,
) -> str:
    """
    Si le texte produit contient déjà un libellé de catégorie (FR ou AR) issu de la taxonomie
    embarquée (mêmes chaînes que le Excel d'entraînement), réinjecte la paire FR+AR pour
    rapprocher le vecteur TF-IDF de celui vu à l'entraînement.
    """
    if not category_display or not (normalized_text or "").strip():
        return normalized_text
    text = normalized_text
    text_l = _fold_latin(text.lower())
    extras: list[str] = []
    seen: set[str] = set()
    for labels in category_display.values():
        fr = safe_str(labels.get("fr")).strip()
        ar = safe_str(labels.get("ar")).strip()
        hit = False
        if fr:
            fl = _fold_latin(fr.lower())
            if len(fl) >= 4:
                if fl in text_l:
                    hit = True
            elif fl and re.search(
                rf"(?<![a-z0-9àâäéèêëïîôùûüç]){re.escape(fl)}(?![a-z0-9àâäéèêëïîôùûüç])",
                text_l,
            ):
                hit = True
        if not hit and ar and ar in text:
            hit = True
        if hit:
            key = f"{fr}\u0000{ar}"
            if key in seen:
                continue
            seen.add(key)
            if fr:
                extras.append(fr)
            if ar:
                extras.append(ar)
    if not extras:
        return text
    return f"{text} {' '.join(extras)}".strip()


def build_raw_text(product: dict[str, Any]) -> str:
    return join_non_empty(
        [
            safe_str(product.get("name")),
            safe_str(product.get("description")),
            safe_str(product.get("pack_name")),
            safe_str(product.get("name_fr")),
            safe_str(product.get("description_fr")),
        ],
        sep=" ",
    )


def build_normalized_text(product: dict[str, Any]) -> str:
    return normalize_product_text(product)


def _has_digits(text: str) -> bool:
    return bool(re.search(r"\d", text))


def _detect_unit_token(text: str) -> str:
    t = text.lower()
    if re.search(r"\b\d+\s*ml\b|\d+ml", t):
        return "UNIT_ML"
    if re.search(r"\b\d+\s*l\b|\d+l\b", t):
        return "UNIT_L"
    if re.search(r"\b\d+\s*kg\b", t):
        return "UNIT_KG"
    if re.search(r"\b\d+\s*go\b|\b\d+\s*gb\b", t):
        return "UNIT_STORAGE"
    return "UNIT_NONE"


def _title_length_bucket(name: str) -> str:
    n = len(name.strip())
    if n <= 20:
        return "TL_SHORT"
    if n <= 45:
        return "TL_MEDIUM"
    return "TL_LONG"


def append_manual_feature_tokens(normalized_text: str, product: dict[str, Any]) -> str:
    """
    Ajoute des tokens discrets en fin de chaîne pour que le TF-IDF puisse les exploiter.
    """
    tokens: list[str] = []
    if _has_digits(normalized_text):
        tokens.append("HAS_DIGITS")
    tokens.append(_detect_unit_token(normalized_text))
    name = safe_str(product.get("name")) or safe_str(product.get("name_fr"))
    tokens.append(_title_length_bucket(name))
    if "__brand__" in normalized_text:
        tokens.append("HAS_BRAND_TOKEN")
    return (normalized_text + " " + " ".join(tokens)).strip()


def build_text_for_embedding(product: dict[str, Any]) -> str:
    """
    Texte pour sentence-transformers : **name + description + name_fr + description_fr**
    (sans `pack_name`), puis même pipeline de normalisation que le catalogue.
    """
    return normalize_free_text(
        product.get("name"),
        product.get("description"),
        "",
        product.get("name_fr"),
        product.get("description_fr"),
    )


def build_text_for_tfidf(
    product: dict[str, Any],
    *,
    category_display: dict[int, dict[str, str]] | None = None,
    description_extra_copies: int = 0,
) -> str:
    norm = build_normalized_text(product)
    if description_extra_copies > 0:
        desc = safe_str(product.get("description") or product.get("description_fr"))
        if desc.strip():
            norm = (norm + " " + " ".join([desc.strip()] * description_extra_copies)).strip()
    norm = expand_text_with_matching_taxonomy_labels(norm, category_display)
    return append_manual_feature_tokens(norm, product)


def product_dict_from_classify_request(body: dict[str, Any]) -> dict[str, Any]:
    """Adapte le corps /classify en dict compatible normalize/build."""
    return {
        "name": body.get("name"),
        "description": body.get("description"),
        "pack_name": body.get("pack_name"),
        "name_fr": body.get("name_fr"),
        "description_fr": body.get("description_fr"),
    }


def classify_request_dict_from_provider_product(prov: dict[str, Any]) -> dict[str, Any]:
    """Même champs texte que ClassifyRequest pour clf.predict (évite les clés fournisseur)."""
    return {
        "name": prov.get("name"),
        "description": prov.get("description"),
        "name_fr": prov.get("name_fr"),
        "description_fr": prov.get("description_fr"),
        "pack_name": prov.get("pack_name"),
        "predict_subcategory": False,
    }


def build_training_text(row: dict[str, Any]) -> str:
    """
    Texte d'entraînement FR/AR + description.

    Les libellés **Catégorie** / **Catégorie (AR)** du fichier Excel (champs ``category_fr`` /
    ``category_ar`` sur la ligne) sont ajoutés tels quels pour que le TF-IDF aligne le document
    sur la taxonomie importée.
    """
    nom_fr = safe_str(row.get("nom_fr") or row.get("name_fr") or row.get("name"))
    nom_ar = safe_str(row.get("nom_ar") or row.get("name_ar"))
    description = safe_str(row.get("description") or row.get("description_fr"))
    base = normalize_free_text(nom_fr, description, "", nom_ar, "")
    # Quelques typos produits / marques (hors taxonomie Excel)
    typo_hints: dict[str, str] = {
        "bisicreme": "biscuit",
        "ifone": "iphone",
        "infon": "iphone",
    }
    enriched = base
    for k, v in typo_hints.items():
        if k in enriched:
            enriched += f" {v}"
    cat_blob = _training_category_blob(row)
    if cat_blob:
        enriched = f"{enriched} {cat_blob}".strip()
        enriched = f"{enriched} {cat_blob}".strip()
    return enriched.strip()
