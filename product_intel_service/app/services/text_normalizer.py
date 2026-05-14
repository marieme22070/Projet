"""
Normalisation de texte produit multilingue (arabe + français + bruit).
Objectif : texte canonique pour TF-IDF / embeddings sans dégrader l'arabe.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz, process

from app.utils.text_utils import join_non_empty, safe_str

# Dictionnaire de marques connues (extension facile)
BRAND_CANONICAL: dict[str, str] = {
    "apple": "apple",
    "iphone": "apple",
    "samsung": "samsung",
    "xiaomi": "xiaomi",
    "huawei": "huawei",
    "oppo": "oppo",
    "nokia": "nokia",
    "sony": "sony",
    "dell": "dell",
    "hp": "hp",
    "lenovo": "lenovo",
    "lg": "lg",
    "bosch": "bosch",
    "philips": "philips",
    "whirlpool": "whirlpool",
    "dyson": "dyson",
    "canon": "canon",
    "nikon": "nikon",
    "chanel": "chanel",
    "dior": "dior",
    "lancome": "lancome",
    "lancôme": "lancome",
    "loreal": "loreal",
    "l'oréal": "loreal",
    "maybelline": "maybelline",
    "nivea": "nivea",
    "gillette": "gillette",
    "oral-b": "oralb",
    "oralb": "oralb",
}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strip_urls(text: str) -> str:
    """Supprime les URLs (bruit fréquent dans imports)."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)


def _collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _lowercase_latin_fragments(text: str) -> str:
    """
    Met en minuscules les segments latins uniquement (ne touche pas aux autres scripts).
    """
    chars: list[str] = []
    for ch in text:
        if "A" <= ch <= "Z" or "a" <= ch <= "z":
            chars.append(ch.lower())
        else:
            chars.append(ch)
    return "".join(chars)


def _normalize_units(text: str) -> str:
    t = text
    # Stockage numérique
    t = re.sub(r"(?i)\b(\d+)\s*(gb|giga|go|g o)\b", r"\1 go", t)
    t = re.sub(r"(?i)\b(\d+)\s*tb\b", r"\1 tb", t)
    t = re.sub(r"(?i)\b(\d+)\s*mb\b", r"\1 mb", t)
    # RAM
    t = re.sub(r"(?i)\b(\d+)\s*(go|gb)\s*(de\s*)?ram\b", r"\1 go ram", t)
    t = re.sub(r"(?i)\b(\d+)\s*g\s*ram\b", r"\1 go ram", t)
    # Poids / volume
    t = re.sub(r"(?i)\b(kilogramme|kilogrammes|kilo|kg)\b", "kg", t)
    t = re.sub(r"(?i)\b(litre|litres|liter|liters|\bl\b)\b", "l", t)
    t = re.sub(r"(?i)\b(ml|مليلتر|مللتر)\b", "ml", t)
    t = re.sub(r"(?i)\b(cm|centimetre|centimetres|centimètres)\b", "cm", t)
    t = re.sub(r"(?i)\b(mm)\b", "mm", t)
    # coller nombre + ml
    t = re.sub(r"(\d)\s+ml\b", r"\1ml", t)
    t = re.sub(r"(\d)\s+l\b", r"\1l", t)
    return t


def _insert_spaces_iphone_model(text: str) -> str:
    """
    Heuristiques type iphone14pro -> iphone 14 pro (sur segments latins collés).
    """
    t = text
    t = re.sub(r"(?i)iphone\s*(\d+)\s*pro\s*max", r"iphone \1 pro max", t)
    t = re.sub(r"(?i)iphone\s*(\d+)\s*pro(?!\s*max)", r"iphone \1 pro", t)
    t = re.sub(r"(?i)iphone\s*(\d+)\s*simple", r"iphone \1 simple", t)
    t = re.sub(r"(?i)iphone(\d+)(promax)", r"iphone \1 pro max", t)
    t = re.sub(r"(?i)iphone(\d+)(pro|simple|max)", r"iphone \1 \2", t)
    t = re.sub(r"(?i)iphone(\d+)", r"iphone \1", t)
    return t


def _strip_punctuation_noise(text: str) -> str:
    # Conserve lettres/chiffres/espaces et quelques séparateurs utiles
    return re.sub(r"[^\w\s\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF.+-]", " ", text)


def normalize_brand_token(text: str) -> str | None:
    """
    Trouve une marque approximative via dictionnaire + RapidFuzz.
    Retourne le canonical brand ou None.
    """
    if not text:
        return None
    choices = list(BRAND_CANONICAL.keys())
    match = process.extractOne(text.lower(), choices, scorer=fuzz.partial_ratio)
    if match is None:
        return None
    _, score, key = match
    if score < 88:
        return None
    return BRAND_CANONICAL.get(key, key)


def normalize_product_text(product: dict[str, Any]) -> str:
    """
    Chaîne canonique à partir d'un dict produit (champs name, description, etc.).
    """
    parts = [
        safe_str(product.get("name")),
        safe_str(product.get("description")),
        safe_str(product.get("pack_name")),
        safe_str(product.get("name_fr")),
        safe_str(product.get("description_fr")),
    ]
    raw = join_non_empty(parts, sep=" ")
    raw = _nfc(raw)
    raw = _strip_urls(raw)
    raw = _collapse_spaces(raw)
    raw = _lowercase_latin_fragments(raw)
    raw = _normalize_units(raw)
    raw = _insert_spaces_iphone_model(raw)
    raw = _strip_punctuation_noise(raw)
    raw = _collapse_spaces(raw)
    brand = normalize_brand_token(raw)
    if brand:
        raw = f"{raw} __brand__ {brand}"
    return raw


def normalize_free_text(*parts: str | None) -> str:
    """Normalise un texte libre concaténé (même pipeline que produit)."""
    d = {
        "name": parts[0] if len(parts) > 0 else "",
        "description": parts[1] if len(parts) > 1 else "",
        "pack_name": parts[2] if len(parts) > 2 else "",
        "name_fr": parts[3] if len(parts) > 3 else "",
        "description_fr": parts[4] if len(parts) > 4 else "",
    }
    return normalize_product_text(d)
