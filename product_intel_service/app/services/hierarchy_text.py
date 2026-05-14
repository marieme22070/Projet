"""
Texte pour classification hiérarchique produit : nettoyage, synonymes (FR/AR léger), clé de dédoublonnage.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

# Synonymes FR → forme canonique (extension via JSON optionnel)
DEFAULT_SYNONYMS_FR: dict[str, str] = {
    "laitier": "produits laitiers",
    "produit laitier": "produits laitiers",
    "creme": "crème",
    "cafe": "café",
    "jus de fruit": "jus",
    "boisson": "boissons",
    "shampoing": "shampooing",
    "cosmetique": "cosmétique",
    "biscuit": "biscuits",
    "gateau": "gâteau",
    "snack": "snacks",
    "yaourt": "yogourt",
    "yoghurt": "yogourt",
}

# Mots vides FR minimaux (titre + queue sous-catégorie)
FR_STOPWORDS: frozenset[str] = frozenset(
    {
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "de",
        "du",
        "et",
        "au",
        "aux",
        "en",
        "pour",
        "avec",
        "sans",
        "ml",
        "l",
        "g",
        "kg",
        "x",
        "lot",
        "pack",
    }
)


def load_synonyms_extra(path: Any | None) -> dict[str, str]:
    """Charge un JSON {\"synonyme\": \"canonique\", ...} si le fichier existe."""
    if path is None:
        return {}
    p = path if hasattr(path, "exists") else None
    if p is None or not p.exists():
        return {}
    try:
        import json

        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k).strip().lower(): str(v).strip().lower() for k, v in data.items()}
    except Exception:
        return {}
    return {}


def strip_special_chars(text: str) -> str:
    """Garde lettres (latin/arabe), chiffres et espaces ; le reste → espace."""
    if not text:
        return ""
    # Lettres arabes \u0600-\u06FF + latin + chiffres
    return re.sub(r"[^\w\s\u0600-\u06FF]", " ", text, flags=re.UNICODE)


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def clean_product_text(text: str) -> str:
    """Minuscules (latin), espaces, sans caractères parasites."""
    t = normalize_unicode(text or "").strip()
    t = strip_special_chars(t)
    t = _lowercase_latin_only(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _lowercase_latin_only(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(ch.lower())
        else:
            out.append(ch)
    return "".join(out)


def apply_synonyms(text: str, synonyms: dict[str, str] | None = None) -> str:
    syn = {**DEFAULT_SYNONYMS_FR, **(synonyms or {})}
    if not text:
        return ""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        matched = False
        for n in (3, 2, 1):
            if i + n <= len(tokens):
                phrase = " ".join(tokens[i : i + n]).lower()
                if phrase in syn:
                    out.append(syn[phrase])
                    i += n
                    matched = True
                    break
        if not matched:
            out.append(tokens[i].lower())
            i += 1
    return " ".join(out)


def build_hierarchy_training_text(
    name_fr: str,
    name_ar: str,
    desc_fr: str,
    desc_ar: str,
    *,
    synonyms: dict[str, str] | None = None,
    description_weight: int = 2,
) -> str:
    """
    Concatène nom + description (FR/AR). La description est répétée pour peser plus sur les mots-clés.
    """
    nf = clean_product_text(apply_synonyms(name_fr, synonyms))
    na = clean_product_text(name_ar)
    df = clean_product_text(apply_synonyms(desc_fr, synonyms))
    da = clean_product_text(desc_ar)
    parts: list[str] = []
    if nf:
        parts.append(nf)
    if na:
        parts.append(na)
    if df:
        parts.extend([df] * max(1, description_weight))
    if da:
        parts.append(da)
    return " ".join(parts).strip()


def deduplication_key(
    name_fr: str,
    desc_fr: str,
    parent_fr: str,
    cat_fr: str,
) -> str:
    base = "|".join(
        [
            clean_product_text(name_fr),
            clean_product_text(desc_fr),
            clean_product_text(parent_fr),
            clean_product_text(cat_fr),
        ]
    )
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:32]
