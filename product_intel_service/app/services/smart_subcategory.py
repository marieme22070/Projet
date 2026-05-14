"""
Sous-catégorie « intelligente » : préfixe type (libellé catégorie) + queue distinctive (marque / ligne produit).
"""

from __future__ import annotations

import re

from app.services.hierarchy_text import FR_STOPWORDS, clean_product_text


def _tokens_without_category(name: str, category_fr: str) -> list[str]:
    n = clean_product_text(name)
    if not n:
        return []
    cat_tokens = set()
    if category_fr:
        cat_tokens = {t for t in clean_product_text(category_fr).split() if len(t) > 1}
    out: list[str] = []
    for raw in n.split():
        t = raw.lower()
        if t in FR_STOPWORDS or len(t) < 2:
            continue
        if t in cat_tokens:
            continue
        out.append(raw)
    return out


def _title_case_phrase(words: list[str]) -> str:
    if not words:
        return ""
    return " ".join(w[:1].upper() + w[1:].lower() if w else w for w in words)


def infer_smart_subcategory(
    name_fr: str,
    name_ar: str,
    category_fr: str,
    category_ar: str,
    *,
    max_tail_tokens: int = 4,
) -> tuple[str, str]:
    """
    Ex. « Lait entier Mouchoix 1L » + catégorie « Lait » → « Lait Mouchoix » (FR).
    AR : même logique sur name_ar si disponible.
    """
    cat_fr = (category_fr or "").strip()
    tail_fr = _tokens_without_category(name_fr, cat_fr)[:max_tail_tokens]
    if cat_fr and tail_fr:
        sub_fr = f"{cat_fr} {_title_case_phrase(tail_fr)}".strip()
    elif tail_fr:
        sub_fr = _title_case_phrase(tail_fr)
    else:
        sub_fr = cat_fr

    cat_ar = (category_ar or "").strip()
    tail_ar = _tokens_without_category(name_ar, cat_ar)[:max_tail_tokens]
    if cat_ar and tail_ar:
        sub_ar = f"{cat_ar} {' '.join(tail_ar)}".strip()
    elif tail_ar:
        sub_ar = " ".join(tail_ar)
    else:
        sub_ar = cat_ar

    sub_fr = re.sub(r"\s+", " ", sub_fr).strip()
    sub_ar = re.sub(r"\s+", " ", sub_ar).strip()
    return sub_fr, sub_ar
