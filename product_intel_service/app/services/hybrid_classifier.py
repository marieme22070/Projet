"""
Fusion signal mots-clés catalogue (appris) + sortie modèle ML.
"""

from __future__ import annotations

from typing import Any

from app.config import settings


def apply_learned_keyword_override(
    pred_cat: int,
    cat_conf: float,
    cat_gap: float,
    top_categories: list[dict[str, Any]],
    *,
    kw_cat: int | None,
    kw_raw: float,
    kw_margin: float,
    category_names: dict[int, str],
    category_names_ar: dict[int, str],
    valid_category_ids: set[int] | None = None,
) -> tuple[int, float, float, list[dict[str, Any]], str]:
    """
    Si le moteur mots-clés du catalogue est nettement plus sûr que le softmax SGD,
    on prend sa catégorie et on remonte la confiance (évite trop de « uncertain »).
    Retourne (pred, conf, gap, top_categories, source_suffix) où source_suffix est
    '' | '_keyword' | '_keyword_tie'.
    """
    if kw_cat is None or kw_raw <= 0:
        return pred_cat, cat_conf, cat_gap, top_categories, ""

    if valid_category_ids is not None and int(kw_cat) not in valid_category_ids:
        return pred_cat, cat_conf, cat_gap, top_categories, ""

    min_raw = float(settings.catalog_keyword_min_raw)
    min_margin = float(settings.catalog_keyword_min_margin)
    low_ml = float(settings.catalog_keyword_low_ml_confidence)

    strong_kw = kw_raw >= min_raw and kw_margin >= min_margin
    rescue_ml = cat_conf < low_ml and kw_raw >= min_raw * 0.65 and kw_margin >= min_margin * 0.5

    if not strong_kw and not rescue_ml:
        return pred_cat, cat_conf, cat_gap, top_categories, ""

    if kw_cat == pred_cat:
        boost = 0.12 + 0.06 * min(3.0, kw_margin)
        new_conf = max(cat_conf, min(0.92, cat_conf + boost))
        new_gap = max(cat_gap, 0.12)
        if top_categories:
            top_categories[0]["score"] = new_conf
        return pred_cat, new_conf, new_gap, top_categories, "_keyword_tie"

    # Override catégorie
    new_conf = max(0.72, min(0.93, 0.58 + 0.12 * min(3.0, kw_raw)))
    new_gap = max(0.15, kw_margin * 0.25)
    pn = str(category_names.get(int(kw_cat), "") or "")
    par = category_names_ar.get(int(kw_cat)) or None
    if top_categories:
        top_categories[0] = {
            "category_id": int(kw_cat),
            "category_name": pn,
            "category_name_ar": par,
            "score": new_conf,
        }
    return int(kw_cat), new_conf, new_gap, top_categories, "_keyword"
