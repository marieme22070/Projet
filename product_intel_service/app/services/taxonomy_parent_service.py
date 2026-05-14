"""
parent_category optionnelle à partir des libellés de catégorie (FR/AR), sans liste Excel imposée.
"""

from __future__ import annotations


def infer_parent_category(category_name_fr: str, category_name_ar: str | None) -> str | None:
    fr = (category_name_fr or "").lower()
    ar = (category_name_ar or "").strip()
    blob = f"{fr} {ar}"

    dairy_fr = (
        "lait",
        "yaourt",
        "yogourt",
        "fromage",
        "beurre",
        "crème",
        "creme",
        "kéfir",
        "kefir",
        "fermenté",
    )
    dairy_ar = ("حليب", "لبن", "زبادي", "جبن", "زبدة", "قشطة", "رايب", "شكوة")

    if any(x in fr for x in dairy_fr) or any(x in ar for x in dairy_ar):
        return "Produits laitiers"

    juice_fr = ("jus", "nectar", "smoothie")
    juice_ar = ("عصير",)
    if any(x in fr for x in juice_fr) or any(x in ar for x in juice_ar):
        return "Boissons"

    snack_fr = ("biscuit", "gâteau", "gateau", "chocolat", "bonbon", "chips", "snack", "barre")
    snack_ar = ("بسكويت", "شوكولات", "كيك")
    if any(x in fr for x in snack_fr) or any(x in ar for x in snack_ar):
        return "Snacks"

    # Catégories souvent « racines » : pas de parent
    standalone = (
        "riz",
        "eau",
        "thé",
        "the",
        "sucre",
        "farine",
        "sel",
        "café",
        "cafe",
        "أرز",
        "ماء",
        "شاي",
        "سكر",
        "قهوة",
    )
    if any(x == fr.strip() or fr.strip().startswith(x + " ") for x in standalone if fr):
        return None
    if ar and any(ar == x or ar.startswith(x) for x in standalone if len(x) >= 2):
        return None

    return None
