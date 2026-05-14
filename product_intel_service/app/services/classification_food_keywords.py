"""
Règles métier légères FR/AR : corrige des prédictions incohérentes (ex. Pharmacie pour de la zebda).

Ne remplace le modèle que si un déclencheur fort est présent ET que la catégorie prédite est « suspecte »
pour ce contexte, ou si le libellé prédit est invalide (the, etc.).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FoodKeywordRule:
    triggers: tuple[str, ...]
    """Sous-chaînes présentes dans le texte produit (FR/AR latin)."""
    target_substrings: tuple[str, ...]
    """La catégorie doit contenir l’un de ces morceaux (FR ou AR)."""
    reject_if_pred_contains: tuple[str, ...] = ()
    """Si le libellé prédit contient l’un de ces termes, on tente le remplacement."""
    preferred_exact: tuple[str, ...] = ()
    """Libellés catégorie à privilégier (match exact FR/AR normalisé) si présents."""


RULES: tuple[FoodKeywordRule, ...] = (
    FoodKeywordRule(
        triggers=("زبدة", "beurre", "butter"),
        # Ne pas inclure crème/yaourt ici : sinon « Crème » est considéré comme prédiction OK pour du beurre.
        target_substrings=("beurre", "زبدة", "lait", "laitier", "produit laitier"),
        reject_if_pred_contains=(
            "pharmacie",
            "médicament",
            "maquillage",
            "the",
            " thé",
            "thé ",
            "crème",
            "creme",
            "cream",
            "yaourt",
            "yogourt",
            "زبادي",
        ),
        preferred_exact=("beurre", "زبدة", "produits laitiers", "منتجات ألبان"),
    ),
    FoodKeywordRule(
        triggers=("قشطة", "crème", "creme", "krim", "cream"),
        target_substrings=("crème", "creme", "lait", "laitier", "produit laitier", "dessert"),
        reject_if_pred_contains=("pharmacie", "maquillage", "sourcil", "beurre", "زبدة"),
        preferred_exact=("crème", "produits laitiers", "desserts"),
    ),
    # Jus / thé / eau avant lait & yaourt : évite qu’un faux positif « lait » dans le texte mange « عصير ».
    FoodKeywordRule(
        triggers=("عصير", "jus", "nectar"),
        target_substrings=("jus", "boisson", "nectar", "fruit"),
        reject_if_pred_contains=(
            "pharmacie",
            "the",
            "riz",
            "fromage",
            "produit laitier",
            "produits laitiers",
            "laitier",
        ),
        preferred_exact=("jus", "عصير"),
    ),
    FoodKeywordRule(
        triggers=("شاي", "thé", "tea ", "tea."),
        target_substrings=("thé", "tea", "boisson", "infusion"),
        reject_if_pred_contains=("pharmacie", "the", " eau"),
        preferred_exact=("thé", "شاي"),
    ),
    FoodKeywordRule(
        triggers=("ماء", " eau", "eau ", "water"),
        target_substrings=("eau", "boisson", "minéral"),
        reject_if_pred_contains=("pharmacie", "the", "thé"),
        preferred_exact=("eau", "l'eau", "مياه"),
    ),
    FoodKeywordRule(
        triggers=("حليب", "lait", "milk", "لبن"),
        target_substrings=("lait", "produit laitier", "laitier", "yaourt", "produits laitiers"),
        reject_if_pred_contains=("pharmacie", "parfum", "maquillage", "the", "jus", "عصير"),
        preferred_exact=("lait", "حليب", "produits laitiers", "yaourt", "منتجات ألبان"),
    ),
    FoodKeywordRule(
        triggers=("زبادي", "yaourt", "yogourt", "yogurt"),
        target_substrings=("yaourt", "yogour", "lait", "laitier", "produit laitier"),
        reject_if_pred_contains=("pharmacie", "maquillage", "jus", "عصير"),
        preferred_exact=("yaourt", "زبادي", "produits laitiers", "منتجات ألبان"),
    ),
    FoodKeywordRule(
        triggers=("فراولة", "fraise", "strawberry", "فانيل", "vanille", "vanilla", "طبيعي", "naturel"),
        target_substrings=("yaourt", "yogour", "lait", "laitier", "produit laitier"),
        reject_if_pred_contains=("mangue", "mango", "مانجو"),
    ),
    FoodKeywordRule(
        triggers=("جبن", "fromage", "froamge", "cheese"),
        # Ne pas mettre « lait » ici : « Lait » / « Produits laitiers » ne doivent pas bloquer la correction vers Fromage.
        target_substrings=("fromage", "جبن", "cheese", "frais"),
        reject_if_pred_contains=("pharmacie", "the", " thé", "jus", "عصير"),
        preferred_exact=("fromage", "جبن", "produits laitiers", "منتجات ألبان"),
    ),
    FoodKeywordRule(
        triggers=("أرز", "riz", "rice"),
        target_substrings=("riz", "céréale", "épicerie", "lait", "dessert", "sucré"),
        reject_if_pred_contains=("pharmacie",),
    ),
    FoodKeywordRule(
        triggers=("كريم", "dessert", "désert", "vanille", "caramel"),
        target_substrings=("dessert", "crème", "creme", "lait", "laitier", "produit laitier"),
        reject_if_pred_contains=("maquillage", "sourcil", "pharmacie"),
    ),
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _blob_has_trigger(blob: str, triggers: tuple[str, ...]) -> bool:
    b = blob
    bl = _norm(blob)
    for t in triggers:
        if t in b or t.lower() in bl:
            return True
    return False


def _category_matches_targets(
    name_fr: str,
    name_ar: str,
    targets: tuple[str, ...],
) -> bool:
    fr = _norm(name_fr)
    ar = (name_ar or "").lower()
    for t in targets:
        tl = t.lower()
        if tl in fr or (ar and tl in ar):
            return True
    return False


def _pred_matches_reject(pred_fr: str | None, pred_ar: str | None, reject: tuple[str, ...]) -> bool:
    p = _norm(f"{pred_fr or ''} {pred_ar or ''}")
    for r in reject:
        if r.lower().strip() in p:
            return True
    return False


def _category_exact_match(name_fr: str, name_ar: str, target: str) -> bool:
    t = _norm(target)
    return t == _norm(name_fr) or t == _norm(name_ar)


def resolve_keyword_category_id(
    blob: str,
    names_fr: dict[int, str],
    names_ar: dict[int, str],
    *,
    pred_name_fr: str | None = None,
    pred_name_ar: str | None = None,
    force_if_pred_bad: bool = False,
) -> int | None:
    """
    Retourne un category_id dont le libellé matche une règle déclenchée, si la prédiction actuelle
    est incohérente (ou si force_if_pred_bad et libellé invalide).
    """
    if not blob.strip():
        return None

    for rule in RULES:
        if not _blob_has_trigger(blob, rule.triggers):
            continue
        pred_bad_for_rule = _pred_matches_reject(pred_name_fr, pred_name_ar, rule.reject_if_pred_contains)
        pred_ok = bool(
            pred_name_fr
            and _category_matches_targets(pred_name_fr, pred_name_ar or "", rule.target_substrings)
        )
        if not force_if_pred_bad and pred_ok and not pred_bad_for_rule:
            continue
        best_id: int | None = None
        best_len = -1
        for pref in rule.preferred_exact:
            for cid, nfr in names_fr.items():
                nar = names_ar.get(cid, "") or ""
                if pred_bad_for_rule and _pred_matches_reject(nfr, nar, rule.reject_if_pred_contains):
                    continue
                if _category_exact_match(nfr, nar, pref):
                    return int(cid)
        for cid, nfr in names_fr.items():
            nar = names_ar.get(cid, "") or ""
            if pred_bad_for_rule and _pred_matches_reject(nfr, nar, rule.reject_if_pred_contains):
                continue
            if not _category_matches_targets(nfr, nar, rule.target_substrings):
                continue
            # préfère le libellé le plus spécifique (plus long)
            spec = len((nfr or "") + (nar or ""))
            if spec > best_len:
                best_len = spec
                best_id = int(cid)
        if best_id is not None:
            return best_id
    return None

