"""
Garde-fous sur les libellés de catégorie (mémoire + modèle) et corrections typographiques courantes.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Libellés ou mots-outils qui ne doivent jamais être une « catégorie » seule
BAD_CATEGORY_LABELS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "et",
        "ou",
        "of",
        "in",
        "for",
        "to",
        "and",
        "or",
        # Marques / noms produits souvent confondus avec des catégories (fuite Excel / voisins)
        "الصفا",
        "الصفاء",
        "safa",
        "doliprane",
        "شعلان",
        "al chaalan",
        "chaalan",
    }
)

BAD_CATEGORY_LABELS_NORMALIZED: frozenset[str] = frozenset(
    unicodedata.normalize("NFKC", b).strip().lower().replace("\u0640", "")
    for b in BAD_CATEGORY_LABELS
)

# Corrections d’affichage / normalisation (clé = minuscules sans accent pour match simple)
TYPO_CANONICAL: dict[str, str] = {
    "froamge": "fromage",
    "fromages": "fromage",
    "pharmacie": "pharmacie",  # gardé tel quel si légitime ; utilisé pour détection conflit
}


def normalize_for_taxonomy_policy(s: str | None) -> str:
    """NFKC + suppression tatweel ; utile pour comparer libellés Excel / prédictions."""
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", str(s)).strip().replace("\u0640", "").strip()
    return t


def fix_category_display(name: str | None) -> str:
    if not name:
        return ""
    s = str(name).strip()
    low = s.lower()
    for bad, good in TYPO_CANONICAL.items():
        if low == bad:
            return good[:1].upper() + good[1:] if good else s
    return s


def fr_label_garbage(name_fr: str | None) -> bool:
    """True si le libellé FR seul est manifestement inutilisable (article, vide, etc.)."""
    s = fix_category_display(name_fr).strip().lower()
    s2 = normalize_for_taxonomy_policy(name_fr).lower()
    if s in BAD_CATEGORY_LABELS or s2 in BAD_CATEGORY_LABELS_NORMALIZED:
        return True
    if len(s) <= 1:
        return True
    return False


def is_bad_category_label(name_fr: str | None, name_ar: str | None = None) -> bool:
    fr = normalize_for_taxonomy_policy(name_fr).lower()
    ar = normalize_for_taxonomy_policy(name_ar)
    if fr in BAD_CATEGORY_LABELS_NORMALIZED or fr in BAD_CATEGORY_LABELS:
        return True
    ar_low = ar.lower()
    if ar and (ar in BAD_CATEGORY_LABELS or ar_low in BAD_CATEGORY_LABELS_NORMALIZED):
        return True
    if len(fr) <= 1:
        # Libellé arabophone seul (FR vide) : valide si l’AR est assez long
        return len(ar) < 2
    return False


def strip_bad_label_components(name_fr: str | None, name_ar: str | None) -> tuple[str, str | None]:
    """
    Retire tout composant qui est une marque / mot-outil, pour n’exposer que des libellés taxonomie sains.
    Ex. FR « Jus » + AR « الصفا » → (« Jus », None).
    """
    fr = fix_category_display(name_fr) or ""
    ar = (name_ar or "").strip() or None
    if fr and is_bad_category_label(fr, None):
        fr = ""
    if ar is not None and is_bad_category_label(None, ar):
        ar = None
    return fr, ar


def taxonomy_display_usable(name_fr: str | None, name_ar: str | None) -> bool:
    """True si au moins un libellé FR ou AR reste exploitable après filtrage marques / garbage."""
    fr, ar = strip_bad_label_components(name_fr, name_ar)
    if fr and len(fr.strip()) >= 2:
        return True
    if ar and len(ar.strip()) >= 2:
        return True
    return False


def coalesce_category_display(name_fr: str | None, name_ar: str | None) -> tuple[str, str | None]:
    """
    Si le FR est invalide mais l’AR est sain, réutilise l’AR pour le champ « nom » (évite « the », etc.).
    Les composantes rejetées (marques en catégorie, etc.) sont retirées avant coalescence.
    """
    fr, ar = strip_bad_label_components(name_fr, name_ar)
    if ar and not is_bad_category_label(ar, None) and fr_label_garbage(fr):
        return ar, ar
    return fr, ar


def is_bad_memory_row(row: dict[str, Any]) -> bool:
    """Entrée mémoire dont le libellé stocké est manifestement invalide."""
    cn = str(row.get("category_name") or "").strip().lower()
    if cn and cn in BAD_CATEGORY_LABELS:
        return True
    return False


def category_label_matches_product_title_exact(
    cat_fr: str | None,
    cat_ar: str | None,
    body: dict[str, Any],
) -> bool:
    """
    True si un libellé « catégorie » est en réalité le titre produit (fuite Excel / mauvaise colonne).
    Détection conservative : égalité normalisée avec name / name_fr / name_ar.
    """
    fr, ar = strip_bad_label_components(cat_fr, cat_ar)
    labels = [normalize_for_taxonomy_policy(x) for x in (fr, ar) if normalize_for_taxonomy_policy(x)]
    if not labels:
        return False
    for key in ("name", "name_fr", "name_ar"):
        raw = body.get(key)
        if not raw:
            continue
        t = normalize_for_taxonomy_policy(str(raw))
        if len(t) < 2:
            continue
        for lbl in labels:
            if len(lbl) >= 2 and lbl == t:
                return True
    return False


def combined_classify_blob(body: dict[str, Any]) -> str:
    """Texte brut pour règles mots-clés (nom + description FR/AR)."""
    parts = [
        str(body.get("name") or ""),
        str(body.get("name_fr") or ""),
        str(body.get("name_ar") or ""),
        str(body.get("description") or ""),
        str(body.get("description_fr") or ""),
        str(body.get("description_ar") or ""),
    ]
    return " ".join(p for p in parts if p).strip()


def token_sort_ratio_simple(a: str, b: str) -> float:
    """Score 0–1 grossier entre deux chaînes (tokens triés) pour éviter fuzzy abusif sur l’arabe."""
    if not a or not b:
        return 0.0
    ta = sorted(re.findall(r"[\w\u0600-\u06FF]+", a.lower()))
    tb = sorted(re.findall(r"[\w\u0600-\u06FF]+", b.lower()))
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    union = len(sa | sb) or 1
    return inter / union
