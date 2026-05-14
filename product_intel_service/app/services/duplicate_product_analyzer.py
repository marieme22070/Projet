"""
Règles métier pour paires « doublons » : normalisation, scores et décision
(fusionner / variantes légitimes / rejeter). Utilisé uniquement par duplicate_service.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

from app.config import settings

STOPWORDS_FR = frozenset(
    {
        "promo",
        "promotion",
        "nouveau",
        "nouvelle",
        "original",
        "pack",
        "offert",
        "offerte",
        "gratuit",
        "gratuite",
        "lot",
        "format",
        "vente",
        "special",
        "speciale",
        "new",
        "edition",
        "édition",
        "limited",
        "limitee",
    }
)

# g, kg, mg ; ml, l, cl, go (alias go/gb pour Go / litres ambigu — traité comme volume si collé à un nombre)
_UNIT_PATTERN = re.compile(
    r"(?i)(\d+(?:[.,]\d+)?)\s*(kg|g|mg|l|ml|cl|go|gb)\b"
)

_NOISE_CHARS = re.compile(r'[!?;:()[\]"\'`«»°]+')
_MULTI_SPACE = re.compile(r"\s+")


def strip_accents_ascii(s: str) -> str:
    nk = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nk if not unicodedata.combining(c))


def normalize_product_label(text: str) -> str:
    """
    Avant comparaison : minuscules sur l’ASCII latin, espaces, suppression ponctuation bruyante,
    accents normalisés (pliés), conservation des chiffres et unités.
    """
    if not text or not str(text).strip():
        return ""
    t = strip_accents_ascii(str(text).strip())
    # latin lower only where applicable — Arabic etc. conservé tel quel pour fuzz partiel
    chars: list[str] = []
    for ch in t:
        if "A" <= ch <= "Z":
            chars.append(ch.lower())
        else:
            chars.append(ch)
    t = "".join(chars)
    t = _NOISE_CHARS.sub(" ", t)
    t = re.sub(r"[,–—\-_/\\]+", " ", t)
    t = _MULTI_SPACE.sub(" ", t).strip()
    return t


def _tokenize_meaningful(norm: str) -> list[str]:
    parts = norm.split()
    out: list[str] = []
    for p in parts:
        pl = p.strip().lower()
        if len(pl) < 2:
            continue
        pl_ascii = strip_accents_ascii(pl)
        if pl_ascii in STOPWORDS_FR:
            continue
        out.append(pl)
    return out


def extract_quantity_signature(norm: str) -> tuple[tuple[float, str], ...]:
    """Quantités canoniques : masse en g, volume en ml."""
    sig: list[tuple[float, str]] = []
    for m in _UNIT_PATTERN.finditer(norm):
        raw_val = m.group(1).replace(",", ".")
        try:
            val = float(raw_val)
        except ValueError:
            continue
        u = m.group(2).lower()
        if u == "kg":
            sig.append((val * 1000.0, "g"))
        elif u == "g":
            sig.append((val, "g"))
        elif u == "mg":
            sig.append((val / 1000.0, "g"))
        elif u == "l":
            sig.append((val * 1000.0, "ml"))
        elif u == "ml":
            sig.append((val, "ml"))
        elif u == "cl":
            sig.append((val * 10.0, "ml"))
        elif u in ("go", "gb"):
            sig.append((val, u))
    return tuple(sig)


def quantities_conflict(sig_a: tuple[tuple[float, str], ...], sig_b: tuple[tuple[float, str], ...]) -> bool:
    """True si deux formats/poids/volumes clairement différents (interdit fusion)."""
    if not sig_a or not sig_b:
        return False
    # Compare premier bloc principal de même type (g ou ml)
    for qa, ua in sig_a:
        for qb, ub in sig_b:
            if ua != ub:
                continue
            if ua in ("g", "ml"):
                if qa <= 0 or qb <= 0:
                    continue
                rel = abs(qa - qb) / max(qa, qb)
                if rel > 0.03:
                    return True
            elif ua in ("go", "gb"):
                if abs(qa - qb) > 1e-6:
                    return True
    return False


def extract_brand(product: dict[str, Any] | None) -> str | None:
    if not product:
        return None
    for key in ("brand", "marque", "brand_name", "fabricant", "manufacturer"):
        v = product.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        return normalize_product_label(str(v))
    return None


def extract_category(product: dict[str, Any] | None) -> tuple[int | None, str | None]:
    if not product:
        return None, None
    cid = product.get("category_id") or product.get("cat_categorie_id") or product.get("category")
    id_out: int | None = None
    if cid is not None:
        try:
            id_out = int(cid)
        except (TypeError, ValueError):
            id_out = None
    label = (
        product.get("category_name")
        or product.get("category_name_fr")
        or product.get("name_fr")
        or product.get("categorie")
    )
    if isinstance(label, str) and label.strip():
        return id_out, normalize_product_label(label)
    return id_out, None


def build_display_name(product: dict[str, Any] | None, fallback: str) -> str:
    if product:
        for key in ("name", "name_fr", "title", "label"):
            v = product.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return fallback.strip()


@dataclass(frozen=True)
class ProductDupFeatures:
    norm_full: str
    norm_keywords: str
    quantities: tuple[tuple[float, str], ...]
    brand: str | None
    category_id: int | None
    category_label: str | None


def build_features(product: dict[str, Any] | None, fallback_name: str) -> ProductDupFeatures:
    raw = build_display_name(product, fallback_name)
    norm_full = normalize_product_label(raw)
    tokens = _tokenize_meaningful(norm_full)
    norm_keywords = " ".join(tokens)
    qty = extract_quantity_signature(norm_full)
    brand = extract_brand(product)
    cid, clabel = extract_category(product)
    return ProductDupFeatures(
        norm_full=norm_full,
        norm_keywords=norm_keywords,
        quantities=qty,
        brand=brand,
        category_id=cid,
        category_label=clabel,
    )


def _brand_compatible(a: str | None, b: str | None) -> bool:
    if not a and not b:
        return True
    if not a or not b:
        return True
    if a == b:
        return True
    r = fuzz.ratio(a, b)
    return r >= 82


def _name_similarity(na: str, nb: str) -> float:
    if not na or not nb:
        return 0.0
    return max(fuzz.token_sort_ratio(na, nb), fuzz.partial_ratio(na, nb)) / 100.0


def analyze_duplicate_pair(
    product_a: dict[str, Any] | None,
    product_b: dict[str, Any] | None,
    fallback_name_a: str,
    fallback_name_b: str,
    embedding_cosine: float,
) -> dict[str, Any]:
    """
    Retourne score affiné (0–1), décision (fusionner | variantes_legitimes | rejeter), raison détaillée.
    """
    fa = build_features(product_a, fallback_name_a)
    fb = build_features(product_b, fallback_name_b)

    name_sim = _name_similarity(fa.norm_keywords, fb.norm_keywords)
    if fa.norm_full and fb.norm_full:
        name_sim = max(name_sim, _name_similarity(fa.norm_full, fb.norm_full))

    cat_penalty = float(settings.duplicate_category_mismatch_penalty)
    cat_conflict = (
        fa.category_id is not None
        and fb.category_id is not None
        and fa.category_id != fb.category_id
    )

    brand_hard_conflict = (
        fa.brand
        and fb.brand
        and fuzz.ratio(fa.brand, fb.brand) < 72
        and name_sim < 0.72
    )

    qty_conflict_merge = quantities_conflict(fa.quantities, fb.quantities)

    # Score combiné
    brand_bonus = 0.15 if _brand_compatible(fa.brand, fb.brand) else -0.15
    refined = (
        0.32 * embedding_cosine
        + 0.48 * name_sim
        + brand_bonus
        + 0.05 * (1.0 if not qty_conflict_merge else 0.0)
    )
    refined = max(0.0, min(1.0, refined))
    if cat_conflict:
        refined *= cat_penalty

    reasons: list[str] = []

    # --- Rejet explicite ---
    if brand_hard_conflict:
        reasons.append(
            f"Marques différentes (« {fa.brand or '?'} » vs « {fb.brand or '?'} ») "
            "et libellés trop éloignés pour une fusion automatique."
        )
        return _result(refined, embedding_cosine, "rejeter", " ".join(reasons))

    if cat_conflict and name_sim < 0.62 and embedding_cosine < 0.96:
        reasons.append(
            f"Catégories différentes (ids {fa.category_id} vs {fb.category_id}) "
            "sans forte similarité textuelle ; considéré comme non comparable."
        )
        return _result(refined, embedding_cosine, "rejeter", " ".join(reasons))

    if name_sim < 0.38 and embedding_cosine < 0.82:
        reasons.append(
            "Libellés normalisés très différents et embedding modéré ; pas le même produit."
        )
        return _result(refined, embedding_cosine, "rejeter", " ".join(reasons))

    # Jamais fusionner si formats/poids/volumes incompatibles — peut être « variantes »
    if qty_conflict_merge:
        reasons.append(
            "Quantités ou formats unitaires différents (grammages / volumes distincts) — fusion exclue."
        )
        if _brand_compatible(fa.brand, fb.brand) and name_sim >= float(
            settings.duplicate_variant_name_min
        ):
            reasons.append(
                "Même ligne produit probable avec conditionnements différents → variantes légitimes."
            )
            return _result(refined, embedding_cosine, "variantes_legitimes", " ".join(reasons))
        reasons.append("Pas assez de proximité nominale ou marque pour proposer des variantes.")
        return _result(refined, embedding_cosine, "rejeter", " ".join(reasons))

    # --- Fusion ---
    merge_ok = (
        name_sim >= float(settings.duplicate_merge_name_min)
        and _brand_compatible(fa.brand, fb.brand)
        and (not cat_conflict or name_sim >= 0.88)
        and not qty_conflict_merge
    )
    if merge_ok:
        reasons.append(
            f"Très forte proximité après normalisation (similarité nom ≈ {name_sim:.0%}), "
            f"embedding cosinus ≈ {embedding_cosine:.0%} ; "
            "même format ou absence de conflit quantité ; fusion recommandée."
        )
        if fa.brand and fb.brand:
            reasons.append(f"Marque alignée ({fa.brand} / {fb.brand}).")
        return _result(refined, embedding_cosine, "fusionner", " ".join(reasons))

    # --- Variantes (sans conflit quantité déjà traité plus haut) ---
    variant_ok = _brand_compatible(fa.brand, fb.brand) and (
        float(settings.duplicate_variant_name_min)
        <= name_sim
        < float(settings.duplicate_merge_name_min)
    )

    if variant_ok:
        reasons.append(
            f"Lien produit probable mais pas identique (similarité nom ≈ {name_sim:.0%}) — "
            "tailles, parfums ou références différentes possibles."
        )
        return _result(refined, embedding_cosine, "variantes_legitimes", " ".join(reasons))

    reasons.append(
        f"Score combiné modéré (affiné ≈ {refined:.0%}) ; ne correspond pas aux critères stricts de fusion ni aux variantes."
    )
    return _result(refined, embedding_cosine, "rejeter", " ".join(reasons))


def _result(refined: float, embed: float, decision: str, reason: str) -> dict[str, Any]:
    return {
        "score": round(refined, 4),
        "embedding_score": round(embed, 4),
        "decision": decision,
        "reason": reason.strip(),
    }
