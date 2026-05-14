"""
Liaison intelligente : similarité cosinus + re-ranking métier + décision auto_link / audit / draft.

L’index FAISS / vecteurs porte uniquement des **fiches produit** du catalogue (appariement), pas la
taxonomie des catégories. Les libellés de catégorie en sortie liaison proviennent des métadonnées
catalogue (`category_id`), jamais du nom produit seul comme « classe » officielle.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from app.config import settings
from app.core.logging import get_logger
from app.services.decision_thresholds import decide_link_dynamic
from app.services.feature_builder import build_normalized_text, build_text_for_embedding
from app.services.text_normalizer import normalize_brand_token
from app.services.vector_search_service import VectorSearchService

logger = get_logger(__name__)


@dataclass
class LinkDecision:
    decision: str
    best_match: dict[str, Any] | None
    candidates: list[dict[str, Any]]
    decision_reason: str | None = None
    top1_top2_gap: float | None = None
    effective_auto_threshold: float | None = None
    effective_audit_threshold: float | None = None


def _final_rerank_scores(embedding_raw: float, lexical: float, hybrid: float) -> float:
    """Fusion explicite embedding + lexical + score métier (hybrid inclut déjà le métier)."""
    return float(0.38 * embedding_raw + 0.27 * lexical + 0.35 * hybrid)


def decide_link(score: float) -> str:
    """Compat tests / scripts : seuils fixes historiques."""
    from app.services.decision_thresholds import legacy_decide_link

    return legacy_decide_link(score)


def _extract_storage_tokens(text: str) -> set[str]:
    t = text.lower()
    found = set(re.findall(r"\b(\d+)\s*(go|gb|tb|mb)\b", t))
    found |= set(re.findall(r"\b(\d+)(go|gb|tb|mb)\b", t))
    return {f"{a}{b}" for a, b in found}


def _has_word(w: str, s: str) -> bool:
    return re.search(rf"\b{re.escape(w)}\b", s, flags=re.I) is not None


def _pro_simple_type_mismatch(a: str, b: str) -> bool:
    """True si l'un est clairement « pro » et l'autre « simple » (sans ambiguïté max/mini)."""
    a_pro = _has_word("pro", a) and not re.search(r"(?i)pro\s*max", a)
    b_pro = _has_word("pro", b) and not re.search(r"(?i)pro\s*max", b)
    a_simple = _has_word("simple", a)
    b_simple = _has_word("simple", b)
    return (a_pro and b_simple) or (b_pro and a_simple)


def _variant_penalty(a: str, b: str) -> float:
    """
    Malus si variantes contradictoires (homme vs femme, max vs mini, etc.).
    Le couple pro/simple est géré séparément dans rerank_score (-0,05).
    """
    pen = 0.0
    pairs = [("homme", "femme"), ("max", "mini")]
    for x, y in pairs:
        if _has_word(x, a) and _has_word(y, b):
            pen += 0.04
        if _has_word(y, a) and _has_word(x, b):
            pen += 0.04
    # volumes très différents
    nums_a = [int(x) for x in re.findall(r"\b(\d+)\s*ml\b", a.lower())]
    nums_b = [int(x) for x in re.findall(r"\b(\d+)\s*ml\b", b.lower())]
    if nums_a and nums_b and abs(nums_a[0] - nums_b[0]) >= 40:
        pen += 0.05
    return pen


def rerank_score(
    provider_text: str,
    catalog_text: str,
    base_cosine: float,
    provider_cat: int | None = None,
    catalog_cat: int | None = None,
) -> float:
    """
    Score final après re-ranking.
    base_cosine : similarité cosinus embeddings (vecteurs normalisés).
    Ajustements (poids renforcés) :
      +0.05 marque identique (canonical)
      +0.05 capacité stockage identique (128go, 256go, ...)
      -0.05 si type différent (pro vs simple)
      - autres malus (variantes, ml très différents, …)
      -0.10 si catégories connues et différentes (quand fournies)
    """
    score = float(base_cosine)
    pb = normalize_brand_token(provider_text)
    cb = normalize_brand_token(catalog_text)
    if pb and cb and pb == cb:
        score += 0.05
    sa = _extract_storage_tokens(provider_text)
    sb = _extract_storage_tokens(catalog_text)
    if sa and sb and sa & sb:
        score += 0.05
    if _pro_simple_type_mismatch(provider_text, catalog_text):
        score -= 0.05
    score -= _variant_penalty(provider_text, catalog_text)
    if provider_cat is not None and catalog_cat is not None and provider_cat != catalog_cat:
        score -= 0.10
    return float(max(0.0, min(1.0, score)))


def hybrid_match_score(
    provider_text: str,
    catalog_text: str,
    base_cosine: float,
    *,
    provider_cat: int | None = None,
    catalog_cat: int | None = None,
    provider_supplier_code: str | None = None,
    catalog_supplier_code: str | None = None,
    provider_price: float | None = None,
    catalog_price: float | None = None,
) -> float:
    """
    Score hybride: embeddings + règles métier + proximité lexicale et prix.
    """
    score = rerank_score(
        provider_text,
        catalog_text,
        base_cosine=base_cosine,
        provider_cat=provider_cat,
        catalog_cat=catalog_cat,
    )
    # Signal lexical token_set_ratio (robuste aux permutations / bruit léger).
    lexical = fuzz.token_set_ratio(provider_text, catalog_text) / 100.0
    if lexical >= 0.95:
        score += 0.04
    elif lexical >= 0.85:
        score += 0.02
    elif lexical < 0.55:
        score -= 0.03

    # Bonus code fournisseur identique (si partagé entre flux).
    if provider_supplier_code and catalog_supplier_code and provider_supplier_code == catalog_supplier_code:
        score += 0.03

    # Prix proche => léger bonus, prix éloigné => léger malus.
    if provider_price and catalog_price and provider_price > 0 and catalog_price > 0:
        ratio = abs(provider_price - catalog_price) / max(provider_price, catalog_price)
        if ratio <= 0.10:
            score += 0.02
        elif ratio >= 0.60:
            score -= 0.03
    return float(max(0.0, min(1.0, score)))


class LinkerService:
    def __init__(self, catalog_repo: Any, embedding_service: Any) -> None:
        self.catalog_repo = catalog_repo
        self.embedding_service = embedding_service
        self.vector_search = VectorSearchService()
        self._vector_ready = False

    def _ensure_vector_index(self) -> None:
        if self._vector_ready:
            return
        ids, vectors = self.catalog_repo.get_all_vectors()
        self.vector_search.build_index(vectors, ids)
        self._vector_ready = True

    def _lexical_fallback(self, provider: dict[str, Any], top_k: int) -> LinkDecision:
        query = build_normalized_text(provider)
        rows: list[dict[str, Any]] = []
        for p in self.catalog_repo._products:  # fallback volontaire simple pour robustesse
            name = str(p.get("name") or p.get("name_fr") or "")
            if not name:
                continue
            emb = float(fuzz.token_set_ratio(query, build_normalized_text(p)) / 100.0)
            lexical = emb
            hybrid = emb
            final = _final_rerank_scores(emb, lexical, hybrid)
            rows.append(
                {
                    "product_id": int(p.get("product_id")),
                    "score": final,
                    "embedding_score": emb,
                    "lexical_score": lexical,
                    "rerank_final_score": final,
                    "name": name,
                    "category_id": int(p["category_id"]) if p.get("category_id") is not None else None,
                    "subcategory_id": int(p["subcategory_id"]) if p.get("subcategory_id") is not None else None,
                }
            )
        rows.sort(key=lambda x: x["score"], reverse=True)
        candidates = rows[: max(1, top_k)]
        best = candidates[0] if candidates else None
        t1 = float(best["score"]) if best else 0.0
        t2 = float(candidates[1]["score"]) if len(candidates) > 1 else None
        dyn = decide_link_dynamic(t1, t2, has_second_candidate=len(candidates) >= 2)
        logger.info(
            "event=embeddings_fallback_used decision=%s reason=%s (lexical-only)",
            dyn.decision,
            dyn.reason,
        )
        return LinkDecision(
            decision=dyn.decision,
            best_match=best,
            candidates=candidates,
            decision_reason=dyn.reason,
            top1_top2_gap=dyn.gap,
            effective_auto_threshold=dyn.effective_auto_threshold,
            effective_audit_threshold=dyn.effective_audit_threshold,
        )

    def link(self, provider: dict[str, Any], top_k: int) -> LinkDecision:
        self.catalog_repo.ensure_embeddings()
        text_embed = build_text_for_embedding(provider)
        text_norm = build_normalized_text(provider)
        if not settings.enable_embeddings:
            return self._lexical_fallback(provider, top_k)
        try:
            q = self.embedding_service.encode_text(text_embed, normalize=True)
            self._ensure_vector_index()
            raw_hits = self.vector_search.search_similar(q, top_k=top_k * 3)
            logger.info("vector search used hits=%s", len(raw_hits))
            base_rows: list[dict[str, Any]] = []
            for hit in raw_hits:
                prod = self.catalog_repo.get_product(int(hit["product_id"])) or {}
                base_rows.append(
                    {
                        "product_id": int(hit["product_id"]),
                        "score": float(hit["score"]),
                        "name": prod.get("name") or prod.get("name_fr"),
                        "category_id": prod.get("category_id"),
                        "subcategory_id": prod.get("subcategory_id"),
                        "selling_price": prod.get("selling_price"),
                        "supplier_code": prod.get("supplier_code"),
                        "embedding_text": build_text_for_embedding(prod),
                    }
                )
        except Exception:
            logger.exception("vector search failure, fallback lexical")
            return self._lexical_fallback(provider, top_k)

        # Re-rank : signaux métier + lexical + embedding brut
        enriched: list[dict[str, Any]] = []
        for row in base_rows:
            cat = row.get("category_id")
            ctext = str(row.get("embedding_text") or row.get("name") or "")
            emb_raw = float(row["score"])
            lexical = float(fuzz.token_set_ratio(text_norm, build_normalized_text({"name": ctext})) / 100.0)
            hybrid = hybrid_match_score(
                text_norm,
                ctext,
                emb_raw,
                provider_cat=provider.get("category_id"),
                catalog_cat=int(cat) if cat is not None else None,
                provider_supplier_code=(str(provider.get("supplier_code")) if provider.get("supplier_code") else None),
                catalog_supplier_code=(str(row.get("supplier_code")) if row.get("supplier_code") else None),
                provider_price=float(provider.get("selling_price")) if provider.get("selling_price") else None,
                catalog_price=float(row.get("selling_price")) if row.get("selling_price") else None,
            )
            final = _final_rerank_scores(emb_raw, lexical, hybrid)
            enriched.append(
                {
                    "product_id": int(row["product_id"]),
                    "score": final,
                    "embedding_score": emb_raw,
                    "lexical_score": lexical,
                    "rerank_final_score": final,
                    "name": row.get("name"),
                    "category_id": int(cat) if cat is not None else None,
                    "subcategory_id": int(row["subcategory_id"]) if row.get("subcategory_id") is not None else None,
                }
            )
        enriched.sort(key=lambda r: r["score"], reverse=True)
        candidates = enriched[:top_k]
        best = candidates[0] if candidates else None
        t1 = float(best["score"]) if best else 0.0
        t2 = float(candidates[1]["score"]) if len(candidates) > 1 else None
        dyn = decide_link_dynamic(t1, t2, has_second_candidate=len(candidates) >= 2)
        logger.info(
            "Liaison: decision=%s reason=%s best_score=%.4f gap=%.4f product_id=%s",
            dyn.decision,
            dyn.reason,
            t1,
            dyn.gap,
            best["product_id"] if best else None,
        )
        return LinkDecision(
            decision=dyn.decision,
            best_match=best,
            candidates=candidates,
            decision_reason=dyn.reason,
            top1_top2_gap=dyn.gap,
            effective_auto_threshold=dyn.effective_auto_threshold,
            effective_audit_threshold=dyn.effective_audit_threshold,
        )
