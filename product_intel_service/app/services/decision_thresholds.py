"""
Seuils dynamiques centralisés pour /classify et /link.

Les statuts et raisons sont des chaînes stables pour logs et clients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

ClassifyStatus = Literal["confident", "ambiguous", "uncertain"]
ClassifyReason = Literal["high_confidence", "ambiguous_gap", "low_score", "medium_confidence"]
LinkDecisionStr = Literal["auto_link", "audit", "draft"]
LinkReason = Literal["high_confidence", "ambiguous_gap", "low_score"]


def _top1_top2_gap(sorted_scores: list[float]) -> tuple[float, float, float]:
    """Retourne (top1, top2, gap). Si une seule valeur, top2=0 et gap=top1."""
    if not sorted_scores:
        return 0.0, 0.0, 0.0
    top1 = float(sorted_scores[0])
    top2 = float(sorted_scores[1]) if len(sorted_scores) > 1 else 0.0
    return top1, top2, max(0.0, top1 - top2)


def classify_confidence_status(
    top1: float,
    gap: float,
    *,
    high: float | None = None,
    low: float | None = None,
    min_gap: float | None = None,
) -> tuple[ClassifyStatus, ClassifyReason, float]:
    """
    Décision confiance pour une tête (catégorie ou sous-catégorie).

    - confident : top1 >= high et écart top1-top2 >= min_gap
    - uncertain : top1 < low
    - ambiguous : sinon
    """
    h = float(high if high is not None else settings.classify_high_confidence_threshold)
    lo = float(low if low is not None else settings.classify_low_confidence_threshold)
    mg = float(min_gap if min_gap is not None else settings.classify_min_top1_top2_gap)

    if top1 >= h and gap >= mg:
        return "confident", "high_confidence", gap
    if top1 < lo:
        return "uncertain", "low_score", gap
    if gap < mg:
        return "ambiguous", "ambiguous_gap", gap
    return "ambiguous", "medium_confidence", gap


def classify_aggregate_status(
    cat_status: ClassifyStatus,
    cat_reason: ClassifyReason,
    sub_status: ClassifyStatus | None,
    sub_reason: ClassifyReason | None,
    predict_subcategory: bool,
) -> tuple[ClassifyStatus, ClassifyReason]:
    """Statut global : niveau le plus prudent ; la raison vient de la tête la moins confiante."""
    order: dict[ClassifyStatus, int] = {"confident": 0, "ambiguous": 1, "uncertain": 2}
    pairs: list[tuple[ClassifyStatus, ClassifyReason]] = [(cat_status, cat_reason)]
    if predict_subcategory and sub_status is not None and sub_reason is not None:
        pairs.append((sub_status, sub_reason))
    worst_pair = max(pairs, key=lambda p: order[p[0]])
    return worst_pair


@dataclass(frozen=True)
class LinkDynamicResult:
    decision: LinkDecisionStr
    reason: LinkReason
    top1_score: float
    top2_score: float
    gap: float
    effective_auto_threshold: float
    effective_audit_threshold: float


def decide_link_dynamic(
    top1_score: float,
    top2_score: float | None,
    *,
    has_second_candidate: bool = True,
    auto_base: float | None = None,
    audit_base: float | None = None,
    min_gap: float | None = None,
) -> LinkDynamicResult:
    """
    Décision liaison : score du meilleur candidat après rerank, écart vs 2e.

    Règles :
    - draft + low_score si top1 < audit_base
    - audit + ambiguous_gap si au moins 2 candidats et écart insuffisant
    - auto_link + high_confidence si top1 >= auto_base et (gap >= min_gap ou un seul candidat)
    - audit + low_score si score entre audit et auto avec gap suffisant (2+ candidats)
    """
    auto_b = float(auto_base if auto_base is not None else settings.link_auto_threshold_base)
    audit_b = float(audit_base if audit_base is not None else settings.link_audit_threshold_base)
    mg = float(min_gap if min_gap is not None else settings.link_min_top1_top2_gap)

    t2 = float(top2_score) if top2_score is not None else 0.0
    gap = max(0.0, float(top1_score) - t2)

    if float(top1_score) < audit_b:
        res = LinkDynamicResult(
            decision="draft",
            reason="low_score",
            top1_score=float(top1_score),
            top2_score=t2,
            gap=gap,
            effective_auto_threshold=auto_b,
            effective_audit_threshold=audit_b,
        )
        logger.info(
            "link_decision decision=%s reason=%s top1=%.4f top2=%.4f gap=%.4f",
            res.decision,
            res.reason,
            res.top1_score,
            res.top2_score,
            res.gap,
        )
        return res

    if has_second_candidate and gap < mg:
        res = LinkDynamicResult(
            decision="audit",
            reason="ambiguous_gap",
            top1_score=float(top1_score),
            top2_score=t2,
            gap=gap,
            effective_auto_threshold=auto_b,
            effective_audit_threshold=audit_b,
        )
        logger.info(
            "link_decision decision=%s reason=%s top1=%.4f top2=%.4f gap=%.4f",
            res.decision,
            res.reason,
            res.top1_score,
            res.top2_score,
            res.gap,
        )
        return res

    if float(top1_score) >= auto_b:
        res = LinkDynamicResult(
            decision="auto_link",
            reason="high_confidence",
            top1_score=float(top1_score),
            top2_score=t2,
            gap=gap,
            effective_auto_threshold=auto_b,
            effective_audit_threshold=audit_b,
        )
        logger.info(
            "link_decision decision=%s reason=%s top1=%.4f top2=%.4f gap=%.4f",
            res.decision,
            res.reason,
            res.top1_score,
            res.top2_score,
            res.gap,
        )
        return res

    res = LinkDynamicResult(
        decision="audit",
        reason="low_score",
        top1_score=float(top1_score),
        top2_score=t2,
        gap=gap,
        effective_auto_threshold=auto_b,
        effective_audit_threshold=audit_b,
    )
    logger.info(
        "link_decision decision=%s reason=%s top1=%.4f top2=%.4f gap=%.4f",
        res.decision,
        res.reason,
        res.top1_score,
        res.top2_score,
        res.gap,
    )
    return res


def legacy_decide_link(score: float) -> str:
    """Compatibilité seuils fixes (mémoire / tests)."""
    if score >= settings.link_auto_threshold:
        return "auto_link"
    if score >= settings.link_audit_threshold:
        return "audit"
    return "draft"
