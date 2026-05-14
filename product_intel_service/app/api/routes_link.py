"""Liaison fournisseur -> produit global."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.core.exceptions import ArtifactMissingError
from app.core.logging import get_logger
from app.schemas.link import LinkRequest, LinkResponse, LinkThresholds, MatchCandidate
from app.services.decision_thresholds import decide_link_dynamic
from app.services.feature_builder import classify_request_dict_from_provider_product
from app.services.linker_service import LinkDecision
from app.services.memory_service import link_lookup_key_from_provider

router = APIRouter(tags=["link"])
logger = get_logger(__name__)


def _link_from_memory(
    req: LinkRequest, request: Request, *, exclude_article_id: int | None
) -> LinkResponse | None:
    fb = request.app.state.feedback
    prov = req.provider_product.model_dump()
    hit = fb.lookup_link(prov)
    if hit is None:
        logger.info("link memory miss → pipeline ML")
        return None
    if exclude_article_id is not None and int(hit.parent_id) == int(exclude_article_id):
        logger.info("link memory skip excluded parent_id=%s", hit.parent_id)
        return None

    catalog = request.app.state.catalog_repo
    p = catalog.get_product(hit.parent_id)
    if not p:
        logger.warning("link memory hit parent_id=%s introuvable catalogue → pipeline ML", hit.parent_id)
        return None

    score = float(max(settings.link_auto_threshold + 1e-3, min(0.995, hit.memory_score / 100.0)))
    ldr = decide_link_dynamic(score, max(0.0, score - 1e-6), has_second_candidate=False)
    best = MatchCandidate(
        product_id=int(hit.parent_id),
        score=score,
        name=p.get("name") or p.get("name_fr"),
        category_id=int(p["category_id"]) if p.get("category_id") is not None else None,
        subcategory_id=int(p["subcategory_id"]) if p.get("subcategory_id") is not None else None,
        embedding_score=None,
        lexical_score=None,
        rerank_final_score=None,
    )
    logger.info(
        "link memory hit type=%s parent_id=%s score=%s decision=%s reason=%s",
        hit.match_type,
        hit.parent_id,
        hit.memory_score,
        ldr.decision,
        ldr.reason,
    )
    return LinkResponse(
        decision=ldr.decision,
        best_match=best,
        candidates=[best],
        thresholds=LinkThresholds(
            auto_link=settings.link_auto_threshold,
            audit=settings.link_audit_threshold,
            effective_auto_link=ldr.effective_auto_threshold,
            effective_audit=ldr.effective_audit_threshold,
        ),
        decision_reason=ldr.reason,
        link_top1_top2_gap=ldr.gap,
        source="memory",
        memory_score=hit.memory_score,
        memory_match_type=hit.match_type,
        auto_trained=bool(getattr(request.app.state, "auto_trained_recent", False)),
    )


def _apply_exclude_article(decision: LinkDecision, exclude_id: int | None) -> LinkDecision:
    if exclude_id is None:
        return decision
    ex = int(exclude_id)
    cands = [c for c in decision.candidates if int(c["product_id"]) != ex]
    if not cands:
        return LinkDecision(
            decision="draft",
            best_match=None,
            candidates=[],
            decision_reason="excluded_all_candidates",
            top1_top2_gap=None,
            effective_auto_threshold=decision.effective_auto_threshold,
            effective_audit_threshold=decision.effective_audit_threshold,
        )
    best = cands[0]
    t1 = float(best["score"])
    t2 = float(cands[1]["score"]) if len(cands) > 1 else None
    dyn = decide_link_dynamic(t1, t2, has_second_candidate=len(cands) >= 2)
    return LinkDecision(
        decision=dyn.decision,
        best_match=best,
        candidates=cands,
        decision_reason=dyn.reason,
        top1_top2_gap=dyn.gap,
        effective_auto_threshold=dyn.effective_auto_threshold,
        effective_audit_threshold=dyn.effective_audit_threshold,
    )


def _link_trace_payload(req: LinkRequest, pred_cat: int | None, cat_conf: float | None, decision, best) -> dict[str, Any]:
    return {
        "input": (req.provider_product.name or req.provider_product.name_fr or "")[:500],
        "pred_category": pred_cat,
        "confidence": cat_conf,
        "link_score": float(best.score) if best else None,
        "decision": decision.decision,
        "best_product_id": best.product_id if best else None,
        "source": "model",
    }


def _run_link(
    req: LinkRequest,
    request: Request,
    *,
    persist_draft: bool,
    exclude_article_id: int | None,
) -> LinkResponse:
    mem_resp = _link_from_memory(req, request, exclude_article_id=exclude_article_id)
    if mem_resp is not None:
        trace = {
            "input": (req.provider_product.name or req.provider_product.name_fr or "")[:500],
            "source": "memory",
            "memory_score": mem_resp.memory_score,
            "decision": mem_resp.decision,
            "best_product_id": mem_resp.best_match.product_id if mem_resp.best_match else None,
        }
        logger.info("LINK_TRACE %s", json.dumps(trace, ensure_ascii=False))
        print({"event": "LINK_TRACE", **trace})
        return mem_resp

    linker = request.app.state.linker
    clf = request.app.state.classifier
    prov = req.provider_product.model_dump()
    pred_cat: int | None = None
    cat_conf: float | None = None
    try:
        c_raw = clf.predict(
            classify_request_dict_from_provider_product(prov),
            predict_subcategory=False,
        )
        pred_cat = c_raw.get("predicted_category_id")
        cat_conf = float(c_raw.get("category_confidence") or 0.0)
    except ArtifactMissingError:
        logger.warning("Classifieur absent : trace link sans pred_category.")
    except Exception as e:  # pragma: no cover
        logger.warning("Classifieur indisponible pour trace link: %s", e)

    raw_decision = linker.link(prov, top_k=req.top_k)
    decision = _apply_exclude_article(raw_decision, exclude_article_id)
    candidates = [MatchCandidate(**c) for c in decision.candidates]
    best = MatchCandidate(**decision.best_match) if decision.best_match else None
    trace = _link_trace_payload(req, pred_cat, cat_conf, decision, best)
    logger.info("LINK_TRACE %s", json.dumps(trace, ensure_ascii=False))
    print({"event": "LINK_TRACE", **trace})
    if persist_draft and decision.decision == "draft" and settings.enable_drafts:
        try:
            draft_cat = int(pred_cat) if pred_cat is not None else (best.category_id if best else None)
            draft_conf = (
                float(cat_conf)
                if pred_cat is not None and cat_conf is not None
                else float(best.score if best else 0.0)
            )
            request.app.state.draft_service.create_or_update_pending(
                name=str(req.provider_product.name or req.provider_product.name_fr or ""),
                suggested_category=draft_cat,
                confidence=draft_conf,
                normalized_text=link_lookup_key_from_provider(prov),
            )
            logger.info("draft created from /link")
        except Exception:
            logger.exception("draft creation failed")
    return LinkResponse(
        decision=decision.decision,
        best_match=best,
        candidates=candidates,
        thresholds=LinkThresholds(
            auto_link=settings.link_auto_threshold,
            audit=settings.link_audit_threshold,
            effective_auto_link=decision.effective_auto_threshold,
            effective_audit=decision.effective_audit_threshold,
        ),
        decision_reason=decision.decision_reason,
        link_top1_top2_gap=decision.top1_top2_gap,
        source="model",
        memory_score=None,
        memory_match_type=None,
        auto_trained=bool(getattr(request.app.state, "auto_trained_recent", False)),
    )


@router.post("/link", response_model=LinkResponse)
def link(req: LinkRequest, request: Request) -> LinkResponse:
    return _run_link(req, request, persist_draft=True, exclude_article_id=None)


class DecideLinkBody(BaseModel):
    """Corps Laravel / clients : `text` + champs optionnels alignés sur ProviderProductInput."""

    text: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    exclude_article_id: int | None = None
    threshold_auto: float | None = Field(default=None, ge=0.0, le=1.0)
    threshold_audit: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str | None = None
    name_fr: str | None = None
    description_fr: str | None = None
    pack_name: str | None = None
    selling_price: float | None = None
    supplier_name: str | None = None
    supplier_code: str | None = None

    def as_link_request(self) -> LinkRequest:
        d: dict[str, Any] = {"name": self.text.strip(), "top_k": self.top_k}
        for k in (
            "description",
            "name_fr",
            "description_fr",
            "pack_name",
            "selling_price",
            "supplier_name",
            "supplier_code",
        ):
            v = getattr(self, k)
            if v is not None and v != "":
                d[k] = v
        return LinkRequest.model_validate(d)


@router.post("/decide-link", response_model=LinkResponse)
def decide_link_route(body: DecideLinkBody, request: Request) -> LinkResponse:
    """
    Même pipeline que POST /link mais sans persistance de brouillon (fichier local ou autre).
    Optionnel : exclude_article_id pour ignorer un produit catalogue (ex. soi-même).
    """
    req = body.as_link_request()
    return _run_link(req, request, persist_draft=False, exclude_article_id=body.exclude_article_id)
