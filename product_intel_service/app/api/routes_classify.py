"""Classification catégorie / sous-catégorie."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request

from app.config import settings
from app.core.logging import get_logger
from app.schemas.classify import (
    CategoryCandidate,
    ClassifyRequest,
    ClassifyResponse,
    SubcategoryCandidate,
)
from app.services.classification_food_keywords import resolve_keyword_category_id
from app.services.classification_sanity import (
    coalesce_category_display,
    combined_classify_blob,
    fix_category_display,
    is_bad_category_label,
    taxonomy_display_usable,
)
from app.services.completeness_service import compute_score
from app.services.decision_thresholds import (
    classify_aggregate_status,
    classify_confidence_status,
)
from app.services.taxonomy_parent_service import infer_parent_category

router = APIRouter(tags=["classify"])
logger = get_logger(__name__)


def _dynamic_classify_extras(raw: dict[str, object], predict_subcategory: bool) -> dict[str, object]:
    """Champs optionnels seuils dynamiques (None si désactivé)."""
    if not settings.enable_dynamic_thresholds:
        return {
            "confidence_status": None,
            "confidence_reason": None,
            "top1_top2_gap": None,
            "category_confidence_status": None,
            "category_confidence_reason": None,
            "subcategory_confidence_status": None,
            "subcategory_confidence_reason": None,
            "subcategory_top1_top2_gap": None,
        }
    cat_gap = float(raw.get("category_top1_top2_gap") or 0.0)
    cat_c = float(raw.get("category_confidence") or 0.0)
    cst, crs, _ = classify_confidence_status(cat_c, cat_gap)
    sst: str | None = None
    srs: str | None = None
    sgap_val: float | None = None
    if predict_subcategory and raw.get("subcategory_top1_top2_gap") is not None:
        sgap_val = float(raw["subcategory_top1_top2_gap"])
        sc = float(raw.get("subcategory_confidence") or 0.0)
        sst, srs, _ = classify_confidence_status(sc, sgap_val)
    gst, gsr = classify_aggregate_status(cst, crs, sst, srs, predict_subcategory)
    logger.info(
        "classify_dynamic status=%s reason=%s cat_status=%s sub_status=%s gap_cat=%.4f",
        gst,
        gsr,
        cst,
        sst,
        cat_gap,
    )
    return {
        "confidence_status": gst,
        "confidence_reason": gsr,
        "top1_top2_gap": cat_gap,
        "category_confidence_status": cst,
        "category_confidence_reason": crs,
        "subcategory_confidence_status": sst,
        "subcategory_confidence_reason": srs,
        "subcategory_top1_top2_gap": sgap_val,
    }


def _classify_from_memory(req: ClassifyRequest, request: Request) -> ClassifyResponse | None:
    """Retourne une réponse si la mémoire couvre la demande ; sinon None."""
    fb = request.app.state.feedback
    body = req.model_dump()
    hit = fb.lookup_classification(body)
    if hit is None:
        logger.info("classify memory miss → modèle")
        return None
    if req.predict_subcategory and hit.subcategory_id is None:
        logger.info("classify memory hit partiel (sans sous-cat) → modèle")
        return None

    clf = request.app.state.classifier
    clf.ensure_ready()
    cat_id = hit.category_id
    sub_id = hit.subcategory_id if req.predict_subcategory else None
    names_fr, names_ar = clf.get_category_label_maps()
    blob = combined_classify_blob(body)
    cat_name = fix_category_display(clf.get_category_display_name(cat_id))
    cat_name_ar = clf.get_category_display_name_ar(cat_id) or None
    kw = resolve_keyword_category_id(
        blob,
        names_fr,
        names_ar,
        pred_name_fr=cat_name,
        pred_name_ar=cat_name_ar,
    )
    if kw is not None and kw != cat_id:
        logger.info("memory hit: catégorie ajustée par règle mots-clés %s → %s", cat_id, kw)
        cat_id = int(kw)
        sub_id = None
        cat_name = fix_category_display(clf.get_category_display_name(cat_id))
        cat_name_ar = clf.get_category_display_name_ar(cat_id) or None

    if req.predict_subcategory and sub_id is None:
        logger.info("classify memory hit partiel (sous-cat absente après correction) → modèle")
        return None

    sub_name = clf.get_subcategory_display_name(sub_id) if sub_id is not None else None
    cat_cid = cat_id
    sub_parent_cat = clf.get_category_id_for_subcategory(sub_id) if sub_id is not None else None
    sub_display_cat = int(sub_parent_cat) if sub_parent_cat is not None else int(cat_id)

    conf = float(min(1.0, max(settings.memory_hit_confidence, hit.memory_score / 100.0)))
    if is_bad_category_label(cat_name, cat_name_ar):
        logger.info("memory hit ignoré: libellé catégorie invalide")
        return None
    cat_name, cat_name_ar = coalesce_category_display(cat_name, cat_name_ar)
    sub_name_ar = (
        (clf.get_subcategory_display_name_ar(int(sub_id)) or None) if sub_id is not None else None
    )
    top_cats = [
        CategoryCandidate(
            category_id=cat_id,
            category_name=cat_name,
            category_name_ar=cat_name_ar,
            score=conf,
        )
    ]
    top_subs: list[SubcategoryCandidate] = []
    if sub_id is not None:
        top_subs = [
            SubcategoryCandidate(
                subcategory_id=sub_id,
                subcategory_name=sub_name or "",
                subcategory_name_ar=sub_name_ar,
                category_id=sub_display_cat,
                score=conf,
            )
        ]

    logger.info(
        "classify memory hit type=%s score=%s category=%s sub=%s",
        hit.match_type,
        hit.memory_score,
        cat_id,
        sub_id,
    )
    mem_raw = {
        "category_confidence": conf,
        "category_top1_top2_gap": 1.0,
        "subcategory_confidence": conf if sub_id is not None else 0.0,
        "subcategory_top1_top2_gap": 1.0 if sub_id is not None else None,
    }
    dyn = _dynamic_classify_extras(mem_raw, req.predict_subcategory)
    return ClassifyResponse(
        predicted_category_id=cat_id,
        predicted_category_name=cat_name or None,
        predicted_category_name_ar=cat_name_ar,
        category_confidence=conf,
        predicted_subcategory_id=sub_id,
        predicted_subcategory_name=sub_name or None,
        predicted_subcategory_name_ar=sub_name_ar,
        subcategory_confidence=conf if sub_id is not None else 0.0,
        top_categories=top_cats,
        top_subcategories=top_subs,
        source="memory",
        memory_score=hit.memory_score,
        memory_match_type=hit.match_type,
        auto_trained=bool(getattr(request.app.state, "auto_trained_recent", False)),
        completeness_score=compute_score(
            {
                **body,
                "predicted_category_id": cat_id,
            }
        ),
        parent_category=infer_parent_category(cat_name or "", cat_name_ar),
        classification_source="memory",
        **dyn,
    )


@router.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest, request: Request) -> ClassifyResponse:
    mem_resp = _classify_from_memory(req, request)
    if mem_resp is not None:
        raw_trace = {
            "input": (req.name or req.name_fr or req.description or req.description_fr or "")[:500],
            "pred_category": mem_resp.predicted_category_id,
            "pred_subcategory": mem_resp.predicted_subcategory_id,
            "source": "memory",
            "memory_score": mem_resp.memory_score,
        }
        logger.info("CLASSIFY_TRACE %s", json.dumps(raw_trace, ensure_ascii=False))
        print({"event": "CLASSIFY_TRACE", **raw_trace})
        return mem_resp

    clf = request.app.state.classifier
    raw = clf.predict(req.model_dump(), predict_subcategory=req.predict_subcategory)
    top_cats = [CategoryCandidate(**x) for x in raw["top_categories"]]
    top_subs = [SubcategoryCandidate(**x) for x in raw["top_subcategories"]]
    trace = {
        "input": (req.name or req.name_fr or req.description or req.description_fr or "")[:500],
        "pred_category": raw.get("predicted_category_id"),
        "pred_subcategory": raw.get("predicted_subcategory_id"),
        "category_confidence": raw.get("category_confidence"),
        "subcategory_confidence": raw.get("subcategory_confidence"),
        "decision": "classify",
        "source": "model",
    }
    logger.info("CLASSIFY_TRACE %s", json.dumps(trace, ensure_ascii=False))
    print({"event": "CLASSIFY_TRACE", **trace})
    if settings.enable_classification_debug_trace:
        tops = raw.get("top_categories") or []
        dbg_rows = []
        for row in tops[:5]:
            if not isinstance(row, dict):
                continue
            dbg_rows.append(
                {
                    "category_id": row.get("category_id"),
                    "category_name": row.get("category_name"),
                    "category_name_ar": row.get("category_name_ar"),
                    "score": row.get("score"),
                    "taxonomy_usable": taxonomy_display_usable(
                        row.get("category_name"), row.get("category_name_ar")
                    ),
                }
            )
        logger.info(
            "CLASSIFY_DEBUG pred_id=%s pred_fr=%r pred_ar=%r usable=%s top5=%s",
            raw.get("predicted_category_id"),
            raw.get("predicted_category_name"),
            raw.get("predicted_category_name_ar"),
            taxonomy_display_usable(
                raw.get("predicted_category_name"), raw.get("predicted_category_name_ar")
            ),
            json.dumps(dbg_rows, ensure_ascii=False),
        )
    dyn = _dynamic_classify_extras(raw, req.predict_subcategory)
    pnm, par = coalesce_category_display(
        raw.get("predicted_category_name"), raw.get("predicted_category_name_ar")
    )
    return ClassifyResponse(
        predicted_category_id=raw["predicted_category_id"],
        predicted_category_name=pnm or None,
        predicted_category_name_ar=par,
        category_confidence=raw["category_confidence"],
        predicted_subcategory_id=raw["predicted_subcategory_id"],
        predicted_subcategory_name=raw["predicted_subcategory_name"],
        predicted_subcategory_name_ar=raw.get("predicted_subcategory_name_ar"),
        subcategory_confidence=raw["subcategory_confidence"],
        top_categories=top_cats,
        top_subcategories=top_subs,
        source="model",
        memory_score=None,
        memory_match_type=None,
        auto_trained=bool(getattr(request.app.state, "auto_trained_recent", False)),
        completeness_score=compute_score(
            {
                **req.model_dump(),
                "predicted_category_id": raw["predicted_category_id"],
            }
        ),
        parent_category=infer_parent_category(str(pnm), par),
        classification_source=raw.get("classification_source") or "model",
        **dyn,
    )
