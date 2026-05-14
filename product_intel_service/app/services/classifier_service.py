"""
Inférence classification catégorie / sous-catégorie (hiérarchique).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import settings
from app.core.exceptions import ArtifactMissingError
from app.core.logging import get_logger
from app.services.classification_food_keywords import resolve_keyword_category_id
from app.services.classification_sanity import (
    category_label_matches_product_title_exact,
    coalesce_category_display,
    combined_classify_blob,
    fix_category_display,
    is_bad_category_label,
    taxonomy_display_usable,
)
from app.services.feature_builder import build_text_for_tfidf, product_dict_from_classify_request
from app.services.data_loader import DataLoader
from app.services.hybrid_classifier import apply_learned_keyword_override

logger = get_logger(__name__)


class ClassifierService:
    """Charge les pipelines sklearn et applique le masquage hiérarchique sous-catégorie."""

    def __init__(self) -> None:
        self._cat_bundle: dict[str, Any] | None = None
        self._sub_bundle: dict[str, Any] | None = None
        self._category_names: dict[int, str] = {}
        self._subcategory_names: dict[int, str] = {}
        self._category_names_ar: dict[int, str] = {}
        self._subcategory_names_ar: dict[int, str] = {}
        self._subcats_by_category: dict[int, list[int]] = {}
        self.loaded = False
        self.current_version: str | None = None
        self.last_reload_at: str | None = None
        self._keyword_engine: Any = None

    def set_keyword_engine(self, engine: Any | None) -> None:
        """Moteur de mots-clés appris (catalogue Excel) ; None pour désactiver côté service."""
        self._keyword_engine = engine

    def load_from_disk(self) -> None:
        self.load_from_paths(settings.category_model_path, settings.subcategory_model_path, version="default")

    def load_from_paths(self, category_path: Path, subcategory_path: Path, version: str | None = None) -> None:
        c_path = category_path
        s_path = subcategory_path
        if not c_path.exists() or not s_path.exists():
            raise ArtifactMissingError(
                f"Modèles absents. Exécutez scripts/train_classifier.py. Attendu: {c_path} et {s_path}"
            )
        self._category_names.clear()
        self._subcategory_names.clear()
        self._category_names_ar.clear()
        self._subcategory_names_ar.clear()
        self._subcats_by_category.clear()
        self._cat_bundle = joblib.load(c_path)
        self._sub_bundle = joblib.load(s_path)
        self.loaded = True
        self.current_version = version
        self.last_reload_at = __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())
        logger.info("Classifieurs chargés depuis disque version=%s", version)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "current_version": self.current_version,
            "last_reload_at": self.last_reload_at,
            "profile": settings.train_profile,
        }


    def _apply_embedded_taxonomy(self) -> None:
        assert self._cat_bundle is not None and self._sub_bundle is not None
        self._category_names.clear()
        self._subcategory_names.clear()
        self._category_names_ar.clear()
        self._subcategory_names_ar.clear()
        self._subcats_by_category.clear()
        cat_disp = self._cat_bundle.get("category_display") or {}
        for k, v in cat_disp.items():
            cid = int(k)
            self._category_names[cid] = fix_category_display(
                str((v or {}).get("fr") or (v or {}).get("name") or "")
            )
            self._category_names_ar[cid] = str((v or {}).get("ar") or "")
        sub_disp = self._sub_bundle.get("subcategory_display") or {}
        for k, v in sub_disp.items():
            sid = int(k)
            self._subcategory_names[sid] = fix_category_display(
                str((v or {}).get("fr") or (v or {}).get("name") or "")
            )
            self._subcategory_names_ar[sid] = str((v or {}).get("ar") or "")
        sbc = self._sub_bundle.get("subcats_by_category") or {}
        for ck, lst in sbc.items():
            try:
                self._subcats_by_category[int(ck)] = [int(x) for x in lst]
            except (TypeError, ValueError):
                continue
        logger.info(
            "Taxonomie embarquée chargée: categories=%s subcats_by_cat=%s",
            len(self._category_names),
            len(self._subcats_by_category),
        )

    def load_taxonomy_names(self) -> None:
        self._category_names_ar.clear()
        self._subcategory_names_ar.clear()
        loader = DataLoader()
        data = loader.load_all()
        for c in data.categories:
            try:
                cid = int(c["category_id"])
                name = fix_category_display(str(c.get("category_name_fr") or c.get("category_name") or ""))
                self._category_names[cid] = name
            except (TypeError, ValueError, KeyError):
                continue
        for s in data.subcategories:
            try:
                sid = int(s["subcategory_id"])
                name = fix_category_display(str(s.get("subcategory_name_fr") or s.get("subcategory_name") or ""))
                self._subcategory_names[sid] = name
                cid = int(s["category_id"])
                self._subcats_by_category.setdefault(cid, []).append(sid)
            except (TypeError, ValueError, KeyError):
                continue

    def ensure_ready(self) -> None:
        if self._cat_bundle is None or self._sub_bundle is None:
            self.load_from_disk()
        if not self._category_names:
            if self._cat_bundle and self._cat_bundle.get("taxonomy_source") == "embedded":
                self._apply_embedded_taxonomy()
            else:
                self.load_taxonomy_names()

    def get_category_display_name(self, category_id: int) -> str:
        """Libellé taxonomie (pour réponses enrichies / mémoire sans refaire predict)."""
        self.ensure_ready()
        return str(self._category_names.get(int(category_id), "") or "")

    def get_subcategory_display_name(self, subcategory_id: int) -> str:
        self.ensure_ready()
        return str(self._subcategory_names.get(int(subcategory_id), "") or "")

    def get_category_display_name_ar(self, category_id: int) -> str:
        self.ensure_ready()
        return str(self._category_names_ar.get(int(category_id), "") or "")

    def get_category_label_maps(self) -> tuple[dict[int, str], dict[int, str]]:
        """Copies des libellés catégorie (FR/AR) pour règles mémoire / hors service."""
        self.ensure_ready()
        return dict(self._category_names), dict(self._category_names_ar)

    def get_category_display_for_tfidf(self) -> dict[int, dict[str, str]]:
        """Même structure que le Excel embarqué : {id: {\"fr\", \"ar\"}} pour expansion TF-IDF."""
        self.ensure_ready()
        out: dict[int, dict[str, str]] = {}
        for cid, fr in self._category_names.items():
            ic = int(cid)
            out[ic] = {
                "fr": str(fr or ""),
                "ar": str(self._category_names_ar.get(ic, "") or ""),
            }
        return out

    def get_subcategory_display_name_ar(self, subcategory_id: int) -> str:
        self.ensure_ready()
        return str(self._subcategory_names_ar.get(int(subcategory_id), "") or "")

    def get_category_id_for_subcategory(self, subcategory_id: int) -> int | None:
        """Catégorie parente d'une sous-catégorie (taxonomie)."""
        self.ensure_ready()
        v = self._sub_to_cat().get(int(subcategory_id))
        return int(v) if v is not None else None

    def _cat_pipeline(self) -> Any:
        assert self._cat_bundle is not None
        return self._cat_bundle["pipeline"]

    def _sub_pipeline(self) -> Any:
        assert self._sub_bundle is not None
        return self._sub_bundle["pipeline"]

    def _sub_to_cat(self) -> dict[int, int]:
        assert self._sub_bundle is not None
        return dict(self._sub_bundle.get("subcategory_to_category") or {})

    def _topk_cap(self, n_classes: int) -> int:
        k = max(1, int(settings.topk_size))
        return min(k, max(1, int(n_classes)))

    @staticmethod
    def _proba_for_category_id(cat_id: int, cat_classes: np.ndarray, cat_proba: np.ndarray) -> float:
        loc = np.where(cat_classes == int(cat_id))[0]
        if len(loc) == 0:
            return 0.0
        return float(cat_proba[int(loc[0])])

    def _route_category_ids(
        self,
        pred_cat: int,
        cat_sorted_idx: np.ndarray,
        cat_classes: np.ndarray,
        cat_proba: np.ndarray,
    ) -> list[int]:
        """Top-1 toujours ; 2e catégorie si ambiguïté (score proche du top1)."""
        if not settings.enable_smart_topk:
            return [pred_cat]
        i0 = int(cat_sorted_idx[0])
        top1 = float(cat_proba[i0])
        if len(cat_sorted_idx) < 2:
            return [pred_cat]
        i1 = int(cat_sorted_idx[1])
        top2 = float(cat_proba[i1])
        gap = max(0.0, top1 - top2)
        if top1 >= settings.classify_high_confidence_threshold and gap >= settings.classify_min_top1_top2_gap:
            return [pred_cat]
        second_id = int(cat_classes[i1])
        if second_id != pred_cat and top2 >= top1 - float(settings.classify_soft_category_margin):
            return [pred_cat, second_id]
        return [pred_cat]

    def _finalize_predicted_labels(self, out: dict[str, Any]) -> None:
        pfr, par = coalesce_category_display(
            out.get("predicted_category_name"), out.get("predicted_category_name_ar")
        )
        out["predicted_category_name"] = pfr or None
        out["predicted_category_name_ar"] = par
        for row in out.get("top_categories") or []:
            if not isinstance(row, dict):
                continue
            cfr, car = coalesce_category_display(row.get("category_name"), row.get("category_name_ar"))
            row["category_name"] = cfr
            row["category_name_ar"] = car

    def _refine_category_prediction(
        self,
        body: dict[str, Any],
        pred_cat: int,
        cat_conf: float,
        cat_gap: float,
        top_categories: list[dict[str, Any]],
        cat_sorted_idx: np.ndarray,
        cat_classes: np.ndarray,
        cat_proba: np.ndarray,
    ) -> tuple[int, float, float, list[dict[str, Any]]]:
        """Remplace libellés invalides, applique typo + règles alimentaires FR/AR."""
        blob = combined_classify_blob(body)
        for d in top_categories:
            if d.get("category_name"):
                d["category_name"] = fix_category_display(str(d["category_name"]))

        new_pred = int(pred_cat)
        new_conf = float(cat_conf)
        for idx in cat_sorted_idx:
            cid = int(cat_classes[int(idx)])
            pn = fix_category_display(self._category_names.get(cid, ""))
            par = self._category_names_ar.get(cid) or ""
            if not is_bad_category_label(pn, par):
                new_pred = cid
                new_conf = float(cat_proba[int(idx)])
                break

        pn = fix_category_display(self._category_names.get(new_pred, ""))
        par = self._category_names_ar.get(new_pred) or ""
        orig_pn = fix_category_display(self._category_names.get(int(pred_cat), ""))
        orig_par = self._category_names_ar.get(int(pred_cat)) or ""
        kw = resolve_keyword_category_id(
            blob,
            self._category_names,
            self._category_names_ar,
            pred_name_fr=pn,
            pred_name_ar=par or None,
            force_if_pred_bad=is_bad_category_label(orig_pn, orig_par or None),
        )
        new_gap = float(cat_gap)
        if kw is not None and kw != new_pred:
            new_pred = int(kw)
            loc = np.where(cat_classes == new_pred)[0]
            if len(loc):
                new_conf = max(0.82, float(cat_proba[int(loc[0])]), new_conf)
            else:
                new_conf = max(0.82, new_conf)
            if len(cat_sorted_idx) > 1:
                i0 = int(cat_sorted_idx[0])
                i1 = int(cat_sorted_idx[1])
                new_gap = float(cat_proba[i0] - cat_proba[i1]) if int(cat_classes[i0]) == new_pred else new_gap

        if top_categories:
            first_id = int(top_categories[0].get("category_id") or 0)
            if first_id != new_pred:
                # Met le gagnant en tête pour cohérence UI
                pn2 = fix_category_display(self._category_names.get(new_pred, ""))
                par2 = self._category_names_ar.get(new_pred) or None
                top_categories[0] = {
                    "category_id": new_pred,
                    "category_name": pn2,
                    "category_name_ar": par2,
                    "score": new_conf,
                }
        return new_pred, new_conf, new_gap, top_categories

    def _enforce_sklearn_taxonomy_display(
        self,
        pred_cat: int,
        cat_conf: float,
        cat_gap: float,
        top_categories: list[dict[str, Any]],
        cat_sorted_idx: np.ndarray,
        cat_classes: np.ndarray,
        cat_proba: np.ndarray,
        *,
        input_preview: str,
    ) -> tuple[int, float, float, list[dict[str, Any]]]:
        """
        Garde-fou dur : l’ID prédit doit être une classe du modèle et la ligne taxonomie
        doit avoir au moins un libellé FR/AR exploitable (pas une marque seule).
        Sinon repli sur le prochain candidat sklearn par probabilité.
        """
        allowed = {int(x) for x in cat_classes}

        def row_ok(cid: int) -> bool:
            if int(cid) not in allowed:
                return False
            pn = self._category_names.get(int(cid), "")
            par = self._category_names_ar.get(int(cid)) or ""
            return taxonomy_display_usable(pn, par or None)

        pc = int(pred_cat)
        if pc not in allowed:
            logger.warning(
                "classification invalid_id_not_in_model_classes id=%s allowed_sample=%s",
                pc,
                sorted(list(allowed))[:8],
            )
            pc = int(cat_classes[int(cat_sorted_idx[0])])
            cat_conf = float(cat_proba[int(cat_sorted_idx[0])])

        if row_ok(pc):
            return pc, cat_conf, cat_gap, top_categories

        logger.warning(
            "classification taxonomy_unusable id=%s fr=%r ar=%r input=%.200s",
            pc,
            self._category_names.get(pc),
            self._category_names_ar.get(pc),
            input_preview,
        )
        for rank, idx in enumerate(cat_sorted_idx):
            cid = int(cat_classes[int(idx)])
            if not row_ok(cid):
                continue
            new_conf = float(cat_proba[int(idx)])
            new_gap = float(cat_gap)
            if len(cat_sorted_idx) > 1:
                top_i = int(cat_sorted_idx[0])
                second_i = int(cat_sorted_idx[1]) if len(cat_sorted_idx) > 1 else top_i
                new_gap = float(cat_proba[top_i] - cat_proba[second_i])
                if int(cat_classes[top_i]) != cid:
                    new_gap = max(0.05, min(new_gap, new_conf * 0.5))
            pn2 = fix_category_display(self._category_names.get(cid, ""))
            par2 = self._category_names_ar.get(cid) or None
            if top_categories:
                top_categories[0] = {
                    "category_id": cid,
                    "category_name": pn2,
                    "category_name_ar": par2,
                    "score": new_conf,
                }
            logger.info(
                "classification taxonomy_fallback rank=%s new_id=%s conf=%.4f",
                rank,
                cid,
                new_conf,
            )
            return cid, new_conf, new_gap, top_categories

        logger.error(
            "classification no_usable_taxonomy_in_sklearn_classes input=%.200s — cap confidence",
            input_preview,
        )
        return pc, min(float(cat_conf), 0.34), float(cat_gap), top_categories

    def _reject_product_label_leak(
        self,
        body: dict[str, Any],
        pred_cat: int,
        cat_conf: float,
        cat_gap: float,
        top_categories: list[dict[str, Any]],
        cat_sorted_idx: np.ndarray,
        cat_classes: np.ndarray,
        cat_proba: np.ndarray,
    ) -> tuple[int, float, float, list[dict[str, Any]]]:
        """
        Évite d’exposer comme « catégorie » un libellé identique au titre produit (fuite de colonne Excel).
        Repli sur le prochain candidat sklearn valide.
        """
        allowed = {int(x) for x in cat_classes}

        def candidate_ok(cid: int) -> bool:
            if int(cid) not in allowed:
                return False
            pn = fix_category_display(self._category_names.get(int(cid), ""))
            par = self._category_names_ar.get(int(cid)) or None
            if is_bad_category_label(pn, par) or not taxonomy_display_usable(pn, par):
                return False
            if category_label_matches_product_title_exact(pn, par, body):
                return False
            return True

        if candidate_ok(int(pred_cat)):
            return pred_cat, cat_conf, cat_gap, top_categories

        for idx in cat_sorted_idx:
            cid = int(cat_classes[int(idx)])
            if not candidate_ok(cid):
                continue
            new_conf = float(cat_proba[int(idx)])
            new_gap = float(cat_gap)
            if len(cat_sorted_idx) > 1:
                top_i = int(cat_sorted_idx[0])
                second_i = int(cat_sorted_idx[1])
                new_gap = float(cat_proba[top_i] - cat_proba[second_i])
                if int(cat_classes[top_i]) != cid:
                    new_gap = max(0.05, min(new_gap, new_conf * 0.5))
            pn2 = fix_category_display(self._category_names.get(cid, ""))
            par2 = self._category_names_ar.get(cid) or None
            if top_categories:
                top_categories[0] = {
                    "category_id": cid,
                    "category_name": pn2,
                    "category_name_ar": par2,
                    "score": new_conf,
                }
            logger.info(
                "classification product_title_leak_fallback from=%s to=%s conf=%.4f",
                pred_cat,
                cid,
                new_conf,
            )
            return cid, new_conf, new_gap, top_categories

        logger.warning(
            "classification product_title_leak no_fallback id=%s — confidence capped",
            pred_cat,
        )
        return pred_cat, min(float(cat_conf), 0.34), cat_gap, top_categories

    def _log_predict_validation(
        self,
        body: dict[str, Any],
        pred_cat: int,
        cat_conf: float,
        cat_classes: np.ndarray,
        *,
        top_categories: list[dict[str, Any]],
    ) -> None:
        if not settings.enable_classification_validation_log:
            return
        allowed = {int(x) for x in cat_classes}
        vn = fix_category_display(self._category_names.get(int(pred_cat), ""))
        va = self._category_names_ar.get(int(pred_cat)) or None
        top5 = []
        for row in (top_categories or [])[:5]:
            if not isinstance(row, dict):
                continue
            cid = row.get("category_id")
            top5.append(
                {
                    "id": cid,
                    "score": round(float(row.get("score") or 0.0), 4),
                    "usable": taxonomy_display_usable(row.get("category_name"), row.get("category_name_ar")),
                    "in_model": int(cid) in allowed if cid is not None else False,
                }
            )
        logger.info(
            "CLASSIFY_VALID pred_id=%s conf=%.4f in_model_classes=%s taxonomy_usable=%s bad_label=%s title_leak=%s top5=%s input=%.120s",
            pred_cat,
            cat_conf,
            int(pred_cat) in allowed,
            taxonomy_display_usable(vn, va),
            is_bad_category_label(vn, va),
            category_label_matches_product_title_exact(vn, va, body),
            top5,
            combined_classify_blob(body),
        )

    def predict(self, body: dict[str, Any], predict_subcategory: bool) -> dict[str, Any]:
        self.ensure_ready()
        category_only = bool(self._sub_bundle and self._sub_bundle.get("category_only"))
        do_sub = bool(predict_subcategory) and not category_only
        product = product_dict_from_classify_request(body)
        text = build_text_for_tfidf(
            product,
            category_display=self.get_category_display_for_tfidf(),
            description_extra_copies=settings.train_tfidf_description_repeat,
        )

        cat_pipe = self._cat_pipeline()
        cat_proba = cat_pipe.predict_proba([text])[0]
        cat_classes = np.array(cat_pipe.classes_, dtype=int)
        cat_sorted_idx = np.argsort(-cat_proba)
        k_cat = self._topk_cap(len(cat_classes))
        top_cat_idx = cat_sorted_idx[:k_cat]
        top_categories = [
            {
                "category_id": int(cat_classes[i]),
                "category_name": self._category_names.get(int(cat_classes[i]), ""),
                "category_name_ar": self._category_names_ar.get(int(cat_classes[i])) or None,
                "score": float(cat_proba[i]),
            }
            for i in top_cat_idx
        ]
        pred_cat = int(cat_classes[int(cat_sorted_idx[0])])
        cat_conf = float(cat_proba[int(cat_sorted_idx[0])])
        cat_gap = (
            float(cat_proba[int(cat_sorted_idx[0])] - cat_proba[int(cat_sorted_idx[1])])
            if len(cat_sorted_idx) > 1
            else float(cat_proba[int(cat_sorted_idx[0])])
        )

        pred_cat, cat_conf, cat_gap, top_categories = self._refine_category_prediction(
            body,
            pred_cat,
            cat_conf,
            cat_gap,
            top_categories,
            cat_sorted_idx,
            cat_classes,
            cat_proba,
        )

        classification_source = "model"
        valid_cat_ids = {int(x) for x in cat_classes}
        if settings.enable_catalog_keyword_engine and self._keyword_engine is not None:
            kw_cat, kw_raw, kw_margin = self._keyword_engine.best_category(body)
            pred_cat, cat_conf, cat_gap, top_categories, kw_suffix = apply_learned_keyword_override(
                pred_cat,
                cat_conf,
                cat_gap,
                top_categories,
                kw_cat=kw_cat,
                kw_raw=kw_raw,
                kw_margin=kw_margin,
                category_names=self._category_names,
                category_names_ar=self._category_names_ar,
                valid_category_ids=valid_cat_ids,
            )
            if kw_suffix:
                classification_source = f"model{kw_suffix}"

        pred_cat, cat_conf, cat_gap, top_categories = self._reject_product_label_leak(
            body,
            pred_cat,
            cat_conf,
            cat_gap,
            top_categories,
            cat_sorted_idx,
            cat_classes,
            cat_proba,
        )

        blob_preview = combined_classify_blob(body)
        pred_cat, cat_conf, cat_gap, top_categories = self._enforce_sklearn_taxonomy_display(
            pred_cat,
            cat_conf,
            cat_gap,
            top_categories,
            cat_sorted_idx,
            cat_classes,
            cat_proba,
            input_preview=blob_preview,
        )

        pred_sub: int | None = None
        sub_conf = 0.0
        top_subcategories: list[dict[str, Any]] = []
        sub_gap = 0.0
        if not do_sub:
            out = {
                "predicted_category_id": pred_cat,
                "predicted_category_name": fix_category_display(self._category_names.get(pred_cat)),
                "predicted_category_name_ar": self._category_names_ar.get(pred_cat) or None,
                "category_confidence": cat_conf,
                "predicted_subcategory_id": None,
                "predicted_subcategory_name": None,
                "predicted_subcategory_name_ar": None,
                "subcategory_confidence": 0.0,
                "top_categories": top_categories,
                "top_subcategories": [],
                "category_top1_top2_gap": cat_gap,
                "subcategory_top1_top2_gap": None,
                "classification_source": classification_source,
            }
            self._log_predict_validation(body, pred_cat, cat_conf, cat_classes, top_categories=top_categories)
            self._finalize_predicted_labels(out)
            return out

        assert self._sub_bundle is not None
        route_cats = self._route_category_ids(pred_cat, cat_sorted_idx, cat_classes, cat_proba)
        sub_to_cat = self._sub_to_cat()

        if self._sub_bundle.get("hierarchical"):
            hp = self._sub_bundle["predictor"]
            sub_classes = np.array(hp.classes_, dtype=int)
            blended = np.zeros(len(sub_classes), dtype=float)
            wsum = 0.0
            for rid in route_cats:
                w = self._proba_for_category_id(rid, cat_classes, cat_proba)
                if w <= 0.0:
                    continue
                blended += w * np.asarray(hp.predict_proba([text], [int(rid)])[0], dtype=float)
                wsum += w
            if wsum > 1e-12:
                sub_proba = blended / wsum
            else:
                sub_proba = np.asarray(hp.predict_proba([text], [pred_cat])[0], dtype=float).copy()
        else:
            sub_pipe = self._sub_pipeline()
            sub_proba = sub_pipe.predict_proba([text])[0].copy()
            sub_classes = np.array(sub_pipe.classes_, dtype=int)

        allowed: set[int] = set()
        for rid in route_cats:
            allowed |= set(self._subcats_by_category.get(int(rid), []))
        if not allowed:
            for j, sid in enumerate(sub_classes):
                parent = sub_to_cat.get(int(sid))
                if parent is not None and int(parent) not in route_cats:
                    sub_proba[j] = 0.0
        else:
            for j, sid in enumerate(sub_classes):
                if int(sid) not in allowed:
                    sub_proba[j] = 0.0
        ssum = float(sub_proba.sum())
        if ssum > 0:
            sub_proba = sub_proba / ssum
        pred_sub = int(sub_classes[int(np.argmax(sub_proba))]) if ssum > 0 else None
        sub_conf = float(np.max(sub_proba)) if ssum > 0 else 0.0
        sub_sorted = np.argsort(-sub_proba)
        k_sub = self._topk_cap(len(sub_classes))
        top_sub_idx = sub_sorted[:k_sub]
        if len(sub_sorted) > 1 and ssum > 0:
            sub_gap = float(sub_proba[int(sub_sorted[0])] - sub_proba[int(sub_sorted[1])])
        elif ssum > 0:
            sub_gap = float(sub_proba[int(sub_sorted[0])])
        top_subcategories = [
            {
                "subcategory_id": int(sub_classes[i]),
                "subcategory_name": self._subcategory_names.get(int(sub_classes[i]), ""),
                "subcategory_name_ar": self._subcategory_names_ar.get(int(sub_classes[i])) or None,
                "category_id": int(sub_to_cat.get(int(sub_classes[i]), pred_cat)),
                "score": float(sub_proba[i]),
            }
            for i in top_sub_idx
            if sub_proba[i] > 0
        ]

        out = {
            "predicted_category_id": pred_cat,
            "predicted_category_name": fix_category_display(self._category_names.get(pred_cat)),
            "predicted_category_name_ar": self._category_names_ar.get(pred_cat) or None,
            "category_confidence": cat_conf,
            "predicted_subcategory_id": pred_sub,
            "predicted_subcategory_name": self._subcategory_names.get(pred_sub) if pred_sub else None,
            "predicted_subcategory_name_ar": (
                (self._subcategory_names_ar.get(int(pred_sub)) or None) if pred_sub is not None else None
            ),
            "subcategory_confidence": sub_conf,
            "top_categories": top_categories,
            "top_subcategories": top_subcategories,
            "category_top1_top2_gap": cat_gap,
            "subcategory_top1_top2_gap": sub_gap if predict_subcategory else None,
            "classification_source": classification_source,
        }
        self._log_predict_validation(body, pred_cat, cat_conf, cat_classes, top_categories=top_categories)
        self._finalize_predicted_labels(out)
        return out
