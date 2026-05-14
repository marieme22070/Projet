"""
Classification produit hiérarchique : parent → catégorie (TF-IDF + sklearn / XGBoost optionnel),
sous-catégorie par heuristique (smart_subcategory).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from app.config import settings
from app.core.exceptions import ArtifactMissingError
from app.core.logging import get_logger
from app.services.hierarchy_excel_loader import HierarchyProductRow
from app.services.hierarchy_text import build_hierarchy_training_text, load_synonyms_extra
from app.services.smart_subcategory import infer_smart_subcategory

logger = get_logger(__name__)

try:
    from xgboost import XGBClassifier

    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


def _sklearn_n_jobs() -> int | None:
    raw = os.environ.get("PRODUCT_INTEL_SKLEARN_N_JOBS", "-1").strip()
    try:
        n = int(raw)
    except ValueError:
        return None
    return None if n < 0 else n


def _build_label_maps(rows: list[HierarchyProductRow]) -> tuple[
    dict[tuple[str, str], int],
    dict[tuple[int, str, str], int],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[int, list[int]],
]:
    """(parent_key)->pid, (pid,cf,ca)->cid, labels_parent, labels_category, parent_to_categories."""
    parent_pairs: list[tuple[str, str]] = []
    for r in rows:
        key = (r.parent_fr.strip().lower(), r.parent_ar.strip().lower())
        if key not in parent_pairs:
            parent_pairs.append(key)
    parent_pairs.sort(key=lambda t: (t[0], t[1]))
    parent_key_to_id: dict[tuple[str, str], int] = {p: i + 1 for i, p in enumerate(parent_pairs)}

    cat_keys: list[tuple[int, str, str]] = []
    seen_cat: set[tuple[int, str, str]] = set()
    for r in rows:
        pid = parent_key_to_id[(r.parent_fr.strip().lower(), r.parent_ar.strip().lower())]
        ck = (pid, r.category_fr.strip().lower(), r.category_ar.strip().lower())
        if ck not in seen_cat:
            seen_cat.add(ck)
            cat_keys.append(ck)
    cat_keys.sort(key=lambda t: (t[0], t[1], t[2]))
    cat_key_to_id: dict[tuple[int, str, str], int] = {c: i + 1 for i, c in enumerate(cat_keys)}

    labels_parent: dict[int, dict[str, Any]] = {}
    for (pf_l, pa_l), pid in parent_key_to_id.items():
        fr = next(
            (r.parent_fr for r in rows if r.parent_fr.strip().lower() == pf_l and r.parent_ar.strip().lower() == pa_l),
            pf_l or "",
        )
        ar = next(
            (r.parent_ar for r in rows if r.parent_fr.strip().lower() == pf_l and r.parent_ar.strip().lower() == pa_l),
            pa_l or "",
        )
        labels_parent[pid] = {"fr": fr, "ar": ar}

    labels_category: dict[int, dict[str, Any]] = {}
    parent_to_categories: dict[int, list[int]] = {}
    for (pid, cf_l, ca_l), cid in cat_key_to_id.items():
        sample = next(
            (
                r
                for r in rows
                if parent_key_to_id[(r.parent_fr.strip().lower(), r.parent_ar.strip().lower())] == pid
                and r.category_fr.strip().lower() == cf_l
                and r.category_ar.strip().lower() == ca_l
            ),
            None,
        )
        labels_category[cid] = {
            "fr": sample.category_fr if sample else cf_l,
            "ar": sample.category_ar if sample else ca_l,
            "parent_id": pid,
        }
        parent_to_categories.setdefault(pid, []).append(cid)
    for pid in parent_to_categories:
        parent_to_categories[pid] = sorted(set(parent_to_categories[pid]))

    return parent_key_to_id, cat_key_to_id, labels_parent, labels_category, parent_to_categories


def _rows_to_xy(
    rows: list[HierarchyProductRow],
    parent_key_to_id: dict[tuple[str, str], int],
    cat_key_to_id: dict[tuple[int, str, str], int],
    synonyms: dict[str, str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts: list[str] = []
    yp: list[int] = []
    yc: list[int] = []
    for r in rows:
        pid = parent_key_to_id[(r.parent_fr.strip().lower(), r.parent_ar.strip().lower())]
        cid = cat_key_to_id[
            (pid, r.category_fr.strip().lower(), r.category_ar.strip().lower())
        ]
        t = build_hierarchy_training_text(
            r.name_fr,
            r.name_ar,
            r.description_fr,
            r.description_ar,
            synonyms=synonyms,
            description_weight=settings.hierarchy_description_weight,
        )
        if not t:
            continue
        texts.append(t)
        yp.append(pid)
        yc.append(cid)
    return texts, np.array(yp, dtype=int), np.array(yc, dtype=int)


def _candidate_classifiers() -> dict[str, Any]:
    nj = _sklearn_n_jobs()
    out: dict[str, Any] = {
        "sgd": SGDClassifier(loss="log_loss", max_iter=1500, tol=1e-3, class_weight="balanced", random_state=42),
        "logreg": LogisticRegression(
            max_iter=4000,
            C=4.0,
            class_weight="balanced",
            random_state=42,
            solver="lbfgs",
        ),
    }
    out["rf"] = RandomForestClassifier(
        n_estimators=120,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=nj if nj is not None else -1,
    )
    if _HAS_XGB and os.environ.get("PRODUCT_INTEL_HIERARCHY_USE_XGB", "").lower() in ("1", "true", "yes"):
        out["xgb"] = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            tree_method="hist",
            n_jobs=nj if nj is not None else 0,
        )
    return out


def _tfidf_params() -> dict[str, Any]:
    return dict(
        max_features=settings.hierarchy_tfidf_max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )


def _select_best_clf(
    X_train: Any,
    X_val: Any,
    y_train: np.ndarray,
    y_val: np.ndarray,
    task: str,
) -> tuple[Any, str, float]:
    best_name = ""
    best_score = -1.0
    best_est: Any = None
    for name, est in _candidate_classifiers().items():
        try:
            clf = clone(est)
            t0 = time.perf_counter()
            clf.fit(X_train, y_train)
            pred = clf.predict(X_val)
            acc = float(accuracy_score(y_val, pred))
            logger.info("hierarchy %s model=%s acc=%.4f fit_s=%.2f", task, name, acc, time.perf_counter() - t0)
            if acc > best_score:
                best_score = acc
                best_name = name
                best_est = clf
        except Exception:
            logger.exception("hierarchy fit failed task=%s model=%s", task, name)
            continue
    if best_est is None:
        raise RuntimeError(f"Aucun classifieur valide pour {task}")
    return best_est, best_name, best_score


def train_hierarchy_bundle(
    rows: list[HierarchyProductRow],
    out_path: Path | None = None,
    *,
    synonyms_path: Path | None = None,
) -> dict[str, Any]:
    """Entraîne vectoriseur + 2 classifieurs, sauvegarde joblib."""
    out_path = out_path or settings.hierarchy_model_bundle_path
    syn = {**load_synonyms_extra(synonyms_path or settings.hierarchy_synonyms_file)}
    parent_key_to_id, cat_key_to_id, labels_parent, labels_category, parent_to_categories = _build_label_maps(rows)
    texts, yp, yc = _rows_to_xy(rows, parent_key_to_id, cat_key_to_id, syn)
    if len(texts) < 10:
        raise ValueError("Pas assez de lignes texte non vides pour entraîner (min 10).")

    idx = np.arange(len(texts))
    try:
        idx_train, idx_val = train_test_split(
            idx,
            test_size=max(0.15, settings.train_test_size),
            random_state=settings.train_random_state,
            stratify=yp,
        )
    except ValueError:
        idx_train, idx_val = train_test_split(
            idx,
            test_size=max(0.15, settings.train_test_size),
            random_state=settings.train_random_state,
            stratify=None,
        )
    tr_raw = [texts[int(i)] for i in idx_train]
    va_raw = [texts[int(i)] for i in idx_val]
    yp_tr, yp_va = yp[idx_train], yp[idx_val]
    yc_tr, yc_va = yc[idx_train], yc[idx_val]

    vec_p_hold = TfidfVectorizer(**_tfidf_params())
    Xp_tr = vec_p_hold.fit_transform(tr_raw)
    Xp_va = vec_p_hold.transform(va_raw)
    _, name_p, acc_p = _select_best_clf(Xp_tr, Xp_va, yp_tr, yp_va, "parent")
    vec_p = TfidfVectorizer(**_tfidf_params())
    Xp_full = vec_p.fit_transform(texts)
    clf_p_full = clone(_candidate_classifiers()[name_p])
    clf_p_full.fit(Xp_full, yp)

    vec_c_hold = TfidfVectorizer(**_tfidf_params())
    Xc_tr = vec_c_hold.fit_transform(tr_raw)
    Xc_va = vec_c_hold.transform(va_raw)
    _, name_c, acc_c = _select_best_clf(Xc_tr, Xc_va, yc_tr, yc_va, "category")
    vec_c = TfidfVectorizer(**_tfidf_params())
    Xc_full = vec_c.fit_transform(texts)
    clf_c_full = clone(_candidate_classifiers()[name_c])
    clf_c_full.fit(Xc_full, yc)

    bundle: dict[str, Any] = {
        "version": 2,
        "vectorizer_parent": vec_p,
        "clf_parent": clf_p_full,
        "parent_model": name_p,
        "parent_val_accuracy": acc_p,
        "vectorizer_category": vec_c,
        "clf_category": clf_c_full,
        "category_model": name_c,
        "category_val_accuracy": acc_c,
        "parent_to_categories": parent_to_categories,
        "labels_parent": labels_parent,
        "labels_category": labels_category,
        "synonyms": syn,
        "low_confidence_threshold": settings.predict_category_low_confidence,
        "n_train": len(texts),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    logger.info("hierarchy bundle saved path=%s parent=%s cat=%s", out_path, name_p, name_c)
    return bundle


class HierarchicalProductClassifierService:
    """Inférence + chargement bundle hiérarchique."""

    def __init__(self) -> None:
        self._bundle: dict[str, Any] | None = None
        self._path: Path | None = None
        self.loaded = False

    def load_from_disk(self, path: Path | None = None) -> None:
        p = path or settings.hierarchy_model_bundle_path
        if not p.exists():
            raise ArtifactMissingError(
                f"Bundle hiérarchique absent. Entraînez avec scripts/train_hierarchy_catalogue.py. Attendu: {p}"
            )
        self._bundle = joblib.load(p)
        self._path = p
        self.loaded = True
        logger.info("hierarchy bundle loaded path=%s", p)

    def ensure_loaded(self) -> None:
        if self._bundle is None:
            self.load_from_disk()

    def predict(
        self,
        *,
        name_fr: str = "",
        name_ar: str = "",
        description_fr: str = "",
        description_ar: str = "",
        top_k: int = 3,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        assert self._bundle is not None
        syn: dict[str, str] = dict(self._bundle.get("synonyms") or {})
        text = build_hierarchy_training_text(
            name_fr,
            name_ar,
            description_fr,
            description_ar,
            synonyms=syn,
            description_weight=settings.hierarchy_description_weight,
        )
        if not text:
            raise ValueError("Texte vide : fournissez au moins un nom ou une description.")

        vp = self._bundle["vectorizer_parent"]
        cp = self._bundle["clf_parent"]
        vc = self._bundle["vectorizer_category"]
        cc = self._bundle["clf_category"]
        p2c: dict[int, list[int]] = {int(k): v for k, v in (self._bundle.get("parent_to_categories") or {}).items()}
        labels_p: dict[int, Any] = {int(k): v for k, v in (self._bundle.get("labels_parent") or {}).items()}
        labels_c: dict[int, Any] = {int(k): v for k, v in (self._bundle.get("labels_category") or {}).items()}
        thr = float(self._bundle.get("low_confidence_threshold") or settings.predict_category_low_confidence)

        xp = vp.transform([text])
        proba_p = cp.predict_proba(xp)[0]
        classes_p = np.asarray(cp.classes_, dtype=int)
        order_p = np.argsort(-proba_p)
        pred_parent = int(classes_p[order_p[0]])
        conf_parent = float(proba_p[order_p[0]])

        xc = vc.transform([text])
        proba_c = cc.predict_proba(xc)[0].copy()
        classes_c = np.asarray(cc.classes_, dtype=int)
        allowed = set(p2c.get(pred_parent, []))
        if allowed:
            for j, cid in enumerate(classes_c):
                if int(cid) not in allowed:
                    proba_c[j] = 0.0
            s = proba_c.sum()
            if s > 1e-12:
                proba_c /= s
        order_c = np.argsort(-proba_c)
        pred_cat = int(classes_c[order_c[0]])
        conf_cat = float(proba_c[order_c[0]])

        lp = labels_p.get(pred_parent, {})
        lc = labels_c.get(pred_cat, {})
        sub_fr, sub_ar = infer_smart_subcategory(
            name_fr or name_ar,
            name_ar,
            str(lc.get("fr") or ""),
            str(lc.get("ar") or ""),
        )

        top_parents = []
        k = min(top_k, len(order_p))
        for i in order_p[:k]:
            pid = int(classes_p[i])
            lab = labels_p.get(pid, {})
            top_parents.append(
                {
                    "id": pid,
                    "name_fr": str(lab.get("fr") or ""),
                    "name_ar": str(lab.get("ar") or ""),
                    "confidence": float(proba_p[i]),
                }
            )

        top_cats = []
        kc = min(top_k, len(order_c))
        for i in order_c[:kc]:
            if proba_c[i] <= 0:
                continue
            cid = int(classes_c[i])
            lab = labels_c.get(cid, {})
            top_cats.append(
                {
                    "id": cid,
                    "name_fr": str(lab.get("fr") or ""),
                    "name_ar": str(lab.get("ar") or ""),
                    "parent_id": int(lab.get("parent_id") or 0),
                    "confidence": float(proba_c[i]),
                }
            )

        uncertain = conf_parent < thr or conf_cat < thr

        return {
            "text_used": text[:2000],
            "parent_category": {
                "id": pred_parent,
                "name_fr": str(lp.get("fr") or ""),
                "name_ar": str(lp.get("ar") or ""),
                "confidence": conf_parent,
            },
            "category": {
                "id": pred_cat,
                "name_fr": str(lc.get("fr") or ""),
                "name_ar": str(lc.get("ar") or ""),
                "parent_id": int(lc.get("parent_id") or pred_parent),
                "confidence": conf_cat,
            },
            "subcategory": {
                "name_fr": sub_fr,
                "name_ar": sub_ar,
                "source": "heuristic_brand_tail",
            },
            "top_parent_categories": top_parents,
            "top_categories": top_cats,
            "low_confidence": uncertain,
            "suggest_new_taxonomy_review": uncertain,
            "models": {
                "parent": self._bundle.get("parent_model"),
                "category": self._bundle.get("category_model"),
            },
        }


def try_load_hierarchy_service() -> HierarchicalProductClassifierService | None:
    svc = HierarchicalProductClassifierService()
    try:
        if settings.hierarchy_model_bundle_path.exists():
            svc.load_from_disk()
            return svc
    except Exception:
        logger.exception("hierarchy optional load failed")
    return None
