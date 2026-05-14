"""
Sous-catégorie hiérarchique : TF-IDF partagé + SGD par catégorie + repli global.

Réduit le coût (têtes à moins de classes) tout en exposant predict_proba
sur l'ensemble des sous-catégories vues à l'entraînement (aligné ``classes_``).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier


class HierarchicalSubcategoryPredictor:
    """Vectorise une fois par batch, route par catégorie (prédite ou vraie)."""

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        fallback_clf: SGDClassifier,
        by_category: dict[int, SGDClassifier],
        classes_by_category: dict[int, np.ndarray],
        classes_master: np.ndarray,
        subcategory_to_category: dict[int, int],
    ) -> None:
        self.vectorizer = vectorizer
        self.fallback_clf = fallback_clf
        self.by_category = by_category
        self.classes_by_category = classes_by_category
        self.classes_ = np.asarray(classes_master, dtype=int)
        self.subcategory_to_category = subcategory_to_category
        self._class_to_col = {int(c): i for i, c in enumerate(self.classes_)}

    def _scatter(self, clf: SGDClassifier, x_row: Any) -> np.ndarray:
        p = clf.predict_proba(x_row)[0]
        cls = np.asarray(clf.classes_, dtype=int)
        row = np.zeros(len(self.classes_), dtype=float)
        for j, sid in enumerate(cls):
            col = self._class_to_col.get(int(sid))
            if col is not None:
                row[col] = float(p[j])
        return row

    def predict_proba(self, texts: list[str], category_ids: list[int]) -> np.ndarray:
        x = self.vectorizer.transform(texts)
        out = np.zeros((len(texts), len(self.classes_)), dtype=float)
        for i in range(len(texts)):
            cat = int(category_ids[i])
            xi = x[i : i + 1]
            clf = self.by_category.get(cat)
            if clf is not None:
                row = self._scatter(clf, xi)
                if row.sum() > 1e-12:
                    out[i] = row / row.sum()
                    continue
            fb = self.fallback_clf.predict_proba(xi)[0]
            for j, sid in enumerate(np.asarray(self.fallback_clf.classes_, dtype=int)):
                col = self._class_to_col.get(int(sid))
                if col is not None:
                    out[i, col] = float(fb[j])
            s = out[i].sum()
            if s > 1e-12:
                out[i] /= s
        return out

    def predict(self, texts: list[str], category_ids: list[int]) -> np.ndarray:
        proba = self.predict_proba(texts, category_ids)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


def fit_hierarchical_subcategory(
    texts: list[str],
    y_cat: np.ndarray,
    y_sub: np.ndarray,
    *,
    vectorizer: TfidfVectorizer,
    subcategory_to_category: dict[int, int],
    min_samples_per_category: int,
    sgd_params: dict[str, Any],
) -> tuple[HierarchicalSubcategoryPredictor, dict[str, Any]]:
    meta: dict[str, Any] = {}
    t0 = time.perf_counter()
    x = vectorizer.fit_transform(texts)
    meta["tfidf_fit_transform_s"] = round(time.perf_counter() - t0, 3)
    meta["matrix_shape"] = tuple(x.shape)

    t1 = time.perf_counter()
    fallback = SGDClassifier(**sgd_params)
    fallback.fit(x, y_sub)
    meta["fallback_fit_s"] = round(time.perf_counter() - t1, 3)
    meta["n_fallback_classes"] = int(len(fallback.classes_))

    by_cat: dict[int, SGDClassifier] = {}
    cls_by_cat: dict[int, np.ndarray] = {}
    t2 = time.perf_counter()
    for c in np.unique(y_cat):
        c = int(c)
        mask = y_cat == c
        n = int(mask.sum())
        if n < min_samples_per_category:
            continue
        ys = y_sub[mask]
        u = np.unique(ys)
        if len(u) < 2:
            continue
        xc = x[mask]
        clf = SGDClassifier(**sgd_params)
        clf.fit(xc, ys)
        by_cat[c] = clf
        cls_by_cat[c] = np.asarray(clf.classes_, dtype=int)

    meta["specialists_fit_total_s"] = round(time.perf_counter() - t2, 3)
    meta["n_specialist_categories"] = len(by_cat)
    classes_master = np.sort(np.unique(y_sub.astype(int)))

    predictor = HierarchicalSubcategoryPredictor(
        vectorizer=vectorizer,
        fallback_clf=fallback,
        by_category=by_cat,
        classes_by_category=cls_by_cat,
        classes_master=classes_master,
        subcategory_to_category=dict(subcategory_to_category),
    )
    return predictor, meta
