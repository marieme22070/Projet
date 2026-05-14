"""
Entraînement des classifieurs catégorie / sous-catégorie + comparaison multi-modèles.
"""

from __future__ import annotations

import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from app.config import settings
from app.core.logging import get_logger
from app.services.feature_builder import build_text_for_tfidf
from app.services.hierarchical_subcategory import fit_hierarchical_subcategory
from app.utils.metrics import classification_report_dict, top_k_accuracy

logger = get_logger(__name__)


def _sklearn_n_jobs() -> int:
    raw = os.environ.get("PRODUCT_INTEL_SKLEARN_N_JOBS", "-1").strip()
    try:
        return int(raw)
    except ValueError:
        return -1


def _profile_is_fast() -> bool:
    """fast si profil fast, PRODUCT_INTEL_TRAIN_FAST, ou train_fast (compat)."""
    if os.environ.get("PRODUCT_INTEL_TRAIN_FAST", "").lower() in ("1", "true", "yes"):
        return True
    if settings.train_fast:
        return True
    return settings.train_profile == "fast"


def _effective_profile_label() -> str:
    return "fast" if _profile_is_fast() else "full"


def _tfidf_max_features() -> int:
    return settings.train_tfidf_fast_max_features if _profile_is_fast() else settings.train_tfidf_max_features


def _tfidf_min_df() -> int:
    return settings.train_tfidf_min_df_fast if _profile_is_fast() else settings.train_tfidf_min_df_full


def _effective_sklearn_class_weight() -> str | None:
    """balanced si activé + mode balanced ; sinon None (= pas de pondération sklearn)."""
    if not settings.enable_class_weighting:
        return None
    if settings.class_weight_mode == "balanced":
        return "balanced"
    return None


def _build_tfidf_vectorizer() -> TfidfVectorizer:
    """TF-IDF mot (1,2)-grams ; dimension et min_df pilotés par le profil."""
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=_tfidf_min_df(),
        max_df=settings.train_tfidf_max_df,
        max_features=_tfidf_max_features(),
        sublinear_tf=True,
    )


def _sgd_params() -> dict[str, Any]:
    nj = _sklearn_n_jobs()
    fast = _profile_is_fast()
    cw = _effective_sklearn_class_weight()
    return {
        "loss": "log_loss",
        "penalty": "l2",
        "alpha": 1e-3 if fast else 1e-4,
        "max_iter": 500 if fast else 1200,
        "tol": 1e-3,
        "class_weight": cw,
        "random_state": settings.train_random_state,
        "n_jobs": nj,
        "early_stopping": False,
    }


def _candidate_estimators() -> dict[str, Any]:
    nj = _sklearn_n_jobs()
    fast = _profile_is_fast()
    sgd = SGDClassifier(**_sgd_params())
    out: dict[str, Any] = {"sgd": sgd}
    if settings.subcategory_model in ("auto", "logreg"):
        out["logreg"] = LogisticRegression(
            max_iter=settings.lr_max_iter,
            C=settings.lr_C,
            class_weight=_effective_sklearn_class_weight(),
            random_state=settings.train_random_state,
            n_jobs=nj,
        )
    if fast:
        return out
    if os.environ.get("PRODUCT_INTEL_EVAL_SKIP_RF", "").lower() in ("1", "true", "yes"):
        return out
    rf_n = int(os.environ.get("PRODUCT_INTEL_RF_N_ESTIMATORS", str(settings.rf_n_estimators)))
    cw = _effective_sklearn_class_weight()
    out["rf"] = RandomForestClassifier(
        n_estimators=rf_n,
        max_depth=settings.rf_max_depth,
        class_weight=cw,
        random_state=settings.train_random_state,
        n_jobs=nj,
    )
    return out


def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline([("tfidf", _build_tfidf_vectorizer()), ("clf", estimator)])


def _fit_tfidf_then_clf_logged(pipe: Pipeline, X: list[str], y: np.ndarray, ctx: str, model_name: str) -> None:
    """Fit manuel pour logger TF-IDF puis classifieur (équivalent à `pipe.fit` une fois les deux faits)."""
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    t0 = time.perf_counter()
    print(f"[train] TF-IDF fit_transform START ctx={ctx} model={model_name} n_samples={len(X)}", flush=True)
    logger.info("TF-IDF fit_transform start ctx=%s model=%s n_samples=%s", ctx, model_name, len(X))
    X_mat = tfidf.fit_transform(X)
    dt = time.perf_counter() - t0
    print(
        f"[train] TF-IDF fit_transform END ctx={ctx} model={model_name} durée_s={dt:.2f} matrix_shape={X_mat.shape}",
        flush=True,
    )
    logger.info("TF-IDF fit_transform end ctx=%s model=%s durée_s=%.2f", ctx, model_name, dt)
    t1 = time.perf_counter()
    print(f"[train] classifieur fit START ctx={ctx} model={model_name} n_classes={len(np.unique(y))}", flush=True)
    clf.fit(X_mat, y)
    dt1 = time.perf_counter() - t1
    print(f"[train] classifieur fit END ctx={ctx} model={model_name} durée_s={dt1:.2f}", flush=True)
    logger.info("Classifier fit end ctx=%s model=%s durée_s=%.2f", ctx, model_name, dt1)


def _safe_stratify_labels(y_primary: np.ndarray, y_secondary: np.ndarray) -> np.ndarray | None:
    """
    Utilise y_secondary (sous-catégorie) si toutes classes ont >=2 exemples,
    sinon fallback sur y_primary, sinon pas de stratification.
    """
    sec_counts = Counter(y_secondary.tolist())
    if sec_counts and min(sec_counts.values()) >= 2:
        return y_secondary
    pri_counts = Counter(y_primary.tolist())
    if pri_counts and min(pri_counts.values()) >= 2:
        return y_primary
    return None


def _predict_scores(pipe: Pipeline, X_val: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Retourne (classes, scores) pour top-k. Priorité à predict_proba, sinon decision_function.
    """
    clf = pipe.named_steps["clf"]
    classes = np.asarray(getattr(clf, "classes_"))
    if hasattr(pipe, "predict_proba"):
        scores = pipe.predict_proba(X_val)
        return classes, np.asarray(scores)
    raw = pipe.decision_function(X_val)
    raw_arr = np.asarray(raw)
    if raw_arr.ndim == 1:
        raw_arr = np.vstack([-raw_arr, raw_arr]).T
    return classes, raw_arr


def _print_eval_block(
    title: str,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
) -> None:
    print(f"\n=== {title} | modèle={model_name} ===", flush=True)
    print("Accuracy:", accuracy_score(y_true, y_pred), flush=True)
    print(classification_report(y_true, y_pred, zero_division=0), flush=True)
    print("Top-3 accuracy:", top_k_accuracy(y_true, scores, k=3, classes=classes), flush=True)


@dataclass
class TrainingResult:
    category_metrics: dict[str, Any]
    subcategory_metrics: dict[str, Any]
    cv_category: dict[str, float] | None
    model_comparison: dict[str, Any] | None = None


def _stratified_cv_score(X: list[str], y: np.ndarray, estimator: Any, n_splits: int = 3) -> dict[str, float]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=settings.train_random_state)
    accs: list[float] = []
    f1s: list[float] = []
    print(f"[train] CV stratifiée start n_splits={n_splits} n_samples={len(X)}", flush=True)
    t_cv = time.perf_counter()
    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        pipe = _make_pipeline(clone(estimator))
        X_tr = np.array(X)[train_idx].tolist()
        y_tr = y[train_idx]
        _fit_tfidf_then_clf_logged(pipe, X_tr, y_tr, f"cv_fold{fold + 1}", type(estimator).__name__)
        pred = pipe.predict(np.array(X)[test_idx].tolist())
        m = classification_report_dict(y[test_idx], pred)
        accs.append(m["accuracy"])
        f1s.append(m["f1_weighted"])
    print(f"[train] CV stratifiée end durée_s={time.perf_counter() - t_cv:.2f}", flush=True)
    return {"cv_accuracy_mean": float(np.mean(accs)), "cv_f1_weighted_mean": float(np.mean(f1s))}


def _evaluate_category_model(
    name: str,
    estimator: Any,
    X_train: list[str],
    X_val: list[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Pipeline, dict[str, Any], np.ndarray, np.ndarray]:
    """Hold-out catégorie uniquement (boucle multi-modèles sans refit sous-cat global)."""
    return _evaluate_model(name, estimator, X_train, X_val, y_train, y_val, "categorie")


def _evaluate_model(
    name: str,
    estimator: Any,
    X_train: list[str],
    X_val: list[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    task_label: str,
) -> tuple[Pipeline, dict[str, Any], np.ndarray, np.ndarray]:
    print(
        f"[train] >>> modèle « {name} » tâche={task_label} train={len(X_train)} val={len(X_val)}",
        flush=True,
    )
    logger.info("Evaluate model=%s task=%s train=%s val=%s", name, task_label, len(X_train), len(X_val))
    t_mod = time.perf_counter()
    pipe = _make_pipeline(clone(estimator))
    _fit_tfidf_then_clf_logged(pipe, X_train, y_train, task_label, name)
    t_pred = time.perf_counter()
    print(f"[train] predict (val) START task={task_label} model={name} n_val={len(X_val)}", flush=True)
    pred = pipe.predict(X_val)
    print(f"[train] predict (val) END task={task_label} model={name} durée_s={time.perf_counter() - t_pred:.2f}", flush=True)
    t_sc = time.perf_counter()
    classes, scores = _predict_scores(pipe, X_val)
    print(
        f"[train] scores (val) END task={task_label} model={name} durée_s={time.perf_counter() - t_sc:.2f}",
        flush=True,
    )
    metrics = classification_report_dict(y_val, pred, proba=scores, classes=classes)
    metrics["classification_report"] = classification_report(y_val, pred, zero_division=0)
    metrics["model"] = name
    print(
        f"[train] <<< modèle « {name} » tâche={task_label} durée_totale_s={time.perf_counter() - t_mod:.2f}",
        flush=True,
    )
    return pipe, metrics, classes, scores


def _choose_best(results: dict[str, dict[str, Any]]) -> str:
    # Priorité f1_weighted, puis accuracy.
    return max(results.keys(), key=lambda k: (results[k]["f1_weighted"], results[k]["accuracy"]))


def _log_optional_class_weight_ablation(
    estimator: Any,
    X_train: list[str],
    X_val: list[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    *,
    ctx: str,
) -> None:
    """Hold-out secondaire sans class_weight (même split) pour comparaison rapide."""
    if not settings.compare_with_without_class_weight:
        return
    if not (settings.enable_class_weighting and settings.class_weight_mode == "balanced"):
        logger.info("class_weight ablation ignorée (pas en mode balanced+activé) ctx=%s", ctx)
        return
    alt = clone(estimator)
    if hasattr(alt, "set_params"):
        try:
            alt.set_params(class_weight=None)
        except (ValueError, TypeError):
            logger.warning("class_weight ablation: set_params(class_weight=None) impossible ctx=%s", ctx)
            return
    pipe = _make_pipeline(alt)
    _fit_tfidf_then_clf_logged(pipe, X_train, y_train, f"{ctx}_no_class_weight", type(estimator).__name__)
    pred = pipe.predict(X_val)
    m = classification_report_dict(y_val, pred)
    logger.info(
        "class_weight ABLATION sans pondération ctx=%s accuracy=%.4f f1_weighted=%.4f",
        ctx,
        m["accuracy"],
        m["f1_weighted"],
    )
    print(
        f"[train] class_weight ABLATION ctx={ctx} sans_poids acc={m['accuracy']:.4f} f1w={m['f1_weighted']:.4f}",
        flush=True,
    )


def train_and_save(
    products: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
    out_category: Path,
    out_subcategory: Path,
    subcat_to_cat_path: Path | None = None,
    *,
    save_artifacts: bool = True,
    category_artifact_extras: dict[str, Any] | None = None,
    sub_artifact_extras: dict[str, Any] | None = None,
) -> TrainingResult:
    t_phase = time.perf_counter()
    print("[train] === phase classification (train_and_save) DÉBUT ===", flush=True)
    logger.info("train_and_save: début classification")
    tfidf_mf = _tfidf_max_features()
    estimators = _candidate_estimators()
    cw_eff = _effective_sklearn_class_weight()
    print(
        f"[train] class_weighting enable={settings.enable_class_weighting} mode={settings.class_weight_mode} "
        f"effective_sklearn={cw_eff!r} compare_ablation={settings.compare_with_without_class_weight}",
        flush=True,
    )
    logger.info(
        "Class weighting: enabled=%s mode=%s effective=%r compare_ablation=%s",
        settings.enable_class_weighting,
        settings.class_weight_mode,
        cw_eff,
        settings.compare_with_without_class_weight,
    )
    print(
        f"[train] config profil={_effective_profile_label()} tfidf_max_features={tfidf_mf} "
        f"min_df={_tfidf_min_df()} max_df={settings.train_tfidf_max_df} "
        f"category_only={settings.train_category_only} "
        f"hierarchical_sub={settings.train_hierarchical_subcategory} "
        f"train_enable_cv={settings.train_enable_cv} modèles={list(estimators.keys())}",
        flush=True,
    )

    max_eval = os.environ.get("PRODUCT_INTEL_EVAL_MAX_PRODUCTS")
    if max_eval:
        try:
            n = int(max_eval)
        except ValueError:
            n = 0
        if n > 0 and len(products) > n:
            products = random.Random(settings.train_random_state).sample(list(products), n)
            logger.info("Évaluation: sous-échantillon PRODUCT_INTEL_EVAL_MAX_PRODUCTS=%s → %s produits", n, len(products))

    texts: list[str] = []
    y_cat: list[int] = []
    y_sub: list[int] = []
    for p in products:
        cid = p.get("category_id")
        sid = p.get("subcategory_id")
        if cid is None or sid is None:
            continue
        text_input = str(p.get("text_input") or "").strip()
        texts.append(text_input or build_text_for_tfidf(p))
        y_cat.append(int(cid))
        y_sub.append(int(sid))
    if len(texts) < 5:
        logger.warning("Très peu d'exemples labellisés: %s", len(texts))

    y_cat_arr = np.array(y_cat, dtype=int)
    y_sub_arr = np.array(y_sub, dtype=int)
    t_split = time.perf_counter()
    idx = np.arange(len(texts))
    stratify = _safe_stratify_labels(y_cat_arr, y_sub_arr)
    idx_train, idx_val = train_test_split(
        idx,
        test_size=settings.train_test_size,
        random_state=settings.train_random_state,
        stratify=stratify,
    )
    print(f"[train] train_test_split durée_s={time.perf_counter() - t_split:.4f}", flush=True)
    X_train = [texts[int(i)] for i in idx_train]
    X_val = [texts[int(i)] for i in idx_val]
    yc_train, yc_val = y_cat_arr[idx_train], y_cat_arr[idx_val]
    ys_train, ys_val = y_sub_arr[idx_train], y_sub_arr[idx_val]
    print(
        f"[train] jeux construits n_labellisés={len(texts)} train={len(X_train)} val={len(X_val)} "
        f"n_catégories={len(set(y_cat_arr))} n_sous_cat={len(set(y_sub_arr))}",
        flush=True,
    )

    sub_map: dict[int, int] = {}
    for s in subcategories:
        try:
            sub_map[int(s["subcategory_id"])] = int(s["category_id"])
        except (KeyError, TypeError, ValueError):
            continue

    print(f"[train] modèles candidats: {list(estimators.keys())}", flush=True)
    cat_results: dict[str, dict[str, Any]] = {}
    sub_results: dict[str, dict[str, Any]] = {}
    trained_cat: dict[str, Pipeline] = {}

    t_compare = time.perf_counter()
    if settings.train_category_only:
        print("[train] mode train_category_only: évaluation catégorie uniquement", flush=True)
        for model_name, estimator in estimators.items():
            cat_pipe, cat_metrics, cat_classes, cat_scores = _evaluate_category_model(
                model_name, estimator, X_train, X_val, yc_train, yc_val
            )
            _print_eval_block(
                "Catégorie — validation hold-out",
                model_name,
                yc_val,
                cat_pipe.predict(X_val),
                cat_scores,
                cat_classes,
            )
            cat_results[model_name] = cat_metrics
            trained_cat[model_name] = cat_pipe

        print(f"[train] comparaison hold-out (catégorie) durée_s={time.perf_counter() - t_compare:.2f}", flush=True)
        best_cat_name = _choose_best(cat_results)
        cat_metrics = dict(cat_results[best_cat_name])
        _log_optional_class_weight_ablation(
            estimators[best_cat_name], X_train, X_val, yc_train, yc_val, ctx="category"
        )
        sub_metrics = {"skipped": True, "reason": "train_category_only"}
        best_sub_name = "disabled"
        logger.info("Entraînement category_only: pas de modèle sous-catégorie")
    elif settings.train_hierarchical_subcategory:
        for model_name, estimator in estimators.items():
            cat_pipe, cat_metrics, cat_classes, cat_scores = _evaluate_category_model(
                model_name, estimator, X_train, X_val, yc_train, yc_val
            )
            _print_eval_block(
                "Catégorie — validation hold-out",
                model_name,
                yc_val,
                cat_pipe.predict(X_val),
                cat_scores,
                cat_classes,
            )
            cat_results[model_name] = cat_metrics
            trained_cat[model_name] = cat_pipe

        print(f"[train] comparaison hold-out (catégorie) durée_s={time.perf_counter() - t_compare:.2f}", flush=True)
        best_cat_name = _choose_best(cat_results)
        cat_metrics = dict(cat_results[best_cat_name])
        best_cat_pipe = trained_cat[best_cat_name]
        _log_optional_class_weight_ablation(
            estimators[best_cat_name], X_train, X_val, yc_train, yc_val, ctx="category"
        )

        t_sub_h = time.perf_counter()
        print("[train] sous-catégorie hiérarchique (TF-IDF partagé + SGD par catégorie) fit sur train…", flush=True)
        vec_h = _build_tfidf_vectorizer()
        hp_hold, hmeta_tr = fit_hierarchical_subcategory(
            X_train,
            yc_train,
            ys_train,
            vectorizer=vec_h,
            subcategory_to_category=sub_map,
            min_samples_per_category=settings.train_subcat_min_samples_per_category,
            sgd_params=_sgd_params(),
        )
        print(
            f"[train] hiérarchique train meta matrix={hmeta_tr.get('matrix_shape')} "
            f"tfidf_s={hmeta_tr.get('tfidf_fit_transform_s')} fallback_s={hmeta_tr.get('fallback_fit_s')} "
            f"specialists={hmeta_tr.get('n_specialist_categories')} durée_totale_s={time.perf_counter() - t_sub_h:.2f}",
            flush=True,
        )
        route_val = best_cat_pipe.predict(X_val).tolist()
        y_sub_pred = hp_hold.predict(X_val, route_val)
        scores_mat = hp_hold.predict_proba(X_val, route_val)
        sub_classes = hp_hold.classes_
        sub_metrics = classification_report_dict(
            ys_val, y_sub_pred, proba=scores_mat, classes=sub_classes
        )
        sub_metrics["classification_report"] = classification_report(ys_val, y_sub_pred, zero_division=0)
        sub_metrics["model"] = "hierarchical_sgd"
        sub_results["hierarchical_sgd"] = sub_metrics
        best_sub_name = "hierarchical_sgd"
        _print_eval_block(
            "Sous-catégorie — validation (routage par catégorie prédite)",
            best_sub_name,
            ys_val,
            y_sub_pred,
            scores_mat,
            sub_classes,
        )
        logger.info("Meilleur modèle catégorie=%s sous-catégorie=hiérarchique", best_cat_name)
    else:
        for model_name, estimator in estimators.items():
            cat_pipe, cat_metrics, cat_classes, cat_scores = _evaluate_model(
                model_name, estimator, X_train, X_val, yc_train, yc_val, "categorie"
            )
            sub_pipe, sub_metrics, sub_classes, sub_scores = _evaluate_model(
                model_name, estimator, X_train, X_val, ys_train, ys_val, "sous_categorie"
            )
            _print_eval_block(
                "Catégorie — validation hold-out",
                model_name,
                yc_val,
                cat_pipe.predict(X_val),
                cat_scores,
                cat_classes,
            )
            _print_eval_block(
                "Sous-catégorie — validation hold-out",
                model_name,
                ys_val,
                sub_pipe.predict(X_val),
                sub_scores,
                sub_classes,
            )
            cat_results[model_name] = cat_metrics
            sub_results[model_name] = sub_metrics
            trained_cat[model_name] = cat_pipe

        print(f"[train] comparaison hold-out (tous modèles) durée_s={time.perf_counter() - t_compare:.2f}", flush=True)
        best_cat_name = _choose_best(cat_results)
        best_sub_name = _choose_best(sub_results)
        cat_metrics = dict(cat_results[best_cat_name])
        sub_metrics = dict(sub_results[best_sub_name])
        logger.info("Meilleur modèle catégorie=%s sous-catégorie=%s", best_cat_name, best_sub_name)
        _log_optional_class_weight_ablation(
            estimators[best_cat_name], X_train, X_val, yc_train, yc_val, ctx="category"
        )

    cv_cat = None
    if settings.train_enable_cv and len(set(y_cat_arr)) >= 3 and len(texts) >= 30:
        print(f"[train] CV catégorie (réf. meilleur modèle={best_cat_name}) …", flush=True)
        t_cv = time.perf_counter()
        cv_cat = _stratified_cv_score(texts, y_cat_arr, estimators[best_cat_name], n_splits=3)
        print(f"[train] CV catégorie résultat: {cv_cat} durée_s={time.perf_counter() - t_cv:.2f}", flush=True)
    else:
        print(
            "[train] CV catégorie ignorée "
            f"(train_enable_cv={settings.train_enable_cv}, "
            f"n_classes={len(set(y_cat_arr))}, n={len(texts)})",
            flush=True,
        )

    if save_artifacts:
        out_category.parent.mkdir(parents=True, exist_ok=True)
        out_subcategory.parent.mkdir(parents=True, exist_ok=True)

        print(f"[train] refit FULL données catégorie modèle={best_cat_name} n={len(texts)}", flush=True)
        t_rf = time.perf_counter()
        cat_final = _make_pipeline(clone(estimators[best_cat_name]))
        _fit_tfidf_then_clf_logged(cat_final, texts, y_cat_arr, "full_categorie", best_cat_name)
        print(f"[train] refit catégorie FULL durée_s={time.perf_counter() - t_rf:.2f}", flush=True)

        t_rs = time.perf_counter()
        if settings.train_category_only:
            print("[train] artefact sous-catégorie: stub category_only (aucun fit)", flush=True)
            sub_bundle = {
                "hierarchical": False,
                "category_only": True,
                "task": "subcategory",
                "model_name": "disabled",
                "comparison": sub_results,
                "subcategory_to_category": sub_map,
            }
        elif settings.train_hierarchical_subcategory:
            print(f"[train] refit FULL sous-catégorie hiérarchique n={len(texts)}", flush=True)
            vec_f = _build_tfidf_vectorizer()
            hp_full, hmeta_full = fit_hierarchical_subcategory(
                texts,
                y_cat_arr,
                y_sub_arr,
                vectorizer=vec_f,
                subcategory_to_category=sub_map,
                min_samples_per_category=settings.train_subcat_min_samples_per_category,
                sgd_params=_sgd_params(),
            )
            print(
                f"[train] refit hiérarchique FULL durée_s={time.perf_counter() - t_rs:.2f} "
                f"matrix={hmeta_full.get('matrix_shape')} specialists={hmeta_full.get('n_specialist_categories')}",
                flush=True,
            )
            sub_bundle: dict[str, Any] = {
                "hierarchical": True,
                "predictor": hp_full,
                "task": "subcategory",
                "model_name": "hierarchical_sgd",
                "comparison": sub_results,
                "subcategory_to_category": sub_map,
                "train_meta": hmeta_full,
            }
        else:
            print(f"[train] refit FULL données sous-catégorie modèle={best_sub_name} n={len(texts)}", flush=True)
            sub_final = _make_pipeline(clone(estimators[best_sub_name]))
            _fit_tfidf_then_clf_logged(sub_final, texts, y_sub_arr, "full_sous_categorie", best_sub_name)
            print(f"[train] refit sous-catégorie FULL durée_s={time.perf_counter() - t_rs:.2f}", flush=True)
            sub_bundle = {
                "hierarchical": False,
                "pipeline": sub_final,
                "task": "subcategory",
                "model_name": best_sub_name,
                "comparison": sub_results,
                "subcategory_to_category": sub_map,
            }

        cat_payload: dict[str, Any] = {
            "pipeline": cat_final,
            "task": "category",
            "model_name": best_cat_name,
            "comparison": cat_results,
        }
        if category_artifact_extras:
            cat_payload.update(category_artifact_extras)
        joblib.dump(cat_payload, out_category)
        if sub_artifact_extras:
            sub_bundle.update(sub_artifact_extras)
        joblib.dump(sub_bundle, out_subcategory)
        if subcat_to_cat_path:
            subcat_to_cat_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(sub_map, subcat_to_cat_path)
        logger.info("Modèles sauvegardés: %s , %s", out_category, out_subcategory)
    else:
        logger.info("Mode évaluation seule: aucun artefact écrit.")

    print(
        f"[train] === phase classification FIN durée_totale_s={time.perf_counter() - t_phase:.2f} ===",
        flush=True,
    )
    logger.info("train_and_save: fin classification durée_s=%.2f", time.perf_counter() - t_phase)

    return TrainingResult(
        category_metrics=cat_metrics,
        subcategory_metrics=sub_metrics,
        cv_category=cv_cat,
        model_comparison={"category": cat_results, "subcategory": sub_results},
    )


def train_with_validated_feedback(
    products: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
    feedback_rows: list[dict[str, Any]],
    out_category: Path,
    out_subcategory: Path,
    subcat_to_cat_path: Path | None = None,
) -> TrainingResult:
    """
    Re-entraînement contrôlé: dataset original + corrections validées.
    Les feedbacks sans category/subcategory valides sont ignorés.
    """
    merged = [deepcopy(p) for p in products]
    appended = 0
    for i, row in enumerate(feedback_rows):
        cid = row.get("category_id")
        sid = row.get("subcategory_id")
        if cid is None or sid is None:
            continue
        merged.append(
            {
                "product_id": int(row.get("parent_id") or (9_000_000 + i)),
                "name": row.get("name"),
                "description": row.get("description"),
                "name_fr": row.get("name_fr"),
                "description_fr": row.get("description_fr"),
                "pack_name": row.get("pack_name"),
                "category_id": int(cid),
                "subcategory_id": int(sid),
            }
        )
        appended += 1
    print(f"[train] validated_feedback intégrés: +{appended} lignes", flush=True)
    logger.info("train_with_validated_feedback: base=%s appended=%s", len(products), appended)
    return train_and_save(
        products=merged,
        subcategories=subcategories,
        out_category=out_category,
        out_subcategory=out_subcategory,
        subcat_to_cat_path=subcat_to_cat_path,
        save_artifacts=True,
    )


def train_incremental(
    products: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
    memory_rows: list[dict[str, Any]],
    validated_feedback_rows: list[dict[str, Any]],
    out_category: Path,
    out_subcategory: Path,
    subcat_to_cat_path: Path | None = None,
) -> TrainingResult:
    """
    Incremental training:
    - dataset original
    - mémoire classification (si labels exploitables)
    - validated_feedback
    """
    merged_feedback = list(validated_feedback_rows)
    for row in memory_rows:
        cid = row.get("category_id")
        sid = row.get("subcategory_id")
        if cid is None or sid is None:
            continue
        merged_feedback.append(
            {
                "name": row.get("name"),
                "description": row.get("description"),
                "name_fr": row.get("name_fr"),
                "description_fr": row.get("description_fr"),
                "pack_name": row.get("pack_name"),
                "category_id": int(cid),
                "subcategory_id": int(sid),
                "parent_id": int(row["parent_id"]) if row.get("parent_id") is not None else None,
            }
        )
    logger.info(
        "train_incremental sources base=%s memory=%s validated=%s merged_feedback=%s",
        len(products),
        len(memory_rows),
        len(validated_feedback_rows),
        len(merged_feedback),
    )
    return train_with_validated_feedback(
        products=products,
        subcategories=subcategories,
        feedback_rows=merged_feedback,
        out_category=out_category,
        out_subcategory=out_subcategory,
        subcat_to_cat_path=subcat_to_cat_path,
    )
