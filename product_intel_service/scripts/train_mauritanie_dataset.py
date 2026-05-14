"""
Entraînement IA depuis un dataset Excel Mauritanie (labels texte),
avec mapping vers IDs taxonomie pour rester compatible avec /classify.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.data_loader import DataLoader


REQUIRED_COLS = [
    "Nom (FR)",
    "Nom (AR)",
    "Catégorie",
    "Sous-catégorie",
    "Description",
    "normalized_name",
]


def _to_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _normalize_label(s: Any) -> str:
    return str(s or "").strip().lower()


def _safe_text(v: Any) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _build_text_input(nom_fr: str, nom_ar: str, description: str, normalized_name: str) -> str:
    parts = [_safe_text(nom_fr), _safe_text(nom_ar), _safe_text(description), _safe_text(normalized_name)]
    return " | ".join([p for p in parts if p])


def _build_tfidf_union(max_features_word: int) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.98,
                    max_features=max_features_word,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    max_df=0.98,
                    max_features=max(5000, max_features_word // 2),
                    sublinear_tf=True,
                ),
            ),
        ],
        n_jobs=1,
    )


def _make_classifier(model_name: str) -> Any:
    if model_name == "logreg":
        return LogisticRegression(
            max_iter=settings.lr_max_iter,
            C=settings.lr_C,
            class_weight="balanced",
            n_jobs=1,
            random_state=settings.train_random_state,
        )
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=1500,
        tol=1e-3,
        class_weight="balanced",
        random_state=settings.train_random_state,
    )


def _make_pipeline(model_name: str, max_features_word: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", _build_tfidf_union(max_features_word)),
            ("clf", _make_classifier(model_name)),
        ]
    )


def _top_k_accuracy(pipe: Pipeline, x_val: list[str], y_val: np.ndarray, k: int = 3) -> float:
    clf = pipe.named_steps["clf"]
    tfidf = pipe.named_steps["tfidf"]
    x_mat = tfidf.transform(x_val)
    if hasattr(clf, "predict_proba"):
        scores = clf.predict_proba(x_mat)
    else:
        raw = clf.decision_function(x_mat)
        scores = np.asarray(raw)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[0] == 0:
        return 0.0
    classes = np.asarray(clf.classes_)
    top_idx = np.argsort(-scores, axis=1)[:, : max(1, min(k, scores.shape[1]))]
    hits = 0
    for i, true_y in enumerate(y_val.tolist()):
        preds = {classes[j] for j in top_idx[i]}
        if true_y in preds:
            hits += 1
    return hits / len(y_val)


@dataclass
class PreparedData:
    texts: list[str]
    y_cat: list[int]
    y_sub: list[int]
    dataset_rows: int
    invalid_rows: int
    category_count: int
    subcategory_count: int
    rare_subcategories_counter: Counter[int]
    rare_subcategories_names: list[str]
    subcategory_to_category: dict[int, int]
    category_id_to_name: dict[int, str]
    subcategory_id_to_name: dict[int, str]


def _load_taxonomy_maps() -> tuple[dict[str, int], dict[str, tuple[int, int]], dict[int, str], dict[int, str], dict[int, int]]:
    loader = DataLoader()
    data = loader.load_all()

    cat_name_to_id: dict[str, int] = {}
    cat_id_to_name: dict[int, str] = {}
    for c in data.categories:
        cid = c.get("category_id")
        if cid is None:
            continue
        cid_i = int(cid)
        display = str(c.get("category_name_fr") or c.get("category_name") or c.get("category_name_ar") or cid_i)
        cat_id_to_name[cid_i] = display
        for key in ("category_name", "category_name_fr", "category_name_ar", "name"):
            n = _normalize_label(c.get(key))
            if n:
                cat_name_to_id[n] = cid_i

    sub_name_to_id_cat: dict[str, tuple[int, int]] = {}
    sub_id_to_name: dict[int, str] = {}
    sub_to_cat: dict[int, int] = {}
    for s in data.subcategories:
        sid = s.get("subcategory_id")
        cid = s.get("category_id")
        if sid is None or cid is None:
            continue
        sid_i = int(sid)
        cid_i = int(cid)
        sub_to_cat[sid_i] = cid_i
        display = str(s.get("subcategory_name_fr") or s.get("subcategory_name") or s.get("subcategory_name_ar") or sid_i)
        sub_id_to_name[sid_i] = display
        for key in ("subcategory_name", "subcategory_name_fr", "subcategory_name_ar", "name"):
            n = _normalize_label(s.get(key))
            if n:
                sub_name_to_id_cat[n] = (sid_i, cid_i)

    return cat_name_to_id, sub_name_to_id_cat, cat_id_to_name, sub_id_to_name, sub_to_cat


def _prepare_dataset(df: pd.DataFrame, min_sub_count: int, merge_rare: bool) -> PreparedData:
    cat_name_to_id, sub_name_to_id_cat, cat_id_to_name, sub_id_to_name, sub_to_cat = _load_taxonomy_maps()

    total_rows = len(df)
    invalid_rows = 0
    rows: list[dict[str, Any]] = []

    for _, r in df.iterrows():
        nom_fr = _safe_text(r.get("Nom (FR)"))
        nom_ar = _safe_text(r.get("Nom (AR)"))
        cat_name_raw = _safe_text(r.get("Catégorie"))
        sub_name_raw = _safe_text(r.get("Sous-catégorie"))
        description = _safe_text(r.get("Description"))
        normalized_name = _safe_text(r.get("normalized_name"))

        if not (cat_name_raw and sub_name_raw):
            invalid_rows += 1
            continue

        text_input = _build_text_input(nom_fr, nom_ar, description, normalized_name)
        if not text_input:
            invalid_rows += 1
            continue

        cat_id = cat_name_to_id.get(_normalize_label(cat_name_raw))
        sub_info = sub_name_to_id_cat.get(_normalize_label(sub_name_raw))
        if cat_id is None and sub_info is not None:
            cat_id = int(sub_info[1])
        sub_id = int(sub_info[0]) if sub_info is not None else None
        if cat_id is None or sub_id is None:
            invalid_rows += 1
            continue
        if int(sub_to_cat.get(sub_id, -1)) != int(cat_id):
            invalid_rows += 1
            continue

        rows.append(
            {
                "text_input": text_input,
                "category_id": int(cat_id),
                "subcategory_id": int(sub_id),
            }
        )

    sub_counter = Counter([row["subcategory_id"] for row in rows])
    rare_subs = {sid for sid, c in sub_counter.items() if c < min_sub_count}

    if merge_rare and rare_subs:
        merged_name_to_id: dict[str, int] = {}
        next_virtual_id = -10_000
        for row in rows:
            sid = int(row["subcategory_id"])
            if sid not in rare_subs:
                continue
            cid = int(row["category_id"])
            pseudo_name = f"Autres::{cat_id_to_name.get(cid, str(cid))}"
            if pseudo_name not in merged_name_to_id:
                merged_name_to_id[pseudo_name] = next_virtual_id
                sub_id_to_name[next_virtual_id] = pseudo_name
                sub_to_cat[next_virtual_id] = cid
                next_virtual_id -= 1
            row["subcategory_id"] = merged_name_to_id[pseudo_name]

    rare_names = [sub_id_to_name.get(sid, str(sid)) for sid in sorted(rare_subs)]
    texts = [r["text_input"] for r in rows]
    y_cat = [int(r["category_id"]) for r in rows]
    y_sub = [int(r["subcategory_id"]) for r in rows]

    return PreparedData(
        texts=texts,
        y_cat=y_cat,
        y_sub=y_sub,
        dataset_rows=total_rows,
        invalid_rows=invalid_rows,
        category_count=len(set(y_cat)),
        subcategory_count=len(set(y_sub)),
        rare_subcategories_counter=Counter({sid: c for sid, c in sub_counter.items() if sid in rare_subs}),
        rare_subcategories_names=rare_names,
        subcategory_to_category=sub_to_cat,
        category_id_to_name=cat_id_to_name,
        subcategory_id_to_name=sub_id_to_name,
    )


def _load_excel(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="openpyxl")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans Excel: {missing}")
    return df


def _pick_model_name() -> str:
    requested = (settings.subcategory_model or "auto").strip().lower()
    if requested == "logreg":
        return "logreg"
    if requested == "sgd":
        return "sgd"
    return "logreg" if _to_bool_env("PRODUCT_INTEL_TRAIN_COMPARE_MODELS", settings.train_compare_models) else "sgd"


def main() -> None:
    dataset_path = settings.train_dataset_resolved_path
    if not dataset_path.exists():
        raise SystemExit(f"Dataset introuvable: {dataset_path}")
    if dataset_path.suffix.lower() not in (".xlsx", ".xls"):
        raise SystemExit(f"Ce script attend un fichier Excel (.xlsx/.xls): {dataset_path}")

    min_sub_count = int(os.environ.get("MIN_SUBCATEGORY_COUNT", str(settings.min_subcategory_count)))
    merge_rare = _to_bool_env("MERGE_RARE_SUBCATEGORIES", settings.merge_rare_subcategories)
    max_features_word = (
        settings.train_tfidf_fast_max_features
        if settings.train_profile == "fast" or settings.train_fast
        else settings.train_tfidf_max_features
    )
    model_name = _pick_model_name()

    df = _load_excel(dataset_path)
    prepared = _prepare_dataset(df, min_sub_count=min_sub_count, merge_rare=merge_rare)
    if len(prepared.texts) < 50:
        raise SystemExit("Dataset valide insuffisant après mapping/filtrage.")

    stratify = prepared.y_sub if min(Counter(prepared.y_sub).values()) >= 2 else (
        prepared.y_cat if min(Counter(prepared.y_cat).values()) >= 2 else None
    )
    x_train, x_val, y_cat_train, y_cat_val, y_sub_train, y_sub_val = train_test_split(
        prepared.texts,
        np.array(prepared.y_cat, dtype=int),
        np.array(prepared.y_sub, dtype=int),
        test_size=settings.train_test_size,
        random_state=settings.train_random_state,
        stratify=stratify,
    )

    cat_pipe = _make_pipeline(model_name=model_name, max_features_word=max_features_word)
    sub_pipe = _make_pipeline(model_name=model_name, max_features_word=max_features_word)
    cat_pipe.fit(x_train, y_cat_train)
    sub_pipe.fit(x_train, y_sub_train)

    y_cat_pred = cat_pipe.predict(x_val)
    y_sub_pred = sub_pipe.predict(x_val)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "rows_raw": prepared.dataset_rows,
            "rows_used": len(prepared.texts),
            "rows_invalid_or_unmapped": prepared.invalid_rows,
            "categories_count": prepared.category_count,
            "subcategories_count": prepared.subcategory_count,
            "merge_rare_subcategories": merge_rare,
            "min_subcategory_count": min_sub_count,
            "model_name": model_name,
            "max_features_word": max_features_word,
        },
        "category_accuracy": float(accuracy_score(y_cat_val, y_cat_pred)),
        "category_f1_macro": float(f1_score(y_cat_val, y_cat_pred, average="macro", zero_division=0)),
        "category_f1_weighted": float(f1_score(y_cat_val, y_cat_pred, average="weighted", zero_division=0)),
        "category_top3_accuracy": float(_top_k_accuracy(cat_pipe, x_val, y_cat_val, k=3)),
        "subcategory_accuracy": float(accuracy_score(y_sub_val, y_sub_pred)),
        "subcategory_f1_macro": float(f1_score(y_sub_val, y_sub_pred, average="macro", zero_division=0)),
        "subcategory_f1_weighted": float(f1_score(y_sub_val, y_sub_pred, average="weighted", zero_division=0)),
        "subcategory_top3_accuracy": float(_top_k_accuracy(sub_pipe, x_val, y_sub_val, k=3)),
        "rare_subcategories_count": int(len(prepared.rare_subcategories_counter)),
        "rare_subcategories_list": prepared.rare_subcategories_names,
    }

    models_dir = settings.artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": cat_pipe, "task": "category", "model_name": f"mauritanie_{model_name}", "comparison": {"mauritanie": metrics}},
        settings.category_model_path,
    )
    joblib.dump(
        {
            "hierarchical": False,
            "pipeline": sub_pipe,
            "task": "subcategory",
            "model_name": f"mauritanie_{model_name}",
            "comparison": {"mauritanie": metrics},
            "subcategory_to_category": prepared.subcategory_to_category,
        },
        settings.subcategory_model_path,
    )
    joblib.dump(prepared.subcategory_to_category, models_dir / "subcategory_to_category.joblib")

    eval_dir = settings.artifacts_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_metrics = eval_dir / "mauritanie_metrics.json"
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "dataset_path": str(dataset_path),
                "rows_used": len(prepared.texts),
                "categories": prepared.category_count,
                "subcategories": prepared.subcategory_count,
                "rare_subcategories_count": len(prepared.rare_subcategories_counter),
                "metrics_path": str(out_metrics),
                "category_model_path": str(settings.category_model_path),
                "subcategory_model_path": str(settings.subcategory_model_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
