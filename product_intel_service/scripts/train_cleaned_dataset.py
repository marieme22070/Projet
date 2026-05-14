from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.feature_builder import build_training_text
from app.services.training_dataset_loader import TrainingDatasetLoader


def _profile_fast() -> bool:
    return (
        settings.train_profile == "fast"
        or settings.train_fast
        or os.environ.get("PRODUCT_INTEL_TRAIN_FAST", "").lower() in ("1", "true", "yes")
    )


def _build_pipeline() -> Pipeline:
    fast = _profile_fast()
    max_features = settings.train_tfidf_fast_max_features if fast else settings.train_tfidf_max_features
    min_df = settings.train_tfidf_min_df_fast if fast else settings.train_tfidf_min_df_full
    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=settings.train_tfidf_max_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-3 if fast else 1e-4,
        max_iter=500 if fast else 1200,
        tol=1e-3,
        class_weight="balanced",
        random_state=settings.train_random_state,
    )
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def _can_stratify(y: list[str]) -> bool:
    c = Counter(y)
    return len(c) >= 2 and min(c.values()) >= 2


def _top_k_accuracy(pipe: Pipeline, x_val: list[str], y_val: list[str], k: int = 3) -> float | None:
    clf = pipe.named_steps["clf"]
    if hasattr(pipe, "predict_proba"):
        scores = pipe.predict_proba(x_val)
    else:
        raw = clf.decision_function(pipe.named_steps["tfidf"].transform(x_val))
        scores = np.asarray(raw)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
    classes = np.asarray(clf.classes_)
    if len(classes) == 0 or len(y_val) == 0:
        return None
    top_idx = np.argsort(-scores, axis=1)[:, : max(1, min(k, scores.shape[1]))]
    hits = 0
    for i, yi in enumerate(y_val):
        preds = {classes[j] for j in top_idx[i]}
        if yi in preds:
            hits += 1
    return hits / len(y_val)


def _rare_classes(counter: Counter[str]) -> dict[str, list[dict[str, Any]]]:
    rows = [{"label": k, "count": int(v)} for k, v in counter.items()]
    return {
        "lt_5": sorted([r for r in rows if r["count"] < 5], key=lambda r: r["count"]),
        "lt_10": sorted([r for r in rows if r["count"] < 10], key=lambda r: r["count"]),
        "lt_20": sorted([r for r in rows if r["count"] < 20], key=lambda r: r["count"]),
    }


def main() -> None:
    loader = TrainingDatasetLoader()
    rows = loader.load_cleaned_products()

    x: list[str] = []
    y_cat: list[str] = []
    y_sub: list[str] = []
    for r in rows:
        text = str(r.get("text_input") or "").strip() or build_training_text(r)
        cat = str(r.get("nom_categorie") or "").strip()
        sub = str(r.get("sous_categorie") or "").strip()
        if not text or not cat or not sub:
            continue
        x.append(text)
        y_cat.append(cat)
        y_sub.append(sub)

    if len(x) < 20:
        raise SystemExit("Dataset insuffisant après nettoyage.")

    stratify = y_sub if _can_stratify(y_sub) else (y_cat if _can_stratify(y_cat) else None)
    x_train, x_val, y_cat_train, y_cat_val, y_sub_train, y_sub_val = train_test_split(
        x,
        y_cat,
        y_sub,
        test_size=settings.train_test_size,
        random_state=settings.train_random_state,
        stratify=stratify,
    )

    cat_pipe = _build_pipeline()
    sub_pipe = _build_pipeline()
    cat_pipe.fit(x_train, y_cat_train)
    sub_pipe.fit(x_train, y_sub_train)

    y_cat_pred = cat_pipe.predict(x_val)
    y_sub_pred = sub_pipe.predict(x_val)
    top3_sub = _top_k_accuracy(sub_pipe, x_val, y_sub_val, k=3)

    metrics = {
        "dataset": {
            "file": str(settings.train_dataset_resolved_path),
            "rows_raw": len(rows),
            "rows_used": len(x),
            "train_size": len(x_train),
            "val_size": len(x_val),
            "profile": settings.train_profile,
            "stratified_on": "sous_categorie" if stratify is y_sub else ("nom_categorie" if stratify is y_cat else "none"),
        },
        "category": {
            "accuracy": float(accuracy_score(y_cat_val, y_cat_pred)),
            "f1_macro": float(f1_score(y_cat_val, y_cat_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_cat_val, y_cat_pred, average="weighted", zero_division=0)),
        },
        "subcategory": {
            "accuracy": float(accuracy_score(y_sub_val, y_sub_pred)),
            "f1_macro": float(f1_score(y_sub_val, y_sub_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_sub_val, y_sub_pred, average="weighted", zero_division=0)),
            "top3_accuracy": float(top3_sub) if top3_sub is not None else None,
        },
        "rare_classes": {
            "category": _rare_classes(Counter(y_cat)),
            "subcategory": _rare_classes(Counter(y_sub)),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = settings.artifacts_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cleaned_training_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nMetrics saved: {out_path}")


if __name__ == "__main__":
    main()

