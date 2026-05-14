"""
Entraîne les classifieurs catégorie / sous-catégorie à partir de products.json
et persiste les artefacts joblib dans artifacts/models/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.data_loader import DataLoader
from app.services.feature_builder import build_training_text
from app.services.training_dataset_loader import TrainingDatasetLoader
from app.services.training_service import train_and_save


def _norm(v: Any) -> str:
    return str(v or "").strip().lower()


def _products_from_cleaned_dataset(
    categories: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    loader = TrainingDatasetLoader()
    rows = loader.load_cleaned_products()

    cat_by_name: dict[str, int] = {}
    for c in categories:
        cid = c.get("category_id")
        if cid is None:
            continue
        for key in ("category_name", "category_name_fr", "category_name_ar", "name"):
            n = _norm(c.get(key))
            if n:
                cat_by_name[n] = int(cid)

    sub_by_name: dict[str, tuple[int, int]] = {}
    for s in subcategories:
        sid = s.get("subcategory_id")
        cid = s.get("category_id")
        if sid is None or cid is None:
            continue
        for key in ("subcategory_name", "subcategory_name_fr", "subcategory_name_ar", "name"):
            n = _norm(s.get(key))
            if n:
                sub_by_name[n] = (int(sid), int(cid))

    products: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        cat_name = _norm(row.get("nom_categorie"))
        sub_name = _norm(row.get("sous_categorie"))
        cid = cat_by_name.get(cat_name)
        sub_info = sub_by_name.get(sub_name)
        if cid is None and sub_info is not None:
            cid = int(sub_info[1])
        sid = int(sub_info[0]) if sub_info is not None else None
        if cid is None or sid is None:
            continue
        products.append(
            {
                "product_id": int(row.get("id") or row.get("product_id") or (9_900_000 + i)),
                "name": row.get("nom_ar") or row.get("nom_fr"),
                "name_fr": row.get("nom_fr"),
                "description": row.get("description"),
                "description_fr": row.get("description"),
                "text_input": row.get("text_input") or build_training_text(row),
                "category_id": int(cid),
                "subcategory_id": int(sid),
            }
        )
    return products


def main() -> None:
    os.environ.setdefault("PRODUCT_INTEL_EVAL_CONSOLE_LOG", "1")
    loader = DataLoader()
    data = loader.load_all()
    products = data.products
    dataset_path = settings.train_dataset_resolved_path
    if dataset_path.exists():
        mapped = _products_from_cleaned_dataset(data.categories, data.subcategories)
        if mapped:
            products = mapped
    print(
        json.dumps(
            {
                "train_dataset_path": str(dataset_path),
                "train_products_used": len(products),
                "catalog_products_available": len(data.products),
            },
            ensure_ascii=False,
        )
    )
    sub_map_path = settings.artifacts_dir / "models" / "subcategory_to_category.joblib"
    res = train_and_save(
        products=products,
        subcategories=data.subcategories,
        out_category=settings.category_model_path,
        out_subcategory=settings.subcategory_model_path,
        subcat_to_cat_path=sub_map_path,
    )
    print(
        json.dumps(
            {
                "category": res.category_metrics,
                "subcategory": res.subcategory_metrics,
                "cv": res.cv_category,
                "model_comparison": res.model_comparison,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
