"""
Ré-exécute l'entraînement hold-out + métriques sklearn (accuracy, rapport, top-3)
sans écrire les joblib — utile pour mesurer rapidement après changement de features.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.services.data_loader import DataLoader
from app.services.training_service import train_and_save


def main() -> None:
    loader = DataLoader()
    data = loader.load_all()
    res = train_and_save(
        products=data.products,
        subcategories=data.subcategories,
        out_category=settings.category_model_path,
        out_subcategory=settings.subcategory_model_path,
        subcat_to_cat_path=None,
        save_artifacts=False,
    )
    print("\n=== Résumé JSON (validation) ===")
    print(
        json.dumps(
            {
                "category": {
                    "accuracy": res.category_metrics.get("accuracy"),
                    "top3_accuracy": res.category_metrics.get("top3_accuracy"),
                    "f1_weighted": res.category_metrics.get("f1_weighted"),
                },
                "subcategory": {
                    "accuracy": res.subcategory_metrics.get("accuracy"),
                    "top3_accuracy": res.subcategory_metrics.get("top3_accuracy"),
                    "f1_weighted": res.subcategory_metrics.get("f1_weighted"),
                },
                "cv_category": res.cv_category,
                "model_comparison": res.model_comparison,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
