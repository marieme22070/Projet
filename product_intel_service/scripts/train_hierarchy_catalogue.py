"""
Entraîne le bundle hiérarchique (parent → catégorie + sous-catégorie heuristique) depuis un Excel.

Colonnes typiques :
  - Nom (FR/AR), Description (FR/AR optionnel)
  - Parent catégorie (FR/AR) ou laisse vide → regroupé sous __general__
  - Catégorie (FR/AR)

Sortie : artifacts/models/hierarchy_product_bundle.joblib

Optionnel :
  - artifacts/hierarchy_synonyms.json : {\"synonyme\": \"canonique\", ...}
  - PRODUCT_INTEL_HIERARCHY_USE_XGB=1 si xgboost installé

Usage:
  python scripts/train_hierarchy_catalogue.py --xlsx chemin/fichier.xlsx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    os.environ.setdefault("PRODUCT_INTEL_EVAL_CONSOLE_LOG", "1")

    from app.config import settings
    from app.services.hierarchy_excel_loader import load_hierarchy_catalogue_xlsx
    from app.services.hierarchical_product_classifier import train_hierarchy_bundle

    svc_root = Path(__file__).resolve().parents[1]
    env_xlsx = (os.environ.get("PRODUCT_INTEL_HIERARCHY_XLSX") or "").strip()
    if env_xlsx:
        default_xlsx = Path(env_xlsx).expanduser()
    elif (svc_root / "catalogue_ai_dataset_final.xlsx").is_file():
        default_xlsx = svc_root / "catalogue_ai_dataset_final.xlsx"
    else:
        default_xlsx = svc_root / "catalogue_ai_dataset_final.xlsx"

    parser = argparse.ArgumentParser(description="Entraînement classifieur hiérarchique produit.")
    parser.add_argument("--xlsx", type=Path, default=default_xlsx)
    parser.add_argument("--sheet", type=str, default="0")
    parser.add_argument("--out", type=Path, default=None, help="Chemin sortie joblib")
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()

    xlsx = args.xlsx.expanduser()
    if not xlsx.is_file():
        raise SystemExit(f"Fichier introuvable: {xlsx}")

    sheet: int | str = int(args.sheet) if args.sheet.isdigit() else args.sheet
    rows, stats = load_hierarchy_catalogue_xlsx(
        xlsx,
        sheet=sheet,
        deduplicate=not args.no_dedup,
    )
    print(json.dumps({"hierarchy_load_stats": stats}, ensure_ascii=False, indent=2))
    if len(rows) < 10:
        raise SystemExit("Moins de 10 lignes après chargement — ajoutez parent/catégorie/description dans l’Excel.")

    out = args.out or settings.hierarchy_model_bundle_path
    bundle = train_hierarchy_bundle(rows, out_path=out)
    print(
        json.dumps(
            {
                "out": str(out),
                "parent_model": bundle.get("parent_model"),
                "category_model": bundle.get("category_model"),
                "parent_val_accuracy": bundle.get("parent_val_accuracy"),
                "category_val_accuracy": bundle.get("category_val_accuracy"),
                "n_train": bundle.get("n_train"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("Redémarrez uvicorn pour charger POST /predict-category.")


if __name__ == "__main__":
    main()
