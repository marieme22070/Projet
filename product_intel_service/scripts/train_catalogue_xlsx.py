"""
Entraîne les classifieurs à partir **uniquement** de ``catalogue_ai_dataset_final.xlsx`` (ou équivalent).

Format supporté (bilingue, sans categories.json / subcategories.json) :
  - ``Nom (FR)``, ``Nom (AR)``, ``Catégorie``, ``Catégorie (AR)``

La taxonomie (IDs + libellés FR/AR) est **embarquée** dans les fichiers joblib ; l'API /classify
expose ``predicted_category_name_ar`` / ``category_name_ar`` dans les candidats lorsque disponible.

Par défaut, **seule la catégorie** est entraînée (pas de modèle sous-catégorie). Pour aussi entraîner
la sous-catégorie : ``--train-subcategory`` ou ``PRODUCT_INTEL_TRAIN_CATEGORY_ONLY=0``.

Usage:
  cd product_intel_service
  pip install -r requirements.txt
  python scripts/train_catalogue_xlsx.py
  python scripts/train_catalogue_xlsx.py --xlsx "C:\\chemin\\fichier.xlsx"

Variables utiles:
  PRODUCT_INTEL_TRAIN_PROFILE=full       # Random Forest côté catégorie (défaut dans ce script)
  PRODUCT_INTEL_TRAIN_CATEGORY_ONLY=1   # 0 = entraîner aussi la sous-catégorie
  PRODUCT_INTEL_CATALOGUE_XLSX=...      # chemin du .xlsx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _default_catalogue_xlsx(svc_root: Path) -> Path:
    """Chemin par défaut du .xlsx ; ignore un env invalide (ex. ``.`` ou dossier)."""
    env_raw = (os.environ.get("PRODUCT_INTEL_CATALOGUE_XLSX") or "").strip().strip('"')
    if env_raw and env_raw not in (".", ".."):
        cand = Path(env_raw).expanduser()
        try:
            cand = cand.resolve()
        except OSError:
            cand = Path(env_raw).expanduser()
        if cand.is_file():
            return cand
        print(
            f"[train] AVERTISSEMENT: PRODUCT_INTEL_CATALOGUE_XLSX={env_raw!r} "
            "n'est pas un fichier .xlsx valide — recherche locale du défaut.",
            flush=True,
        )
    in_svc = svc_root / "catalogue_ai_dataset_final.xlsx"
    if in_svc.is_file():
        return in_svc.resolve()
    up = svc_root.parent / "catalogue_ai_dataset_final.xlsx"
    if up.is_file():
        return up.resolve()
    return in_svc


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    os.environ.setdefault("PRODUCT_INTEL_TRAIN_PROFILE", "full")
    os.environ.setdefault("PRODUCT_INTEL_EVAL_CONSOLE_LOG", "1")

    svc_root = Path(__file__).resolve().parents[1]
    default_xlsx = _default_catalogue_xlsx(svc_root)

    parser = argparse.ArgumentParser(
        description="Entraînement depuis catalogue Excel bilingue uniquement (pas de JSON taxonomie)."
    )
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=default_xlsx,
        help="Chemin vers le fichier .xlsx",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default="0",
        help='Feuille Excel : index (ex. 0) ou nom. Défaut: "0"',
    )
    parser.add_argument(
        "--train-subcategory",
        action="store_true",
        help="Entraîner aussi le modèle sous-catégorie (sinon catégorie seule, plus rapide).",
    )
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="Ne pas enregistrer de nouvelle entrée dans model_registry.json",
    )
    args = parser.parse_args()

    if args.train_subcategory:
        os.environ["PRODUCT_INTEL_TRAIN_CATEGORY_ONLY"] = "0"
    else:
        os.environ.setdefault("PRODUCT_INTEL_TRAIN_CATEGORY_ONLY", "1")

    from app.config import settings
    from app.services.catalogue_xlsx_dataset import (
        embedded_taxonomy_artifact_extras,
        load_products_from_bilingual_catalogue_xlsx,
    )
    from app.services.model_registry_service import ModelRegistryService
    from app.services.training_service import train_and_save

    sheet: int | str = int(args.sheet) if args.sheet.isdigit() else args.sheet

    xlsx_path = Path(args.xlsx).expanduser()
    try:
        xlsx_path = xlsx_path.resolve()
    except OSError:
        pass
    if not xlsx_path.is_file():
        env_val = os.environ.get("PRODUCT_INTEL_CATALOGUE_XLSX")
        raise SystemExit(
            f"Fichier Excel introuvable: {xlsx_path}\n"
            f"  Utilisez: python scripts/train_catalogue_xlsx.py --xlsx \"chemin\\vers\\fichier.xlsx\"\n"
            f"  Variable PRODUCT_INTEL_CATALOGUE_XLSX actuelle: {env_val!r}\n"
            f"  (une valeur « . » ou un dossier provoque cette erreur — laissez-la vide ou mettez le chemin complet du .xlsx.)"
        )

    products, synthetic_subs, category_display, stats = load_products_from_bilingual_catalogue_xlsx(
        xlsx_path,
        sheet=sheet,
    )
    cat_extras, sub_extras = embedded_taxonomy_artifact_extras(category_display)

    print(json.dumps({"catalogue_xlsx_stats": stats}, ensure_ascii=False, indent=2))

    if len(products) < 5:
        raise SystemExit(
            "Moins de 5 exemples étiquetés après lecture du Excel. "
            "Vérifiez les colonnes Nom (FR/AR) et Catégorie / Catégorie (AR)."
        )

    sub_map_path = settings.artifacts_dir / "models" / "subcategory_to_category.joblib"
    res = train_and_save(
        products=products,
        subcategories=synthetic_subs,
        out_category=settings.category_model_path,
        out_subcategory=settings.subcategory_model_path,
        subcat_to_cat_path=sub_map_path,
        category_artifact_extras=cat_extras,
        sub_artifact_extras=sub_extras,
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

    if not args.skip_registry:
        reg = ModelRegistryService()
        reg.create_version(
            profile=settings.train_profile,
            source=f"catalogue_xlsx_bilingual:{xlsx_path.name}",
            category_model_path=str(settings.category_model_path),
            subcategory_model_path=str(settings.subcategory_model_path),
            set_current=True,
        )


if __name__ == "__main__":
    main()
