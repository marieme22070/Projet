"""
Chargement des fichiers JSON catalogue (catégories, sous-catégories, produits)
ou, à défaut, du fichier Excel autonome (taxonomie embarquée).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.core.exceptions import DataLoadError
from app.core.logging import get_logger
from app.services.catalogue_xlsx_dataset import load_products_from_bilingual_catalogue_xlsx
from app.utils.io_utils import read_json_array

logger = get_logger(__name__)


@dataclass
class CatalogData:
    categories: list[dict[str, Any]]
    subcategories: list[dict[str, Any]]
    products: list[dict[str, Any]]


class DataLoader:
    def __init__(self, data_dir: Any | None = None) -> None:
        self._settings = settings
        if data_dir is not None:
            from pathlib import Path

            self.data_dir = Path(data_dir)
        else:
            self.data_dir = settings.data_dir

    def load_all(self) -> CatalogData:
        c_path = self.data_dir / self._settings.categories_file
        s_path = self.data_dir / self._settings.subcategories_file
        p_path = self.data_dir / self._settings.products_file
        verbose = os.environ.get("PRODUCT_INTEL_EVAL_CONSOLE_LOG", "").lower() in ("1", "true", "yes")
        logger.info("Chargement catalogue depuis %s", self.data_dir)
        t0 = time.perf_counter()
        if verbose:
            print(f"[data] load_all START dir={self.data_dir}", flush=True)

        if not c_path.exists():
            xlsx = self._settings.resolved_catalogue_excel_path
            if xlsx is not None:
                products, synthetic_subcategories, category_display, stats = (
                    load_products_from_bilingual_catalogue_xlsx(xlsx)
                )
                categories: list[dict[str, Any]] = []
                for cid in sorted(category_display.keys()):
                    labels = category_display[int(cid)]
                    categories.append(
                        {
                            "category_id": int(cid),
                            "category_name_fr": labels.get("fr") or "",
                            "category_name_ar": labels.get("ar") or "",
                            "name": labels.get("fr") or labels.get("ar") or "",
                        }
                    )
                dt = time.perf_counter() - t0
                logger.info(
                    "Catalogue chargé depuis Excel (sans categories.json): path=%s categories=%s "
                    "products=%s durée_s=%.2f stats=%s",
                    xlsx,
                    len(categories),
                    len(products),
                    dt,
                    {k: stats[k] for k in ("rows_labeled", "n_categories") if k in stats},
                )
                if verbose:
                    print(
                        f"[data] load_all END excel categories={len(categories)} products={len(products)} "
                        f"durée_s={dt:.2f}",
                        flush=True,
                    )
                return CatalogData(
                    categories=categories,
                    subcategories=synthetic_subcategories,
                    products=products,
                )
            logger.warning(
                "categories.json absent et aucun fichier Excel catalogue résolu — catalogue vide "
                "(définissez PRODUCT_INTEL_CATALOGUE_EXCEL_PATH ou placez catalogue_ai_dataset_final.xlsx "
                "à la racine du service)."
            )
            return CatalogData(categories=[], subcategories=[], products=[])

        try:
            categories = read_json_array(c_path)
            subcategories = read_json_array(s_path)
            products = read_json_array(p_path)
        except DataLoadError:
            raise
        except Exception as e:  # pragma: no cover
            raise DataLoadError(f"Erreur lecture JSON: {e}") from e
        dt = time.perf_counter() - t0
        logger.info(
            "Catalogue chargé: categories=%s subcategories=%s products=%s durée_s=%.2f",
            len(categories),
            len(subcategories),
            len(products),
            dt,
        )
        if verbose:
            print(
                f"[data] load_all END categories={len(categories)} subcategories={len(subcategories)} "
                f"products={len(products)} durée_s={dt:.2f}",
                flush=True,
            )
        return CatalogData(categories=categories, subcategories=subcategories, products=products)

    def load_taxonomy(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Charge uniquement catégories et sous-catégories (ex. entraînement depuis Excel)."""
        c_path = self.data_dir / self._settings.categories_file
        s_path = self.data_dir / self._settings.subcategories_file
        if not c_path.exists():
            xlsx = self._settings.resolved_catalogue_excel_path
            if xlsx is None:
                raise DataLoadError(
                    "Taxonomie introuvable: pas de categories.json ni de fichier Excel catalogue."
                )
            _, synthetic_subcategories, category_display, _ = load_products_from_bilingual_catalogue_xlsx(xlsx)
            categories: list[dict[str, Any]] = []
            for cid in sorted(category_display.keys()):
                labels = category_display[int(cid)]
                categories.append(
                    {
                        "category_id": int(cid),
                        "category_name_fr": labels.get("fr") or "",
                        "category_name_ar": labels.get("ar") or "",
                        "name": labels.get("fr") or labels.get("ar") or "",
                    }
                )
            logger.info(
                "Taxonomie chargée depuis Excel: categories=%s subcategories=%s",
                len(categories),
                len(synthetic_subcategories),
            )
            return categories, synthetic_subcategories
        categories = read_json_array(c_path)
        subcategories = read_json_array(s_path)
        logger.info(
            "Taxonomie chargée: categories=%s subcategories=%s",
            len(categories),
            len(subcategories),
        )
        return categories, subcategories
