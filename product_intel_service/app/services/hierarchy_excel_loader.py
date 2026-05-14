"""
Charge un Excel pour classification hiérarchique : nom, description, parent, catégorie (FR/AR optionnel).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.exceptions import DataLoadError
from app.core.logging import get_logger
from app.services.catalogue_xlsx_dataset import _cell_str, _column_lookup, fold_header
from app.services.hierarchy_text import deduplication_key

logger = get_logger(__name__)


@dataclass
class HierarchyProductRow:
    name_fr: str
    name_ar: str
    description_fr: str
    description_ar: str
    parent_fr: str
    parent_ar: str
    category_fr: str
    category_ar: str


def _pick(lookup: dict[str, Any], candidates: tuple[str, ...]) -> Any | None:
    for c in candidates:
        col = lookup.get(c)
        if col is not None:
            return col
    return None


def load_hierarchy_catalogue_xlsx(
    path: Any,
    *,
    sheet: int | str = 0,
    deduplicate: bool = True,
) -> tuple[list[HierarchyProductRow], dict[str, Any]]:
    path = path if isinstance(path, Path) else Path(path)
    if not path.is_file():
        raise DataLoadError(f"Fichier Excel introuvable: {path}")

    try:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    except ImportError as e:
        raise DataLoadError("Installez openpyxl pour lire les .xlsx.") from e
    except Exception as e:
        raise DataLoadError(f"Erreur lecture Excel: {e}") from e

    if df.empty:
        raise DataLoadError("Fichier vide.")

    lookup = _column_lookup(list(df.columns))
    col_nom_fr = _pick(
        lookup,
        (
            "nom_(fr)",
            "nom_fr",
            "name_fr",
            "nom_produit",
            "designation",
            "libelle",
            "name",
            "nom",
            "product_name",
        ),
    )
    col_nom_ar = _pick(lookup, ("nom_(ar)", "nom_ar", "name_ar", "libelle_ar"))
    col_desc = _pick(
        lookup,
        (
            "description",
            "desc",
            "description_fr",
            "description_(fr)",
            "details",
            "libelle_long",
        ),
    )
    col_desc_ar = _pick(lookup, ("description_ar", "description_(ar)"))
    col_parent_fr = _pick(
        lookup,
        (
            "parent_categorie",
            "categorie_parent",
            "parent",
            "rayon",
            "famille",
            "parent_(fr)",
            "categorie_principale",
            "grand_rayon",
        ),
    )
    col_parent_ar = _pick(
        lookup,
        ("parent_categorie_ar", "categorie_parent_ar", "parent_(ar)", "parent_ar"),
    )
    col_cat_fr = _pick(
        lookup,
        (
            "categorie",
            "category",
            "nom_categorie",
            "sous_rayon",
            "categorie_fr",
            "categorie_(fr)",
        ),
    )
    col_cat_ar = _pick(
        lookup,
        ("categorie_(ar)", "categorie_ar", "category_ar", "nom_categorie_ar"),
    )

    if col_nom_fr is None and col_nom_ar is None:
        raise DataLoadError(f"Colonne nom produit introuvable. En-têtes: {list(df.columns)!r}")
    if col_cat_fr is None and col_cat_ar is None:
        raise DataLoadError(f"Colonne catégorie introuvable. En-têtes: {list(df.columns)!r}")

    rows: list[HierarchyProductRow] = []
    seen_keys: set[str] = set()
    skipped_dup = 0
    skipped_empty = 0

    for _, r in df.iterrows():
        nf = _cell_str(r, col_nom_fr)
        na = _cell_str(r, col_nom_ar)
        if not nf and not na:
            skipped_empty += 1
            continue
        df_ = _cell_str(r, col_desc)
        da_ = _cell_str(r, col_desc_ar)
        pf = _cell_str(r, col_parent_fr)
        pa = _cell_str(r, col_parent_ar)
        cf = _cell_str(r, col_cat_fr)
        ca = _cell_str(r, col_cat_ar)
        if not cf and not ca:
            skipped_empty += 1
            continue
        if not pf and not pa:
            pf = "__general__"

        row = HierarchyProductRow(
            name_fr=nf,
            name_ar=na,
            description_fr=df_,
            description_ar=da_,
            parent_fr=pf,
            parent_ar=pa,
            category_fr=cf,
            category_ar=ca,
        )
        if deduplicate:
            k = deduplication_key(nf, df_, pf, cf)
            if k in seen_keys:
                skipped_dup += 1
                continue
            seen_keys.add(k)
        rows.append(row)

    stats = {
        "path": str(path),
        "sheet": sheet,
        "rows_excel": int(len(df)),
        "rows_kept": len(rows),
        "skipped_empty": skipped_empty,
        "skipped_duplicates": skipped_dup,
        "columns_mapped": {
            "nom_fr": col_nom_fr,
            "nom_ar": col_nom_ar,
            "description": col_desc,
            "description_ar": col_desc_ar,
            "parent_fr": col_parent_fr,
            "parent_ar": col_parent_ar,
            "categorie_fr": col_cat_fr,
            "categorie_ar": col_cat_ar,
        },
    }
    logger.info("hierarchy_excel rows=%s", len(rows))
    return rows, stats
