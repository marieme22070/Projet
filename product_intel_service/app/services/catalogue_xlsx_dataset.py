"""
Chargement d'un jeu d'entraînement depuis un fichier Excel catalogue.

- Mode JSON : taxonomie résolue via categories.json / subcategories.json.
- Mode autonome : colonnes bilingues → IDs internes et taxonomie embarquée dans les artefacts.

Attendu pour les colonnes **catégorie** :
  * FR : libellés officiels (ex. Jus, Lait, Yaourt, Soin visage / …) — jamais un nom de produit ou marque.
  * AR : traduction du libellé FR uniquement (pas de marque à la place de la catégorie).
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.exceptions import DataLoadError
from app.core.logging import get_logger
from app.services.classification_sanity import is_bad_category_label, strip_bad_label_components
from app.services.feature_builder import build_training_text

logger = get_logger(__name__)


def fold_header(h: Any) -> str:
    s = str(h).strip().lower().replace("\n", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    for ch in " -./\\":
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def _column_lookup(columns: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in columns:
        k = fold_header(col)
        if k and k not in out:
            out[k] = col
    return out


def _cell_str(row: pd.Series, col: Any | None) -> str:
    if col is None:
        return ""
    v = row.get(col)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip()


def _cell_int(row: pd.Series, col: Any | None) -> int | None:
    if col is None:
        return None
    v = row.get(col)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            return int(v)
        except (ValueError, OverflowError):
            return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s.replace(",", ".")))
    except ValueError:
        return None


def _norm_label(v: str) -> str:
    return v.strip().lower()


def _audit_excel_category_columns(
    df: pd.DataFrame,
    col_cat_fr: Any,
    col_cat_ar: Any | None,
) -> None:
    """
    Contrôle léger : la colonne catégorie doit contenir la taxonomie (liste type capture d’écran),
    pas des marques (ex. الصفا). Si des jetons bloqués apparaissent, la colonne détectée est peut‑être
    la mauvaise (ex. « rayon » au lieu de « categorie_fr »).
    """
    bad_fr: list[str] = []
    bad_ar: list[str] = []
    distinct_fr: list[str] = []
    for v in df[col_cat_fr].dropna().unique():
        raw = str(v).strip()
        if not raw:
            continue
        distinct_fr.append(raw[:200])
        if is_bad_category_label(raw, None):
            bad_fr.append(raw[:200])
    if col_cat_ar is not None:
        for v in df[col_cat_ar].dropna().unique():
            raw = str(v).strip()
            if not raw:
                continue
            if is_bad_category_label(None, raw):
                bad_ar.append(raw[:200])
    distinct_fr.sort()
    logger.info(
        "catalogue_xlsx category_audit distinct_fr=%s sample=%s",
        len(distinct_fr),
        distinct_fr[:20],
    )
    if bad_fr or bad_ar:
        logger.warning(
            "catalogue_xlsx category_audit BLOCKED_VALUES_IN_EXCEL "
            "bad_fr=%s bad_ar=%s — le fichier ne devrait pas contenir de marque en colonne catégorie ; "
            "vérifiez l’en-tête de colonne (categorie / category_fr / categorie_ar).",
            bad_fr[:40],
            bad_ar[:40],
        )
    else:
        logger.info("catalogue_xlsx category_audit ok (aucun jeton catégorie interdit dans les colonnes FR/AR)")


def build_taxonomy_maps(
    categories: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    cat_by_name: dict[str, int] = {}
    for c in categories:
        cid = c.get("category_id")
        if cid is None:
            continue
        for key in ("category_name", "category_name_fr", "category_name_ar", "name"):
            n = _norm_label(str(c.get(key) or ""))
            if n:
                cat_by_name[n] = int(cid)

    sub_by_name: dict[str, tuple[int, int]] = {}
    for s in subcategories:
        sid = s.get("subcategory_id")
        cid = s.get("category_id")
        if sid is None or cid is None:
            continue
        for key in ("subcategory_name", "subcategory_name_fr", "subcategory_name_ar", "name"):
            n = _norm_label(str(s.get(key) or ""))
            if n:
                sub_by_name[n] = (int(sid), int(cid))
    return cat_by_name, sub_by_name


def load_products_from_catalogue_xlsx(
    path: Path | str,
    categories: list[dict[str, Any]],
    subcategories: list[dict[str, Any]],
    *,
    sheet: int | str = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Fichier Excel introuvable: {path}")

    try:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    except ImportError as e:
        raise DataLoadError("Lecture .xlsx impossible : installez openpyxl (pip install openpyxl).") from e
    except Exception as e:
        raise DataLoadError(f"Erreur lecture Excel {path}: {e}") from e

    if df.empty:
        raise DataLoadError(f"Aucune ligne dans {path}")

    lookup = _column_lookup(list(df.columns))
    cat_by_name, sub_by_name = build_taxonomy_maps(categories, subcategories)

    def pick(*candidates: str) -> Any | None:
        for c in candidates:
            col = lookup.get(c)
            if col is not None:
                return col
        return None

    col_name = pick(
        "name",
        "nom",
        "designation",
        "titre",
        "libelle",
        "title",
        "product_name",
        "nom_article",
        "designation_fr",
    )
    col_cat_id = pick("category_id", "categorie_id", "id_categorie")
    col_sub_id = pick("subcategory_id", "sous_categorie_id", "id_sous_categorie")
    col_cat_name = pick(
        "categorie_fr",
        "category_fr",
        "nom_categorie",
        "categorie",
        "category",
        "rayon",
        "famille",
    )
    col_sub_name = pick(
        "sous_categorie",
        "subcategory",
        "sous_rayon",
        "nom_sous_categorie",
    )
    col_desc = pick("description", "desc", "description_fr", "details", "libelle_long")
    col_nom_fr = pick("nom_fr", "name_fr", "libelle_fr")
    col_nom_ar = pick("nom_ar", "name_ar", "libelle_ar")
    col_text = pick("text_input", "texte_entrainement", "training_text")
    col_cat_ar = pick("categorie_ar", "category_ar", "nom_categorie_ar")

    products: list[dict[str, Any]] = []
    skipped_no_label = 0
    skipped_empty_text = 0
    skipped_no_name = 0

    for i, row in df.iterrows():
        text_direct = _cell_str(row, col_text)
        name_val = _cell_str(row, col_name) or _cell_str(row, col_nom_fr) or _cell_str(row, col_nom_ar)
        cid = _cell_int(row, col_cat_id)
        sid = _cell_int(row, col_sub_id)
        if cid is None:
            cn = _norm_label(_cell_str(row, col_cat_name))
            if cn and cn in cat_by_name:
                cid = cat_by_name[cn]
        if sid is None:
            sn = _norm_label(_cell_str(row, col_sub_name))
            if sn and sn in sub_by_name:
                sid, pc = sub_by_name[sn]
                if cid is None:
                    cid = pc
        if cid is None or sid is None:
            skipped_no_label += 1
            continue
        if not name_val and not text_direct:
            skipped_no_name += 1
            continue

        row_dict: dict[str, Any] = {
            "nom_fr": _cell_str(row, col_nom_fr) or name_val,
            "nom_ar": _cell_str(row, col_nom_ar),
            "description": _cell_str(row, col_desc),
            "name": name_val or text_direct[:300],
            "name_fr": _cell_str(row, col_nom_fr) or name_val,
            "category_fr": _cell_str(row, col_cat_name) if col_cat_name else "",
            "category_ar": _cell_str(row, col_cat_ar) if col_cat_ar else "",
        }
        text_input = text_direct or build_training_text(row_dict)
        if not text_input or len(text_input.split()) < 1:
            skipped_empty_text += 1
            continue

        rid = 9_600_000 + int(i)
        products.append(
            {
                "product_id": rid,
                "name": name_val or text_direct[:300],
                "name_fr": row_dict.get("name_fr"),
                "description": row_dict.get("description"),
                "description_fr": row_dict.get("description"),
                "text_input": text_input,
                "category_id": int(cid),
                "subcategory_id": int(sid),
            }
        )

    stats: dict[str, Any] = {
        "path": str(path),
        "sheet": sheet,
        "rows_excel": int(len(df)),
        "rows_labeled": len(products),
        "skipped_no_category_subcategory": skipped_no_label,
        "skipped_empty_text": skipped_empty_text,
        "skipped_no_name": skipped_no_name,
    }
    logger.info(
        "catalogue_xlsx loaded path=%s labeled=%s skipped_label=%s",
        str(path),
        len(products),
        skipped_no_label,
    )
    return products, stats


def _pick_col(lookup: dict[str, Any], candidates: tuple[str, ...]) -> Any | None:
    for c in candidates:
        col = lookup.get(c)
        if col is not None:
            return col
    return None


def load_products_from_bilingual_catalogue_xlsx(
    path: Path | str,
    *,
    sheet: int | str = 0,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[int, dict[str, str]],
    dict[str, Any],
]:
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Fichier Excel introuvable: {path}")

    try:
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    except ImportError as e:
        raise DataLoadError("Lecture .xlsx impossible : installez openpyxl (pip install openpyxl).") from e
    except Exception as e:
        raise DataLoadError(f"Erreur lecture Excel {path}: {e}") from e

    if df.empty:
        raise DataLoadError(f"Aucune ligne dans {path}")

    lookup = _column_lookup(list(df.columns))
    col_nom_fr = _pick_col(
        lookup,
        (
            "nom_(fr)",
            "nom_fr",
            "name_fr",
            "designation_fr",
            "libelle_fr",
            "titre_fr",
            "designation",
            "name",
            "nom",
            "libelle",
            "titre",
        ),
    )
    col_nom_ar = _pick_col(
        lookup,
        (
            "nom_(ar)",
            "nom_ar",
            "name_ar",
            "designation_ar",
            "libelle_ar",
            "titre_ar",
        ),
    )
    col_cat_fr = _pick_col(
        lookup,
        (
            "categorie_fr",
            "category_fr",
            "nom_categorie",
            "categorie",
            "category",
            "rayon",
            "famille",
        ),
    )
    col_cat_ar = _pick_col(
        lookup,
        (
            "categorie_(ar)",
            "categorie_ar",
            "category_ar",
            "nom_categorie_ar",
        ),
    )
    col_desc = _pick_col(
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
    col_desc_ar = _pick_col(
        lookup,
        (
            "description_ar",
            "description_(ar)",
        ),
    )

    if col_cat_fr is None:
        raise DataLoadError("Colonne catégorie (FR) introuvable. En-têtes : " f"{list(df.columns)!r}")
    if col_nom_fr is None and col_nom_ar is None:
        raise DataLoadError("Colonnes nom FR/AR introuvables. En-têtes : " f"{list(df.columns)!r}")

    _audit_excel_category_columns(df, col_cat_fr, col_cat_ar)

    # Clé taxonomie sur libellés **sanitisés** (même catégorie FR + marque en colonne AR → un seul ID).
    pair_to_display: dict[tuple[str, str], dict[str, str]] = {}
    for _, row in df.iterrows():
        fr_raw = _cell_str(row, col_cat_fr)
        ar_raw = _cell_str(row, col_cat_ar) if col_cat_ar else ""
        fr_s, ar_s = strip_bad_label_components(fr_raw, ar_raw or None)
        fr = _norm_label(fr_s)
        ar = _norm_label(ar_s) if ar_s else ""
        if not fr and not ar:
            continue
        key = (fr, ar)
        if key not in pair_to_display:
            pair_to_display[key] = {"fr": fr_s or "", "ar": (ar_s or "") if ar_s else ""}
        else:
            prev = pair_to_display[key]
            if len((fr_s or "")) > len(prev.get("fr") or ""):
                prev["fr"] = fr_s or prev.get("fr") or ""
            if ar_s and len(ar_s) > len(prev.get("ar") or ""):
                prev["ar"] = ar_s

    sorted_pairs = sorted(pair_to_display.keys(), key=lambda t: (t[0], t[1]))
    if not sorted_pairs:
        raise DataLoadError("Aucune catégorie non vide dans le fichier.")

    cat_key_to_id: dict[tuple[str, str], int] = {p: idx + 1 for idx, p in enumerate(sorted_pairs)}
    category_display: dict[int, dict[str, str]] = {cat_key_to_id[p]: dict(pair_to_display[p]) for p in sorted_pairs}
    stripped = 0
    for _cid, disp in category_display.items():
        fr0 = disp.get("fr") or ""
        ar0 = disp.get("ar") or ""
        fr_s, ar_s = strip_bad_label_components(fr0, ar0 or None)
        disp["fr"] = fr_s
        disp["ar"] = ar_s if ar_s is not None else ""
        if (fr0, ar0) != (disp["fr"], disp["ar"]):
            stripped += 1
    if stripped:
        logger.warning(
            "catalogue_xlsx taxonomy_labels_sanitized n=%s (marques / tokens interdits retirés des libellés)",
            stripped,
        )

    synthetic_subcategories = [{"subcategory_id": cid, "category_id": cid} for cid in sorted(category_display.keys())]

    products: list[dict[str, Any]] = []
    skipped_no_cat = 0
    skipped_no_name = 0
    skipped_empty_text = 0

    for i, row in df.iterrows():
        nom_fr = _cell_str(row, col_nom_fr)
        nom_ar = _cell_str(row, col_nom_ar) if col_nom_ar else ""
        desc_fr = _cell_str(row, col_desc) if col_desc else ""
        desc_ar = _cell_str(row, col_desc_ar) if col_desc_ar else ""
        cr = _cell_str(row, col_cat_fr)
        araw = _cell_str(row, col_cat_ar) if col_cat_ar else ""
        c_fr_s, c_ar_s = strip_bad_label_components(cr, araw or None)
        c_fr = _norm_label(c_fr_s)
        c_ar = _norm_label(c_ar_s) if c_ar_s else ""
        if not c_fr and not c_ar:
            skipped_no_cat += 1
            continue
        key = (c_fr, c_ar)
        cid = cat_key_to_id.get(key)
        if cid is None:
            skipped_no_cat += 1
            continue
        if not nom_fr and not nom_ar:
            skipped_no_name += 1
            continue

        row_dict: dict[str, Any] = {
            "nom_fr": nom_fr,
            "nom_ar": nom_ar,
            "description": desc_fr or desc_ar,
            "name": nom_fr or nom_ar,
            "name_fr": nom_fr,
            "description_fr": desc_fr,
            "category_fr": _cell_str(row, col_cat_fr),
            "category_ar": _cell_str(row, col_cat_ar) if col_cat_ar else "",
        }
        text_input = build_training_text(row_dict)
        if not text_input or len(text_input.split()) < 1:
            skipped_empty_text += 1
            continue

        rid = 9_700_000 + int(i)
        desc_combined = (desc_fr + " " + desc_ar).strip() or None
        products.append(
            {
                "product_id": rid,
                "name": nom_fr or nom_ar,
                "name_fr": nom_fr or None,
                "description": desc_combined,
                "description_fr": desc_fr or None,
                "text_input": text_input,
                "category_id": int(cid),
                "subcategory_id": int(cid),
            }
        )

    stats: dict[str, Any] = {
        "path": str(path),
        "sheet": sheet,
        "mode": "bilingual_embedded_taxonomy",
        "rows_excel": int(len(df)),
        "rows_labeled": len(products),
        "n_categories": len(category_display),
        "skipped_no_category": skipped_no_cat,
        "skipped_no_name": skipped_no_name,
        "skipped_empty_text": skipped_empty_text,
        "columns_detected": {
            "nom_fr": col_nom_fr,
            "nom_ar": col_nom_ar,
            "description_fr": col_desc,
            "description_ar": col_desc_ar,
            "categorie_fr": col_cat_fr,
            "categorie_ar": col_cat_ar,
        },
    }
    logger.info(
        "bilingual catalogue_xlsx path=%s products=%s categories=%s",
        str(path),
        len(products),
        len(category_display),
    )
    return products, synthetic_subcategories, category_display, stats


def embedded_taxonomy_artifact_extras(
    category_display: dict[int, dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    subcats_by_category: dict[int, list[int]] = {int(cid): [int(cid)] for cid in category_display}
    sub_display = {int(cid): dict(labels) for cid, labels in category_display.items()}
    cat_extras: dict[str, Any] = {
        "taxonomy_source": "embedded",
        "category_display": {int(k): dict(v) for k, v in category_display.items()},
    }
    sub_extras: dict[str, Any] = {
        "taxonomy_source": "embedded",
        "subcategory_display": sub_display,
        "subcats_by_category": subcats_by_category,
    }
    return cat_extras, sub_extras
