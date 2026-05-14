"""
Analyse rapide des libellés de catégorie dans catalogue_ai_dataset_final.xlsx (ou --xlsx).

Affiche des groupes de libellés proches (RapidFuzz) pour décider de fusions manuelles.
Ne modifie pas le fichier Excel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=Path, default=root / "catalogue_ai_dataset_final.xlsx")
    parser.add_argument("--cutoff", type=int, default=88)
    args = parser.parse_args()

    from app.services.catalogue_xlsx_dataset import load_products_from_bilingual_catalogue_xlsx
    from app.services.taxonomy_cleaner import suggest_category_merge_groups

    _, _, display, stats = load_products_from_bilingual_catalogue_xlsx(args.xlsx)
    labels = sorted({(v.get("fr") or "").strip() for v in display.values() if (v.get("fr") or "").strip()})
    groups = suggest_category_merge_groups(labels, score_cutoff=args.cutoff)
    multi = [g for g in groups if len(g) > 1]
    print(json.dumps({"stats": stats, "merge_suggestions": multi, "n_groups_multi": len(multi)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
