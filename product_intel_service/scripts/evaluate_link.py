"""
Évalue la liaison sur N produits du catalogue (auto-match attendu : même product_id).

Métriques :
  - comptage decision (auto_link / audit / draft)
  - parmi auto_link : correct vs faux vs precision = correct / total_auto_link
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.embedding_service import EmbeddingService
from app.repositories.local_catalog_repository import LocalCatalogRepository
from app.services.linker_service import LinkerService


def _provider_from_catalog_product(p: dict[str, Any]) -> dict[str, Any]:
    """Simule un produit fournisseur à partir d'une ligne catalogue (vérité = product_id)."""
    return {
        "name": p.get("name"),
        "description": p.get("description"),
        "name_fr": p.get("name_fr"),
        "description_fr": p.get("description_fr"),
        "pack_name": p.get("pack_name"),
        "selling_price": p.get("selling_price"),
        "supplier_name": p.get("supplier_name"),
        "supplier_code": p.get("supplier_code"),
        "category_id": p.get("category_id"),
    }


def main() -> None:
    n = 50
    seed = 42
    emb = EmbeddingService()
    repo = LocalCatalogRepository(emb)
    repo.load_products()
    repo.ensure_embeddings()
    linker = LinkerService(repo, emb)

    all_ids = list(repo._product_by_id.keys())
    if len(all_ids) < n:
        sample_ids = all_ids
    else:
        rng = random.Random(seed)
        sample_ids = rng.sample(all_ids, n)

    counts: dict[str, int] = {"auto_link": 0, "audit": 0, "draft": 0}
    auto_correct = 0
    auto_wrong = 0
    details: list[dict[str, Any]] = []

    for pid in sample_ids:
        p = repo._product_by_id[pid]
        prov = _provider_from_catalog_product(p)
        dec = linker.link(prov, top_k=5)
        true_id = int(p["product_id"])
        best = dec.best_match
        best_id = int(best["product_id"]) if best else None
        best_score = float(best["score"]) if best else None
        ok = best_id == true_id

        counts[dec.decision] = counts.get(dec.decision, 0) + 1
        if dec.decision == "auto_link":
            if ok:
                auto_correct += 1
            else:
                auto_wrong += 1

        details.append(
            {
                "expected_product_id": true_id,
                "decision": dec.decision,
                "best_product_id": best_id,
                "best_score": best_score,
                "correct_match": bool(ok and dec.decision == "auto_link"),
                "input_name": (prov.get("name") or prov.get("name_fr") or "")[:120],
            }
        )

    total_auto = counts["auto_link"]
    precision = (auto_correct / total_auto) if total_auto else None

    report = {
        "sample_size": len(sample_ids),
        "seed": seed,
        "counts_by_decision": counts,
        "auto_link_correct": auto_correct,
        "auto_link_wrong": auto_wrong,
        "precision_auto_link": precision,
        "details": details,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
