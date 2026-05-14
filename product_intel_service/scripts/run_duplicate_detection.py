"""
Exécute la détection de doublons (UMAP + HDBSCAN + paires cosinus) en local
et affiche un résumé JSON sur stdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.repositories.local_catalog_repository import LocalCatalogRepository
from app.services.duplicate_service import DuplicateDetectionService
from app.services.embedding_service import EmbeddingService


def main() -> None:
    emb = EmbeddingService()
    repo = LocalCatalogRepository(emb)
    svc = DuplicateDetectionService(repo)
    out = svc.run()
    preview = {**out, "candidate_pairs": out["candidate_pairs"][:20]}
    print(json.dumps(preview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
