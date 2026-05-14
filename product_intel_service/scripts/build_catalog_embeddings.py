"""
Construit les embeddings sentence-transformers pour tout le catalogue global
et les sauvegarde dans artifacts/embeddings/catalog_embeddings.npz.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.logging import get_logger
from app.repositories.local_catalog_repository import LocalCatalogRepository
from app.services.embedding_service import EmbeddingService

logger = get_logger("build_catalog_embeddings")


def main() -> None:
    logger.info("event=embeddings_build_script_started")
    emb = EmbeddingService()
    repo = LocalCatalogRepository(emb)
    repo.build_and_save_embeddings()
    logger.info("event=embeddings_build_script_finished")
    print("OK: embeddings générés.")


if __name__ == "__main__":
    main()
