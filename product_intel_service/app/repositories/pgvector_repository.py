"""
Interface repository compatible pgvector (extension future côté Laravel / PostgreSQL).

Cette V1 fournit la structure et des stubs explicites ; le mode `local` reste le défaut.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from app.config import settings
from app.core.exceptions import ProductIntelError
from app.core.logging import get_logger

logger = get_logger(__name__)


class VectorCatalogRepository(ABC):
    @abstractmethod
    def ensure_embeddings(self) -> None: ...

    @abstractmethod
    def search_cosine(self, query_vector: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]: ...


class PgVectorRepository(VectorCatalogRepository):
    """
    Persistance pgvector : nécessite `database_url` et extension pgvector côté DB.

    Non implémenté intégralement dans cette V1 (dépendances infra). Les méthodes
    lèvent une erreur claire pour guider l'intégration.
    """

    def __init__(self, embedding_service: Any) -> None:
        self.embedding_service = embedding_service

    def _require_url(self) -> str:
        if not settings.database_url:
            raise ProductIntelError(
                "PRODUCT_INTEL_DATABASE_URL manquant pour le backend pgvector.",
                code="pgvector_config",
            )
        return settings.database_url

    def ensure_embeddings(self) -> None:
        _ = self._require_url()
        logger.warning("PgVectorRepository.ensure_embeddings: implémentation SQL à brancher.")

    def search_cosine(self, query_vector: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]:
        _ = self._require_url()
        raise ProductIntelError(
            "Recherche pgvector non implémentée dans cette V1. Utilisez storage_backend=local "
            "ou complétez la requête SQL (ORDER BY embedding <=> :q LIMIT k).",
            code="pgvector_not_implemented",
        )
