"""
Exceptions applicatives et mapping HTTP FastAPI.
"""

from __future__ import annotations


class ProductIntelError(Exception):
    """Erreur métier / technique du microservice."""

    def __init__(self, message: str, code: str = "product_intel_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ArtifactMissingError(ProductIntelError):
    """Artefact requis absent (modèle ou embeddings)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="artifact_missing")


class DataLoadError(ProductIntelError):
    """Erreur de chargement des fichiers JSON catalogue."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="data_load_error")


class ModelLoadError(ProductIntelError):
    """Erreur au chargement sentence-transformers ou sklearn."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_load_error")
