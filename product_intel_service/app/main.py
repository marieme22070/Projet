"""
Point d'entrée FastAPI du microservice d'import & liaison intelligente.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api import (
    routes_articles,
    routes_classify,
    routes_drafts,
    routes_duplicates,
    routes_extract,
    routes_feedback,
    routes_health,
    routes_link,
    routes_ops,
    routes_predict_category,
    routes_vectorize,
)
from app.config import settings
from app.core.exceptions import ArtifactMissingError, DataLoadError, ModelLoadError, ProductIntelError
from app.core.logging import get_logger, setup_logging
from app.repositories.local_catalog_repository import LocalCatalogRepository
from app.services.classifier_service import ClassifierService
from app.services.clustering_service import ClusteringService
from app.services.duplicate_service import DuplicateDetectionService
from app.services.embedding_service import EmbeddingService
from app.services.feedback_service import FeedbackService
from app.services.linker_service import LinkerService
from app.services.draft_service import DraftService
from app.services.memory_service import CorrectionMemoryService
from app.services.hierarchical_product_classifier import try_load_hierarchy_service
from app.services.model_registry_service import ModelRegistryService
from app.services.keyword_engine import CatalogKeywordEngine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_logging(settings.log_level)
    logger.info("Démarrage %s", settings.app_name)
    emb = EmbeddingService()
    catalog = LocalCatalogRepository(emb)
    # Pré-charge le catalogue produit (léger) ; embeddings chargés à la demande
    try:
        catalog.load_products()
    except DataLoadError as e:
        logger.warning("Catalogue non chargé au démarrage: %s", e)

    app.state.embedding_service = emb
    app.state.catalog_repo = catalog
    app.state.classifier = ClassifierService()
    app.state.linker = LinkerService(catalog, emb)
    app.state.dup_service = DuplicateDetectionService(catalog)
    app.state.cluster_service = ClusteringService(app.state.dup_service)
    app.state.memory = CorrectionMemoryService()
    app.state.feedback = FeedbackService(app.state.memory)
    app.state.draft_service = DraftService()
    app.state.model_registry = ModelRegistryService()
    app.state.auto_trained_recent = False
    app.state.hierarchy_classifier = try_load_hierarchy_service()
    if app.state.hierarchy_classifier:
        logger.info("Classifieur hiérarchique chargé (predict-category disponible).")
    else:
        logger.info("Classifieur hiérarchique absent — POST /predict-category indisponible tant qu'il n'est pas entraîné.")
    # Bootstrap registry avec le modèle par défaut existant si nécessaire.
    reg = app.state.model_registry
    if reg.get_current() is None and settings.category_model_path.exists() and settings.subcategory_model_path.exists():
        reg.create_version(
            profile=settings.train_profile,
            source="initial_training",
            category_model_path=str(settings.category_model_path),
            subcategory_model_path=str(settings.subcategory_model_path),
            set_current=True,
        )
    current = reg.get_current()
    if current:
        try:
            app.state.classifier.load_from_paths(
                Path(str(current["category_model_path"])),
                Path(str(current["subcategory_model_path"])),
                version=str(current["version"]),
            )
        except Exception:
            logger.exception("model_reload_failed bootstrap")

    if settings.enable_catalog_keyword_engine:
        try:
            prods = catalog.list_products()
            if prods:
                kw = CatalogKeywordEngine()
                kw.fit_products(prods)
                app.state.classifier.set_keyword_engine(kw)
            else:
                logger.info("CatalogKeywordEngine skip (catalogue produits vide)")
        except Exception:
            logger.exception("CatalogKeywordEngine non initialisé")

    yield
    logger.info("Arrêt du service")


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    @app.exception_handler(ArtifactMissingError)
    async def _artifact_handler(_: Request, exc: ArtifactMissingError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(DataLoadError)
    async def _data_handler(_: Request, exc: DataLoadError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(ModelLoadError)
    async def _model_handler(_: Request, exc: ModelLoadError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(ProductIntelError)
    async def _pe_handler(_: Request, exc: ProductIntelError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": exc.message, "code": exc.code})

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    app.include_router(routes_health.router)
    app.include_router(routes_vectorize.router)
    app.include_router(routes_classify.router)
    app.include_router(routes_predict_category.router)
    app.include_router(routes_link.router)
    app.include_router(routes_drafts.router)
    app.include_router(routes_feedback.router)
    app.include_router(routes_ops.router)
    app.include_router(routes_extract.router)
    app.include_router(routes_duplicates.router)
    app.include_router(routes_articles.router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
