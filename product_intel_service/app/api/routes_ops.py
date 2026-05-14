from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.core.logging import get_logger
from app.services.data_loader import DataLoader
from app.services.training_service import train_and_save, train_incremental

router = APIRouter(prefix="/ops", tags=["ops"])
logger = get_logger(__name__)


class RollbackRequest(BaseModel):
    target_version: str = Field(..., min_length=1)


def _version_paths(version: str) -> tuple[Path, Path]:
    models_dir = settings.artifacts_dir / "models"
    return models_dir / f"{version}_category.joblib", models_dir / f"{version}_subcategory.joblib"


def _load_memory_rows(request: Request) -> list[dict]:
    mem_path = settings.classification_memory_path
    if not mem_path.exists():
        return []
    try:
        return json.loads(mem_path.read_text(encoding="utf-8") or "[]")
    except Exception:
        return []


def _reload_current_model(request: Request) -> dict:
    registry = request.app.state.model_registry
    current = registry.get_current()
    if not current:
        raise HTTPException(status_code=404, detail="No current model in registry")
    cat = Path(str(current["category_model_path"]))
    sub = Path(str(current["subcategory_model_path"]))
    logger.info("model_reload_started version=%s", current["version"])
    try:
        request.app.state.classifier.load_from_paths(cat, sub, version=str(current["version"]))
        request.app.state.auto_trained_recent = True
        logger.info("model_reload_success version=%s", current["version"])
        return request.app.state.classifier.status()
    except Exception as e:
        logger.exception("model_reload_failed version=%s", current["version"])
        raise HTTPException(status_code=500, detail=f"Reload failed: {e}") from e


@router.post("/train/incremental")
def ops_train_incremental(request: Request) -> dict:
    logger.info("ops_train_incremental_started")
    loader = DataLoader()
    data = loader.load_all()
    memory_rows = _load_memory_rows(request)
    feedback_rows = request.app.state.feedback.export_feedback_training_rows()
    reg = request.app.state.model_registry
    next_version = reg._next_version(reg.load().get("models", []))
    cat_path, sub_path = _version_paths(next_version)
    result = train_incremental(
        products=data.products,
        subcategories=data.subcategories,
        memory_rows=memory_rows,
        validated_feedback_rows=feedback_rows,
        out_category=cat_path,
        out_subcategory=sub_path,
        subcat_to_cat_path=settings.artifacts_dir / "models" / "subcategory_to_category.joblib",
    )
    created = reg.create_version(
        profile=settings.train_profile,
        source="incremental",
        category_model_path=str(cat_path),
        subcategory_model_path=str(sub_path),
        set_current=True,
    )
    status = _reload_current_model(request)
    logger.info("ops_train_incremental_success version=%s", created["version"])
    return {"status": "ok", "version": created["version"], "model_status": status, "metrics": result.category_metrics}


@router.post("/train/full")
def ops_train_full(request: Request) -> dict:
    logger.info("ops_train_full_started")
    loader = DataLoader()
    data = loader.load_all()
    reg = request.app.state.model_registry
    next_version = reg._next_version(reg.load().get("models", []))
    cat_path, sub_path = _version_paths(next_version)
    result = train_and_save(
        products=data.products,
        subcategories=data.subcategories,
        out_category=cat_path,
        out_subcategory=sub_path,
        subcat_to_cat_path=settings.artifacts_dir / "models" / "subcategory_to_category.joblib",
        save_artifacts=True,
    )
    created = reg.create_version(
        profile=settings.train_profile,
        source="full",
        category_model_path=str(cat_path),
        subcategory_model_path=str(sub_path),
        set_current=True,
    )
    status = _reload_current_model(request)
    logger.info("ops_train_full_success version=%s", created["version"])
    return {"status": "ok", "version": created["version"], "model_status": status, "metrics": result.category_metrics}


@router.post("/model/reload")
def ops_model_reload(request: Request) -> dict:
    return {"status": "ok", "model_status": _reload_current_model(request)}


@router.get("/model/status")
def ops_model_status(request: Request) -> dict:
    return request.app.state.classifier.status()


@router.get("/model/registry")
def ops_model_registry(request: Request) -> dict:
    return request.app.state.model_registry.load()


@router.post("/model/rollback")
def ops_model_rollback(req: RollbackRequest, request: Request) -> dict:
    logger.info("rollback_started target_version=%s", req.target_version)
    reg = request.app.state.model_registry
    row = reg.set_current(req.target_version)
    if not row:
        raise HTTPException(status_code=404, detail="target_version not found")
    status = _reload_current_model(request)
    logger.info("rollback_success target_version=%s", req.target_version)
    return {"status": "ok", "rolled_back_to": req.target_version, "model_status": status}

