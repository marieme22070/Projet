from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.logging import get_logger
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


class ModelRegistryService:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (settings.artifacts_dir / "models" / "model_registry.json")
        self._ensure_exists()

    def _ensure_exists(self) -> None:
        ensure_parent_dir(self.path)
        if not self.path.exists():
            self.save({"current_version": None, "models": []})

    def load(self) -> dict[str, Any]:
        self._ensure_exists()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            if not isinstance(data, dict):
                return {"current_version": None, "models": []}
            data.setdefault("current_version", None)
            data.setdefault("models", [])
            return data
        except Exception:
            return {"current_version": None, "models": []}

    def save(self, payload: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("model_registry_updated path=%s", str(self.path))

    def _next_version(self, models: list[dict[str, Any]]) -> str:
        nums = []
        for m in models:
            v = str(m.get("version") or "")
            if v.startswith("model_v"):
                try:
                    nums.append(int(v.replace("model_v", "")))
                except ValueError:
                    continue
        return f"model_v{(max(nums) + 1) if nums else 1}"

    def create_version(
        self,
        *,
        profile: str,
        source: str,
        category_model_path: str,
        subcategory_model_path: str,
        set_current: bool = True,
    ) -> dict[str, Any]:
        reg = self.load()
        models = list(reg.get("models", []))
        version = self._next_version(models)
        item = {
            "version": version,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "profile": profile,
            "category_model_path": category_model_path,
            "subcategory_model_path": subcategory_model_path,
            "source": source,
        }
        models.append(item)
        reg["models"] = models
        if set_current:
            reg["current_version"] = version
        self.save(reg)
        logger.info("model_version_created version=%s source=%s", version, source)
        return item

    def get_current(self) -> dict[str, Any] | None:
        reg = self.load()
        current = reg.get("current_version")
        for m in reg.get("models", []):
            if m.get("version") == current:
                return m
        return None

    def set_current(self, target_version: str) -> dict[str, Any] | None:
        reg = self.load()
        found = None
        for m in reg.get("models", []):
            if m.get("version") == target_version:
                found = m
                break
        if not found:
            return None
        reg["current_version"] = target_version
        self.save(reg)
        return found

