from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import settings
from app.core.logging import get_logger
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


class DraftService:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings.drafts_path
        self._ensure_file()

    def _ensure_file(self) -> None:
        ensure_parent_dir(self.path)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict[str, Any]]:
        self._ensure_file()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "[]")
            return [x for x in data if isinstance(x, dict)]
        except Exception:
            return []

    def _save(self, rows: list[dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def list(self) -> list[dict[str, Any]]:
        return self._load()

    def create_or_update_pending(
        self, *, name: str, suggested_category: int | None, confidence: float, normalized_text: str
    ) -> dict[str, Any]:
        rows = self._load()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        idx = next((i for i, r in enumerate(rows) if str(r.get("normalized_text") or "") == normalized_text), None)
        payload = {
            "name": name,
            "normalized_text": normalized_text,
            "suggested_category": suggested_category,
            "confidence": float(confidence),
            "status": "pending",
            "updated_at": now,
        }
        if idx is None:
            row = {"id": str(uuid4()), **payload, "created_at": now}
            rows.append(row)
            logger.info("draft created name=%s", name[:80])
        else:
            row = {**rows[idx], **payload}
            rows[idx] = row
        self._save(rows)
        return row

    def set_status(self, draft_id: str, status: str) -> dict[str, Any] | None:
        rows = self._load()
        for i, row in enumerate(rows):
            if str(row.get("id")) == str(draft_id):
                rows[i] = {
                    **row,
                    "status": status,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                self._save(rows)
                return rows[i]
        return None

    def clear_all(self) -> int:
        rows = self._load()
        n = len(rows)
        self._save([])
        if n:
            logger.info("drafts cleared count=%s", n)
        return n

