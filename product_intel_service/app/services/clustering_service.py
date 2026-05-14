from __future__ import annotations

import json
from typing import Any

from app.config import settings
from app.core.logging import get_logger
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


class ClusteringService:
    def __init__(self, duplicate_service: Any) -> None:
        self.duplicate_service = duplicate_service

    def cluster_products(self) -> dict[str, Any]:
        if not settings.enable_clustering:
            return {"clusters_found": 0, "candidate_pairs": [], "rejected_pairs": []}
        return self.duplicate_service.run()

    def detect_duplicates(self) -> dict[str, Any]:
        result = self.cluster_products()
        ensure_parent_dir(settings.duplicates_path)
        settings.duplicates_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "duplicate detected candidates=%s rejected=%s",
            len(result.get("candidate_pairs", [])),
            len(result.get("rejected_pairs", [])),
        )
        return result

