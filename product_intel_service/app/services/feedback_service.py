"""Façade feedback/mémoire + indicateur de retraining progressif."""

from __future__ import annotations

import time
from typing import Any

from app.config import settings
from app.core.logging import get_logger
from app.services.memory_service import (
    ClassificationMemoryHit,
    CorrectionMemoryService,
    LinkMemoryHit,
    classification_lookup_key,
    link_lookup_key_from_provider,
)

logger = get_logger(__name__)


class FeedbackService:
    """Façade fine au-dessus de ``CorrectionMemoryService``."""

    def __init__(self, memory: CorrectionMemoryService) -> None:
        self._memory = memory
        self._retrain_needed = False
        self._last_retrain_ts = 0.0

    def record_classification_correction(
        self,
        *,
        name: str | None,
        description: str | None,
        name_fr: str | None = None,
        description_fr: str | None = None,
        pack_name: str | None = None,
        corrected_category_id: int,
        corrected_subcategory_id: int | None,
        corrected_parent_id: int | None,
        source: str = "admin_feedback",
        corrected_category_name: str | None = None,
        corrected_subcategory_name: str | None = None,
    ) -> dict[str, Any]:
        body = {
            "name": name,
            "description": description,
            "name_fr": name_fr,
            "description_fr": description_fr,
            "pack_name": pack_name,
        }
        key = classification_lookup_key(body)
        action = self._memory.upsert_classification(
            normalized_text=key,
            name=name,
            description=description,
            category_id=corrected_category_id,
            subcategory_id=corrected_subcategory_id,
            parent_id=corrected_parent_id,
            source=source,
            category_name=corrected_category_name,
            subcategory_name=corrected_subcategory_name,
        )
        pending_action = self._memory.append_pending_feedback(
            {
                "type": "classification",
                "name": name,
                "description": description,
                "name_fr": name_fr,
                "description_fr": description_fr,
                "pack_name": pack_name,
                "normalized_text": key,
                "category_id": int(corrected_category_id),
                "subcategory_id": int(corrected_subcategory_id) if corrected_subcategory_id is not None else None,
                "category_name": corrected_category_name,
                "subcategory_name": corrected_subcategory_name,
                "parent_id": int(corrected_parent_id) if corrected_parent_id is not None else None,
                "source": source,
            }
        )
        self._retrain_needed = True
        logger.info("feedback classification enregistré action=%s source=%s", action, source)
        return {"memory_action": action, "pending_action": pending_action, "retrain_needed": self._retrain_needed}

    def record_link_validation(
        self,
        provider_product: dict[str, Any],
        parent_id: int,
        source: str = "validated",
    ) -> dict[str, Any]:
        key = link_lookup_key_from_provider(provider_product)
        action = self._memory.upsert_link(
            normalized_text=key,
            name=provider_product.get("name") or provider_product.get("name_fr"),
            description=provider_product.get("description") or provider_product.get("description_fr"),
            parent_id=int(parent_id),
            source=source,
        )
        logger.info("feedback link enregistré action=%s parent_id=%s source=%s", action, parent_id, source)
        return {"memory_action": action, "retrain_needed": self._retrain_needed}

    def lookup_classification(self, body: dict[str, Any]) -> ClassificationMemoryHit | None:
        return self._memory.find_classification(classification_lookup_key(body))

    def lookup_link(self, provider: dict[str, Any]) -> LinkMemoryHit | None:
        return self._memory.find_link(link_lookup_key_from_provider(provider))

    def validate_pending_feedback(self, feedback_id: str) -> bool:
        ok = self._memory.move_pending_to_validated(feedback_id)
        if ok:
            self._retrain_needed = True
        return ok

    def validated_feedback_count(self) -> int:
        return self._memory.count_validated_feedback()

    def should_auto_retrain(self) -> bool:
        if not self._retrain_needed:
            return False
        n = self.validated_feedback_count()
        if n < settings.auto_retrain_min_validated_feedback_count:
            return False
        now = time.time()
        if now - self._last_retrain_ts < settings.auto_retrain_cooldown_sec:
            return False
        return True

    def mark_retrained_now(self) -> None:
        self._retrain_needed = False
        self._last_retrain_ts = time.time()

    def export_feedback_training_rows(self) -> list[dict[str, Any]]:
        return self._memory.export_training_dataset()
