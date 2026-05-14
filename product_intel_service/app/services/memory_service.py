"""
Mémoire locale des corrections basée sur JSON (pas de SQLite).

Fonctions principales:
- lookup exact + fuzzy avant ML / liaison
- upsert anti-doublon
- pending/validated feedback
- export dataset pour retraining progressif
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from rapidfuzz import fuzz, process

from app.config import settings
from app.core.logging import get_logger
from app.services.classification_sanity import (
    is_bad_memory_row,
    token_sort_ratio_simple,
)
from app.services.feature_builder import product_dict_from_classify_request
from app.services.text_normalizer import normalize_product_text
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


def classification_lookup_key(body: dict[str, Any]) -> str:
    """Clé stable pour /classify et feedback classification (sans tokens TF‑IDF manuels)."""
    d = product_dict_from_classify_request(body)
    return normalize_product_text(d)


def link_lookup_key_from_provider(provider: dict[str, Any]) -> str:
    """Même normalisation que pour un produit fournisseur (champs texte)."""
    return normalize_product_text(
        {
            "name": provider.get("name"),
            "description": provider.get("description"),
            "pack_name": provider.get("pack_name"),
            "name_fr": provider.get("name_fr"),
            "description_fr": provider.get("description_fr"),
        }
    )


@dataclass(frozen=True)
class ClassificationMemoryHit:
    row_id: str
    category_id: int
    subcategory_id: int | None
    parent_id: int | None
    memory_score: float  # 0–100 (RapidFuzz) ou 100.0 si exact
    match_type: str  # "exact" | "fuzzy"


@dataclass(frozen=True)
class LinkMemoryHit:
    row_id: str
    parent_id: int
    memory_score: float
    match_type: str


class CorrectionMemoryService:
    """Persistance JSON + recherche fuzzy (RapidFuzz)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ensure_memory_files()

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _atomic_write_json(self, path: Path, payload: list[dict[str, Any]]) -> None:
        ensure_parent_dir(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def load_json(self, file_path: Path) -> list[dict[str, Any]]:
        ensure_parent_dir(file_path)
        if not file_path.exists():
            self._atomic_write_json(file_path, [])
            return []
        try:
            raw = file_path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else []
        except (OSError, json.JSONDecodeError):
            logger.warning("memory fichier corrompu/inaccessible: %s ; fallback vide", file_path)
            return []
        if not isinstance(data, list):
            logger.warning("memory format invalide: %s ; fallback vide", file_path)
            return []
        return [x for x in data if isinstance(x, dict)]

    def save_json(self, file_path: Path, data: list[dict[str, Any]]) -> None:
        self._atomic_write_json(file_path, data)

    def ensure_files_exist(self) -> None:
        with self._lock:
            for p in (
                settings.classification_memory_path,
                settings.link_memory_path,
                settings.pending_feedback_path,
                settings.validated_feedback_path,
            ):
                if not p.exists():
                    self._atomic_write_json(p, [])
                    logger.info("memory init fichier=%s", p)

    # Compatibilité interne existante
    def load_memory(self, file_path: Path) -> list[dict[str, Any]]:
        return self.load_json(file_path)

    def save_memory(self, file_path: Path, data: list[dict[str, Any]]) -> None:
        self.save_json(file_path, data)

    def ensure_memory_files(self) -> None:
        self.ensure_files_exist()

    def normalize_text(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        name_fr: str | None = None,
        description_fr: str | None = None,
        pack_name: str | None = None,
    ) -> str:
        return normalize_product_text(
            {
                "name": name,
                "description": description,
                "name_fr": name_fr,
                "description_fr": description_fr,
                "pack_name": pack_name,
            }
        )

    def find_match(self, lookup_key: str, *, memory_type: str) -> ClassificationMemoryHit | LinkMemoryHit | None:
        if memory_type == "classification":
            return self.find_classification(lookup_key)
        if memory_type == "link":
            return self.find_link(lookup_key)
        return None

    def upsert_entry(self, *, memory_type: str, payload: dict[str, Any]) -> str:
        if memory_type == "classification":
            return self.upsert_classification(
                normalized_text=str(payload.get("normalized_text") or ""),
                name=payload.get("name"),
                description=payload.get("description"),
                category_id=int(payload["category_id"]),
                subcategory_id=int(payload["subcategory_id"]) if payload.get("subcategory_id") is not None else None,
                parent_id=int(payload["parent_id"]) if payload.get("parent_id") is not None else None,
                source=str(payload.get("source") or "admin_feedback"),
                category_name=payload.get("category_name"),
                subcategory_name=payload.get("subcategory_name"),
            )
        if memory_type == "link":
            return self.upsert_link(
                normalized_text=str(payload.get("normalized_text") or ""),
                name=payload.get("name"),
                description=payload.get("description"),
                parent_id=int(payload["parent_id"]),
                source=str(payload.get("source") or "admin_feedback"),
            )
        raise ValueError(f"memory_type inconnu: {memory_type}")

    def _find_index_by_key(self, rows: list[dict[str, Any]], key: str) -> int | None:
        for i, r in enumerate(rows):
            if str(r.get("normalized_text") or "") == key:
                return i
        return None

    def _find_fuzzy_index(self, rows: list[dict[str, Any]], key: str, threshold: int) -> tuple[int | None, float]:
        choices = [str(r.get("normalized_text") or "") for r in rows]
        if not choices:
            return None, 0.0
        m = process.extractOne(key, choices, scorer=fuzz.WRatio)
        if m is None:
            return None, 0.0
        _txt, score, idx = m
        if float(score) < float(threshold):
            return None, float(score)
        return int(idx), float(score)

    def find_classification(self, lookup_key: str) -> ClassificationMemoryHit | None:
        if not lookup_key.strip():
            return None
        with self._lock:
            rows = self.load_memory(settings.classification_memory_path)
            exact_i = self._find_index_by_key(rows, lookup_key)
            if exact_i is not None:
                row = rows[exact_i]
                if is_bad_memory_row(row):
                    logger.info("memory exact rejeté: entrée invalide id=%s", row.get("id"))
                    return None
                logger.info("memory_hit classification exact id=%s", row.get("id"))
                return ClassificationMemoryHit(
                    row_id=str(row.get("id") or ""),
                    category_id=int(row["category_id"]),
                    subcategory_id=int(row["subcategory_id"]) if row.get("subcategory_id") is not None else None,
                    parent_id=int(row["parent_id"]) if row.get("parent_id") is not None else None,
                    memory_score=100.0,
                    match_type="exact",
                )
            if len(lookup_key.strip()) < int(settings.memory_classify_min_query_chars):
                logger.info("memory skip fuzzy: requête trop courte")
                return None
            fi, score = self._find_fuzzy_index(rows, lookup_key, settings.memory_classify_fuzzy_min_score)
            if fi is None:
                logger.info("memory miss classification")
                return None
            row = rows[fi]
            row_key = str(row.get("normalized_text") or "")
            overlap = token_sort_ratio_simple(lookup_key, row_key)
            if overlap < float(settings.memory_classify_fuzzy_min_token_overlap):
                logger.info(
                    "memory fuzzy rejeté overlap=%.2f < %.2f",
                    overlap,
                    settings.memory_classify_fuzzy_min_token_overlap,
                )
                return None
            if is_bad_memory_row(row):
                logger.info("memory fuzzy rejeté: category_name stocké invalide id=%s", row.get("id"))
                return None
            logger.info("memory_fuzzy_hit classification id=%s score=%.1f", row.get("id"), score)
            return ClassificationMemoryHit(
                row_id=str(row.get("id") or ""),
                category_id=int(row["category_id"]),
                subcategory_id=int(row["subcategory_id"]) if row.get("subcategory_id") is not None else None,
                parent_id=int(row["parent_id"]) if row.get("parent_id") is not None else None,
                memory_score=float(score),
                match_type="fuzzy",
            )

    def upsert_classification(
        self,
        *,
        normalized_text: str,
        name: str | None,
        description: str | None,
        category_id: int,
        subcategory_id: int | None,
        parent_id: int | None,
        source: str,
        category_name: str | None = None,
        subcategory_name: str | None = None,
    ) -> str:
        """Insert ou update si une entrée très similaire existe. Retourne 'insert' | 'update'."""
        now = self._now()
        with self._lock:
            rows = self.load_memory(settings.classification_memory_path)
            idx = self._find_index_by_key(rows, normalized_text)
            if idx is None:
                idx, _score = self._find_fuzzy_index(rows, normalized_text, settings.memory_upsert_min_score)
            if idx is not None:
                prev = rows[idx]
                rows[idx] = {
                    **prev,
                    "name": name,
                    "description": description,
                    "normalized_text": normalized_text,
                    "category_id": int(category_id),
                    "subcategory_id": int(subcategory_id) if subcategory_id is not None else None,
                    "parent_id": int(parent_id) if parent_id is not None else None,
                    "source": source,
                    "category_name": category_name,
                    "subcategory_name": subcategory_name,
                    "updated_at": now,
                }
                self.save_memory(settings.classification_memory_path, rows)
                logger.info("memory_upsert classification UPDATE id=%s", rows[idx].get("id"))
                return "update"
            rows.append(
                {
                    "id": str(uuid4()),
                    "name": name,
                    "description": description,
                    "normalized_text": normalized_text,
                    "category_id": int(category_id),
                    "subcategory_id": int(subcategory_id) if subcategory_id is not None else None,
                    "parent_id": int(parent_id) if parent_id is not None else None,
                    "source": source,
                    "category_name": category_name,
                    "subcategory_name": subcategory_name,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            self.save_memory(settings.classification_memory_path, rows)
            logger.info("memory_upsert classification INSERT")
            return "insert"

    def find_link(self, lookup_key: str) -> LinkMemoryHit | None:
        if not lookup_key.strip():
            return None
        with self._lock:
            rows = self.load_memory(settings.link_memory_path)
            exact_i = self._find_index_by_key(rows, lookup_key)
            if exact_i is not None:
                row = rows[exact_i]
                logger.info("memory hit link exact id=%s parent=%s", row.get("id"), row.get("parent_id"))
                return LinkMemoryHit(
                    row_id=str(row.get("id") or ""),
                    parent_id=int(row["parent_id"]),
                    memory_score=100.0,
                    match_type="exact",
                )
            fi, score = self._find_fuzzy_index(rows, lookup_key, settings.memory_link_fuzzy_min_score)
            if fi is None:
                logger.info("memory miss link")
                return None
            row = rows[fi]
            logger.info("memory hit link fuzzy id=%s score=%.1f", row.get("id"), score)
            return LinkMemoryHit(
                row_id=str(row.get("id") or ""),
                parent_id=int(row["parent_id"]),
                memory_score=float(score),
                match_type="fuzzy",
            )

    def upsert_link(
        self,
        *,
        normalized_text: str,
        name: str | None = None,
        description: str | None = None,
        parent_id: int,
        source: str,
    ) -> str:
        now = self._now()
        with self._lock:
            rows = self.load_memory(settings.link_memory_path)
            idx = self._find_index_by_key(rows, normalized_text)
            if idx is None:
                idx, _score = self._find_fuzzy_index(rows, normalized_text, settings.memory_upsert_min_score)
            if idx is not None:
                prev = rows[idx]
                rows[idx] = {
                    **prev,
                    "name": name,
                    "description": description,
                    "normalized_text": normalized_text,
                    "parent_id": int(parent_id),
                    "source": source,
                    "updated_at": now,
                }
                self.save_memory(settings.link_memory_path, rows)
                logger.info("memory feedback saved link UPDATE id=%s", rows[idx].get("id"))
                return "update"
            rows.append(
                {
                    "id": str(uuid4()),
                    "name": name,
                    "description": description,
                    "normalized_text": normalized_text,
                    "parent_id": int(parent_id),
                    "source": source,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            self.save_memory(settings.link_memory_path, rows)
            logger.info("memory feedback saved link INSERT")
            return "insert"

    def append_pending_feedback(self, payload: dict[str, Any]) -> str:
        with self._lock:
            rows = self.load_memory(settings.pending_feedback_path)
            key = str(payload.get("normalized_text") or "")
            idx = self._find_index_by_key(rows, key)
            now = self._now()
            if idx is not None:
                rows[idx] = {
                    **rows[idx],
                    **payload,
                    "status": "pending",
                    "updated_at": now,
                }
                self.save_memory(settings.pending_feedback_path, rows)
                return "update"
            row = {"id": str(uuid4()), **payload, "status": "pending", "created_at": now, "updated_at": now}
            rows.append(row)
            self.save_memory(settings.pending_feedback_path, rows)
            return "insert"

    def move_pending_to_validated(self, feedback_id: str) -> bool:
        with self._lock:
            pending = self.load_memory(settings.pending_feedback_path)
            validated = self.load_memory(settings.validated_feedback_path)
            i = next((k for k, r in enumerate(pending) if str(r.get("id")) == str(feedback_id)), None)
            if i is None:
                return False
            row = pending.pop(i)
            now = self._now()
            row["status"] = "validated"
            row["updated_at"] = now
            row["source"] = "validated_feedback"
            key = str(row.get("normalized_text") or "")
            vi = self._find_index_by_key(validated, key)
            if vi is not None:
                validated[vi] = {**validated[vi], **row, "updated_at": now}
            else:
                validated.append(row)
            self.save_memory(settings.pending_feedback_path, pending)
            self.save_memory(settings.validated_feedback_path, validated)
            logger.info("memory pending→validated id=%s", feedback_id)
            return True

    def count_validated_feedback(self) -> int:
        with self._lock:
            return len(self.load_memory(settings.validated_feedback_path))

    def export_training_dataset(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.load_memory(settings.validated_feedback_path)
            out: list[dict[str, Any]] = []
            for r in rows:
                if r.get("type") != "classification":
                    continue
                cid = r.get("category_id")
                sid = r.get("subcategory_id")
                if cid is None or sid is None:
                    continue
                out.append(
                    {
                        "name": r.get("name"),
                        "description": r.get("description"),
                        "name_fr": r.get("name_fr"),
                        "description_fr": r.get("description_fr"),
                        "pack_name": r.get("pack_name"),
                        "category_id": int(cid),
                        "subcategory_id": int(sid),
                        "parent_id": int(r["parent_id"]) if r.get("parent_id") is not None else None,
                    }
                )
            return out
