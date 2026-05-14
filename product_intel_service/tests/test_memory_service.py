"""Tests mémoire corrections (JSON temporaire)."""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.services.memory_service import (
    CorrectionMemoryService,
    classification_lookup_key,
    link_lookup_key_from_provider,
)


def test_classification_lookup_key_stable() -> None:
    k1 = classification_lookup_key(
        {"name": "iPhone 14 Pro Max", "description": "128 Go", "name_fr": None, "description_fr": None, "pack_name": None}
    )
    k2 = classification_lookup_key(
        {"name": "  iphone 14 pro max ", "description": "128 go", "name_fr": None, "description_fr": None, "pack_name": None}
    )
    assert k1 == k2


def test_memory_roundtrip(tmp_path: Path) -> None:
    settings.memory_dir = tmp_path
    mem = CorrectionMemoryService()
    key = classification_lookup_key(
        {
            "name": "Produit test mémoire",
            "description": "desc",
            "name_fr": None,
            "description_fr": None,
            "pack_name": None,
        }
    )
    mem.upsert_classification(
        normalized_text=key,
        name="Produit test mémoire",
        description="desc",
        category_id=35,
        subcategory_id=80,
        parent_id=999001,
        source="admin_feedback",
    )
    hit = mem.find_classification(key)
    assert hit is not None
    assert hit.category_id == 35
    assert hit.subcategory_id == 80
    assert hit.parent_id == 999001
    assert hit.match_type == "exact"


def test_link_memory(tmp_path: Path) -> None:
    settings.memory_dir = tmp_path
    mem = CorrectionMemoryService()
    prov = {"name": "Link test", "description": None, "name_fr": None, "description_fr": None, "pack_name": None}
    k = link_lookup_key_from_provider(prov)
    mem.upsert_link(normalized_text=k, parent_id=42, source="validated", name="Link test", description=None)
    hit = mem.find_link(k)
    assert hit is not None
    assert hit.parent_id == 42
