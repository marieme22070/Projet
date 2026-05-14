"""Utilitaires d'E/S (JSON, création de dossiers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.exceptions import DataLoadError


def read_json_array(path: Path) -> list[dict[str, Any]]:
    """Lit un fichier JSON contenant une liste d'objets."""
    if not path.exists():
        raise DataLoadError(f"Fichier introuvable: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise DataLoadError(f"JSON invalide ({path}): {e}") from e
    if not isinstance(data, list):
        raise DataLoadError(f"Le JSON doit être un tableau à la racine: {path}")
    return data


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
