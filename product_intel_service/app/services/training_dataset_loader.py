from __future__ import annotations

from typing import Any

from app.config import settings
from app.core.exceptions import DataLoadError
from app.core.logging import get_logger
from app.utils.io_utils import read_json_array

logger = get_logger(__name__)


class TrainingDatasetLoader:
    """
    Loader dédié pour products_v3_cleaned_for_training.json
    Champs attendus:
    - text_input
    - nom_categorie
    - sous_categorie
    """

    def __init__(self, data_dir: Any | None = None) -> None:
        self.data_dir = settings.data_dir if data_dir is None else data_dir

    def load_cleaned_products(self) -> list[dict[str, Any]]:
        path = settings.train_dataset_resolved_path
        rows = read_json_array(path)
        if not isinstance(rows, list):
            raise DataLoadError(f"Dataset invalide: {path}")
        logger.info("training dataset loaded file=%s rows=%s", str(path), len(rows))
        return [r for r in rows if isinstance(r, dict)]

