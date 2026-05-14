"""
Service d'embeddings sentence-transformers (chargement paresseux, encodage batch).
"""

from __future__ import annotations

import json
import threading
from typing import Any

import numpy as np

from app.config import settings
from app.core.exceptions import ModelLoadError
from app.core.logging import get_logger
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or settings.resolved_embedding_model).strip()
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if not settings.enable_embeddings:
            raise ModelLoadError("Embeddings désactivés (PRODUCT_INTEL_ENABLE_EMBEDDINGS=false).")
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("event=embeddings_model_loading model=%s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
                    logger.info("event=embeddings_model_loaded model=%s", self.model_name)
                except Exception as e:
                    raise ModelLoadError(f"Impossible de charger SentenceTransformer: {e}") from e
        return self._model

    @property
    def dimension(self) -> int:
        m = self._ensure_model()
        return int(m.get_sentence_embedding_dimension())

    # API demandée
    def load_model(self) -> Any:
        return self._ensure_model()

    def encode_text(self, text: str, normalize: bool = True) -> np.ndarray:
        vecs = self.encode_batch([text], normalize=normalize)
        return vecs[0]

    def encode_batch(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        return self.encode(texts, normalize=normalize)

    def encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Retourne un ndarray float32 (n, dim)."""
        model = self._ensure_model()
        try:
            logger.debug(
                "event=embeddings_encode batch_size=%s n_texts=%s",
                settings.embedding_batch_size,
                len(texts),
            )
            emb = model.encode(
                texts,
                batch_size=settings.embedding_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
        except Exception as e:
            raise ModelLoadError(f"Erreur encodage: {e}") from e
        return np.asarray(emb, dtype=np.float32)

    def save_embeddings_artifacts(self, vectors: np.ndarray, metadata: list[dict[str, Any]]) -> None:
        ensure_parent_dir(settings.embeddings_npy_path)
        np.save(settings.embeddings_npy_path, np.asarray(vectors, dtype=np.float32))
        settings.embeddings_metadata_json_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "event=embeddings_build_finished vectors=%s metadata=%s",
            str(settings.embeddings_npy_path),
            str(settings.embeddings_metadata_json_path),
        )
