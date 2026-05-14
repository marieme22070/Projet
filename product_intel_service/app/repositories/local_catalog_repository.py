"""
Catalogue local : charge products.json, gère les embeddings sur disque (npz) et recherche cosinus.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import settings
from app.core.exceptions import ArtifactMissingError, DataLoadError
from app.core.logging import get_logger
from app.services.data_loader import DataLoader
from app.services.feature_builder import build_text_for_embedding
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


class LocalCatalogRepository:
    """Repository fichier + numpy pour le mode démo sans PostgreSQL."""

    def __init__(self, embedding_service: Any) -> None:
        self.embedding_service = embedding_service
        self._products: list[dict[str, Any]] = []
        self._product_by_id: dict[int, dict[str, Any]] = {}
        self._vectors: np.ndarray | None = None
        self._product_ids: list[int] = []
        self._meta_loaded = False

    def load_products(self) -> None:
        loader = DataLoader()
        data = loader.load_all()
        self._products = list(data.products)
        self._product_by_id = {}
        for p in self._products:
            try:
                self._product_by_id[int(p["product_id"])] = p
            except (TypeError, ValueError, KeyError):
                continue
        logger.info("Catalogue local: %s produits indexés", len(self._product_by_id))

    def list_products(self) -> list[dict[str, Any]]:
        """Liste des produits chargés (ex. entraînement mots-clés sans relire l’Excel)."""
        if not self._product_by_id:
            self.load_products()
        return list(self._products)

    def get_product(self, product_id: int) -> dict[str, Any] | None:
        """Produit catalogue par ``product_id`` (pour mémoire liaison / enrichissement)."""
        if not self._product_by_id:
            self.load_products()
        return self._product_by_id.get(int(product_id))

    def _load_npz_if_exists(self) -> bool:
        path = settings.embeddings_index_path
        if not path.exists():
            return False
        data = np.load(path, allow_pickle=True)
        self._product_ids = [int(x) for x in data["product_ids"]]
        self._vectors = np.asarray(data["vectors"], dtype=np.float32)
        self._meta_loaded = True
        logger.info(
            "event=embeddings_catalog_npz_loaded path=%s shape=%s",
            path,
            self._vectors.shape,
        )
        return True

    def ensure_embeddings(self) -> None:
        """Vérifie la présence des embeddings ; lève une erreur explicite sinon."""
        if self._vectors is not None and self._product_ids:
            return
        if not self._product_by_id:
            self.load_products()
        if self._load_npz_if_exists():
            return
        logger.warning(
            "event=embeddings_fallback_used reason=npz_missing path=%s",
            settings.embeddings_index_path,
        )
        raise ArtifactMissingError(
            "Embeddings catalogue absents. Lancez: python scripts/build_catalog_embeddings.py"
        )

    def build_and_save_embeddings(self, output_path: Path | None = None) -> None:
        """Encode tout le catalogue et persiste npz + meta joblib."""
        if not self._product_by_id:
            self.load_products()
        out = output_path or settings.embeddings_index_path
        ensure_parent_dir(out)
        texts: list[str] = []
        ids: list[int] = []
        for pid in sorted(self._product_by_id.keys()):
            p = self._product_by_id[pid]
            texts.append(build_text_for_embedding(p))
            ids.append(pid)
        logger.info(
            "event=embeddings_build_started n_products=%s model=%s",
            len(ids),
            settings.resolved_embedding_model,
        )
        vecs = self.embedding_service.encode(texts, normalize=True)
        np.savez_compressed(
            out,
            product_ids=np.array(ids, dtype=np.int64),
            vectors=vecs,
            model_name=np.array(settings.resolved_embedding_model),
        )
        meta = {
            "product_ids": ids,
            "texts": texts,
        }
        ensure_parent_dir(settings.embedding_meta_path)
        joblib.dump(meta, settings.embedding_meta_path)
        self._vectors = vecs
        self._product_ids = ids
        self._meta_loaded = True
        logger.info("event=embeddings_build_finished path=%s shape=%s", out, vecs.shape)

    def get_all_vectors(self) -> tuple[list[int], np.ndarray]:
        self.ensure_embeddings()
        assert self._vectors is not None
        return list(self._product_ids), self._vectors

    def search_cosine(self, query_vector: np.ndarray, top_k: int = 10) -> list[dict[str, Any]]:
        """
        Recherche des plus proches voisins par cosinus.
        Les vecteurs sont supposés normalisés -> produit scalaire = cosinus.
        """
        self.ensure_embeddings()
        assert self._vectors is not None
        q = query_vector.astype(np.float32)
        sims = self._vectors @ q
        k = min(top_k, len(sims))
        idx = np.argpartition(-sims, kth=k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        rows: list[dict[str, Any]] = []
        for i in idx:
            pid = int(self._product_ids[int(i)])
            p = self._product_by_id.get(pid, {})
            emb_text = build_text_for_embedding(p)
            rows.append(
                {
                    "product_id": pid,
                    "score": float(sims[int(i)]),
                    "name": p.get("name") or p.get("name_fr"),
                    "name_fr": p.get("name_fr"),
                    "category_id": p.get("category_id"),
                    "subcategory_id": p.get("subcategory_id"),
                    "selling_price": p.get("selling_price"),
                    "supplier_code": p.get("supplier_code"),
                    "embedding_text": emb_text,
                }
            )
        return rows
