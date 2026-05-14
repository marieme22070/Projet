from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.core.logging import get_logger
from app.utils.io_utils import ensure_parent_dir

logger = get_logger(__name__)


def _faiss_ids_sidecar(index_path: Path) -> Path:
    return index_path.with_name(index_path.stem + "_faiss.ids.json")


class VectorSearchService:
    """
    Recherche vectorielle :
    - FAISS IndexFlatIP si activé et disponible
    - sinon produit scalaire numpy (vecteurs normalisés)
    - persistance optionnelle de l’index FAISS + liste d’ids (ordre aligné)
    """

    def __init__(self) -> None:
        self._faiss: Any = None
        self._index = None
        self._vectors: np.ndarray | None = None
        self._ids: list[int] = []
        self._backend_logged = False
        self._try_load_faiss()

    def _try_load_faiss(self) -> None:
        if not settings.enable_faiss:
            self._faiss = None
            if not self._backend_logged:
                logger.info("event=vector_index_backend backend=numpy reason=enable_faiss_false")
                self._backend_logged = True
            return
        try:
            import faiss  # type: ignore

            self._faiss = faiss
            if not self._backend_logged:
                logger.info("event=vector_index_backend backend=faiss")
                self._backend_logged = True
        except Exception as e:
            self._faiss = None
            if not self._backend_logged:
                logger.info("event=vector_index_backend backend=numpy reason=faiss_import_failed")
                logger.debug("faiss_import_detail err=%s", e)
                self._backend_logged = True

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _persist_faiss(self, index: Any, ids: list[int]) -> None:
        if self._faiss is None or not settings.persist_faiss_index:
            return
        path = settings.faiss_catalog_index_path
        try:
            ensure_parent_dir(path)
            self._faiss.write_index(index, str(path))
            side = _faiss_ids_sidecar(path)
            side.write_text(json.dumps(ids), encoding="utf-8")
            logger.info("event=vector_index_persisted path=%s n=%s", path, len(ids))
        except Exception as e:
            logger.warning("event=vector_index_persist_failed err=%s", e)

    def _try_load_persisted_faiss(self, ids: list[int], dim: int) -> bool:
        if self._faiss is None or not settings.persist_faiss_index:
            return False
        path = settings.faiss_catalog_index_path
        side = _faiss_ids_sidecar(path)
        if not path.exists() or not side.exists():
            return False
        try:
            idx = self._faiss.read_index(str(path))
            loaded_ids = json.loads(side.read_text(encoding="utf-8"))
            if idx.ntotal != len(loaded_ids) or len(loaded_ids) != len(ids):
                logger.info("event=vector_index_rebuilt reason=id_count_mismatch")
                return False
            if loaded_ids != ids:
                logger.info("event=vector_index_rebuilt reason=product_id_order_mismatch")
                return False
            if dim != int(idx.d):
                logger.info("event=vector_index_rebuilt reason=dim_mismatch")
                return False
            self._index = idx
            logger.info(
                "event=vector_index_loaded backend=faiss path=%s ntotal=%s dim=%s",
                path,
                idx.ntotal,
                idx.d,
            )
            return True
        except Exception as e:
            logger.warning("event=vector_index_load_failed err=%s", e)
            return False

    def build_index(self, vectors: np.ndarray, ids: list[int]) -> None:
        self._vectors = np.asarray(vectors, dtype=np.float32)
        self._ids = [int(x) for x in ids]
        dim = int(self._vectors.shape[1]) if len(self._ids) else 0

        use_faiss = self._faiss is not None and len(self._ids) > 0 and settings.enable_faiss
        if use_faiss and self._try_load_persisted_faiss(self._ids, dim):
            logger.info("event=vector_index_reused backend=faiss n=%s", len(self._ids))
            return

        self._index = None
        if use_faiss:
            index = self._faiss.IndexFlatIP(dim)
            index.add(self._vectors)
            self._index = index
            self._persist_faiss(index, self._ids)
            logger.info("event=vector_index_rebuilt backend=faiss n=%s dim=%s", len(self._ids), dim)
        else:
            logger.info("event=vector_index_rebuilt backend=numpy n=%s dim=%s", len(self._ids), dim)

    def search_similar(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if self._vectors is None or not self._ids:
            return []
        k = max(1, min(int(top_k), len(self._ids)))
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)

        if self._index is not None:
            scores, idx = self._index.search(q, k)
            results = []
            for i in range(k):
                pos = int(idx[0][i])
                if pos < 0:
                    continue
                results.append({"product_id": self._ids[pos], "score": float(scores[0][i]), "index": pos})
            return results

        sims = self._vectors @ q[0]
        idx = np.argpartition(-sims, kth=k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [
            {"product_id": self._ids[int(i)], "score": float(sims[int(i)]), "index": int(i)}
            for i in idx
        ]
