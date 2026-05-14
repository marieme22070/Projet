"""
Détection de doublons : UMAP + HDBSCAN + cosinus embeddings,
puis analyse métier (normalisation, marque, formats, catégories) par paire.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np

from app.config import settings
from app.core.logging import get_logger
from app.services.duplicate_product_analyzer import analyze_duplicate_pair

logger = get_logger(__name__)


def _norm_name(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _product_display_name(catalog_repo: Any, product_id: int) -> str:
    try:
        p = catalog_repo.get_product(int(product_id))
    except Exception:
        return ""
    if not p or not isinstance(p, dict):
        return ""
    raw = p.get("name") or p.get("name_fr") or p.get("title") or ""
    return _norm_name(str(raw)) if raw else ""


def _load_embedding_first_line_by_product_id() -> dict[int, str]:
    """Libellés issus du méta joblib (batch-reindex Laravel) si JSON catalogue incomplet."""
    path = settings.embedding_meta_path
    if not path.exists():
        return {}
    try:
        meta = joblib.load(path)
    except Exception:
        return {}
    ids = meta.get("product_ids")
    texts = meta.get("texts")
    if not ids or not texts or len(ids) != len(texts):
        return {}
    out: dict[int, str] = {}
    for pid, raw in zip(ids, texts):
        s = str(raw or "").strip()
        if not s:
            continue
        line = s.split("\n")[0].strip()
        if line:
            out[int(pid)] = line[:500]
    return out


class DuplicateDetectionService:
    def __init__(self, catalog_repo: Any) -> None:
        self.catalog_repo = catalog_repo

    def run(self) -> dict[str, Any]:
        self.catalog_repo.ensure_embeddings()
        ids, vectors = self.catalog_repo.get_all_vectors()
        meta_lines = _load_embedding_first_line_by_product_id()
        labels_by_id: dict[int, str] = {}
        for pid in ids:
            ip = int(pid)
            n = _product_display_name(self.catalog_repo, ip)
            if n:
                labels_by_id[ip] = n
            elif ip in meta_lines:
                labels_by_id[ip] = _norm_name(meta_lines[ip])
        if len(ids) < 5:
            logger.warning("Trop peu de produits pour clustering significatif: %s", len(ids))
        # UMAP
        try:
            import umap
            import hdbscan

            reducer = umap.UMAP(
                n_neighbors=min(settings.umap_n_neighbors, max(2, len(ids) // 3)),
                n_components=min(settings.umap_n_components, max(2, len(ids) // 2)),
                min_dist=settings.umap_min_dist,
                metric="cosine",
                random_state=42,
            )
            emb2d = reducer.fit_transform(vectors)
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min(settings.hdbscan_min_cluster_size, max(2, len(ids) // 20)),
                min_samples=settings.hdbscan_min_samples,
                metric="euclidean",
            )
            labels = clusterer.fit_predict(emb2d)
        except Exception as e:
            logger.exception("UMAP/HDBSCAN a échoué: %s", e)
            labels = np.array([-1] * len(ids))

        clusters_found = int(len({l for l in labels if l != -1}))

        thr = settings.duplicate_cosine_threshold
        raw_pairs: list[dict[str, Any]] = []
        cluster_map: dict[int, list[int]] = {}
        for idx, lab in enumerate(labels):
            if lab == -1:
                continue
            cluster_map.setdefault(int(lab), []).append(idx)

        def cosine_row(i: int, j: int) -> float:
            a = vectors[i]
            b = vectors[j]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na == 0 or nb == 0:
                return 0.0
            return float(np.dot(a, b) / (na * nb))

        seen: set[tuple[int, int]] = set()
        for _, idxs in cluster_map.items():
            if len(idxs) > 200:
                idxs = idxs[:200]
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ia, ib = idxs[a], idxs[b]
                    pid_a, pid_b = int(ids[ia]), int(ids[ib])
                    key = (min(pid_a, pid_b), max(pid_a, pid_b))
                    if key in seen:
                        continue
                    sc = cosine_row(ia, ib)
                    if sc >= thr:
                        seen.add(key)
                        raw_pairs.append({"product_id_a": pid_a, "product_id_b": pid_b, "embedding_score": sc})

        if not raw_pairs and len(ids) <= 3000:
            n = len(ids)
            for i in range(n):
                for j in range(i + 1, min(i + 50, n)):
                    pid_a, pid_b = int(ids[i]), int(ids[j])
                    key = (min(pid_a, pid_b), max(pid_a, pid_b))
                    if key in seen:
                        continue
                    sc = cosine_row(i, j)
                    if sc >= thr:
                        seen.add(key)
                        raw_pairs.append({"product_id_a": pid_a, "product_id_b": pid_b, "embedding_score": sc})

        candidate_pairs: list[dict[str, Any]] = []
        rejected_pairs: list[dict[str, Any]] = []

        for rp in raw_pairs:
            pid_a = int(rp["product_id_a"])
            pid_b = int(rp["product_id_b"])
            emb_sc = float(rp["embedding_score"])
            pa = None
            pb = None
            try:
                pa = self.catalog_repo.get_product(pid_a)
            except Exception:
                pa = None
            try:
                pb = self.catalog_repo.get_product(pid_b)
            except Exception:
                pb = None
            fa = labels_by_id.get(pid_a, "")
            fb = labels_by_id.get(pid_b, "")
            analysis = analyze_duplicate_pair(pa, pb, fa, fb, emb_sc)
            row = {
                "product_id_a": pid_a,
                "product_id_b": pid_b,
                "score": analysis["score"],
                "embedding_score": analysis["embedding_score"],
                "decision": analysis["decision"],
                "reason": analysis["reason"],
            }
            if analysis["decision"] == "rejeter":
                rejected_pairs.append(row)
            else:
                candidate_pairs.append(row)

        candidate_pairs.sort(key=lambda x: x["score"], reverse=True)
        rejected_pairs.sort(key=lambda x: x["score"], reverse=True)

        logger.info(
            "Doublons: clusters=%s candidats=%s rejetes=%s",
            clusters_found,
            len(candidate_pairs),
            len(rejected_pairs),
        )
        return {
            "clusters_found": clusters_found,
            "candidate_pairs": candidate_pairs[:5000],
            "rejected_pairs": rejected_pairs[:5000],
        }
