"""
Structures pour artefacts persistés (métadonnées embeddings, chemins modèles).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class EmbeddingBundle:
    """Embeddings catalogue + ids alignés."""

    product_ids: list[int]
    vectors: "object"  # numpy.ndarray évite import circulaire typing
    model_name: str
    dimension: int

    @staticmethod
    def from_npz(path: Path) -> "EmbeddingBundle":
        import numpy as np

        data = np.load(path, allow_pickle=True)
        product_ids = [int(x) for x in data["product_ids"]]
        vectors = data["vectors"].astype("float32")
        model_name = str(data["model_name"].item()) if "model_name" in data.files else ""
        dim = int(vectors.shape[1])
        return EmbeddingBundle(
            product_ids=product_ids,
            vectors=vectors,
            model_name=model_name,
            dimension=dim,
        )
