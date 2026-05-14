"""
Mots-clés appris depuis les lignes catalogue (nom + description), par category_id.
Complète les règles métier statiques : pondération TF × IDF par catégorie.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from app.core.logging import get_logger
from app.services.classification_sanity import combined_classify_blob

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]{2,}", re.UNICODE)

# Stopwords légers (évite bruit ; le reste vient du corpus)
_STOP = frozenset(
    """
    le la les un une des de du et ou en au aux pour par sur avec sans dans est son sa ses ce cet cette
    the a an of and or in on at to from with as is it its be been being
    ml l kg g cm mm go gb
    """.split()
)

# Synonymes / variantes (expansion requête uniquement)
_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "لبن": ("حليب",),
    "حليب": ("لبن",),
    "عصير": ("jus", "juice"),
    "jus": ("عصير", "juice"),
    "زبادي": ("yaourt", "yogurt"),
    "yaourt": ("زبادي", "yogurt"),
}


class CatalogKeywordEngine:
    """Index token → fréquence par catégorie (sur le texte produit sans libellé catégorie)."""

    def __init__(self) -> None:
        self._token_cat_rows: dict[str, dict[int, int]] = {}
        self._rows_per_cat: dict[int, int] = defaultdict(int)
        self._n_cats = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        raw = text.lower().strip()
        if not raw:
            return []
        toks = [t for t in _TOKEN_RE.findall(raw) if t not in _STOP and len(t) >= 2]
        expanded: list[str] = []
        for t in toks:
            expanded.append(t)
            for alias in _QUERY_ALIASES.get(t, ()):
                expanded.append(alias)
        return expanded

    @staticmethod
    def _product_text(p: dict[str, Any]) -> str:
        parts = [
            p.get("name"),
            p.get("name_fr"),
            p.get("nom_fr"),
            p.get("nom_ar"),
            p.get("description"),
            p.get("description_fr"),
        ]
        return " ".join(str(x or "").strip() for x in parts if x)

    def fit_products(self, products: list[dict[str, Any]]) -> None:
        self._token_cat_rows.clear()
        self._rows_per_cat.clear()
        token_rows: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for p in products:
            try:
                cid = int(p.get("category_id") or 0)
            except (TypeError, ValueError):
                continue
            if cid <= 0:
                continue
            self._rows_per_cat[cid] += 1
            text = self._product_text(p)
            seen = set(self._tokenize(text))
            for t in seen:
                token_rows[t][cid] += 1
        self._token_cat_rows = {k: dict(v) for k, v in token_rows.items()}
        self._n_cats = len(self._rows_per_cat)
        logger.info(
            "CatalogKeywordEngine fit categories=%s distinct_tokens=%s rows=%s",
            self._n_cats,
            len(self._token_cat_rows),
            sum(self._rows_per_cat.values()),
        )

    def rank_categories(self, body: dict[str, Any]) -> list[tuple[int, float]]:
        blob = combined_classify_blob(body)
        toks = self._tokenize(blob)
        if not toks or not self._token_cat_rows:
            return []
        scores: dict[int, float] = defaultdict(float)
        for t in toks:
            per_cat = self._token_cat_rows.get(t)
            if not per_cat:
                continue
            n_cats_with_t = len(per_cat)
            idf = math.log((1.0 + self._n_cats) / (1.0 + n_cats_with_t)) + 1.0
            for cid, cnt in per_cat.items():
                tf = cnt / max(1, self._rows_per_cat.get(cid, 1))
                scores[cid] += float(tf) * idf
        return sorted(scores.items(), key=lambda x: -x[1])

    def best_category(self, body: dict[str, Any]) -> tuple[int | None, float, float]:
        """(category_id, raw_top1, margin top1-top2) ; raw est un score relatif interne."""
        ranked = self.rank_categories(body)
        if not ranked:
            return None, 0.0, 0.0
        top1 = ranked[0][1]
        top2 = ranked[1][1] if len(ranked) > 1 else 0.0
        return ranked[0][0], float(top1), float(top1 - top2)
