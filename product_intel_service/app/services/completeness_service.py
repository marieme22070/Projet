from __future__ import annotations

from typing import Any


def _filled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0
    return True


def compute_score(product: dict[str, Any]) -> int:
    """
    Score simple 0-100 base sur:
    - name
    - description
    - category
    - attributes
    """
    score = 0
    if _filled(product.get("name") or product.get("name_fr")):
        score += 30
    if _filled(product.get("description") or product.get("description_fr")):
        score += 25
    if _filled(product.get("category_id")) or _filled(product.get("predicted_category_id")):
        score += 25
    if _filled(product.get("attributes")):
        score += 20
    return min(100, max(0, score))

