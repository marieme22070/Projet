"""
Extraction d'attributs techniques par regex / heuristiques (électronique, parfums, etc.).
"""

from __future__ import annotations

import re
from typing import Any

from app.utils.text_utils import join_non_empty, safe_str


def _base_text(name: str | None, desc: str | None) -> str:
    return join_non_empty([safe_str(name), safe_str(desc)], sep=" ")


def _conf(val: str | None, base: float = 0.55) -> float:
    return base if val else 0.0


def extract_attributes(
    name: str | None,
    description: str | None,
    predicted_category_id: int | None = None,
    predicted_subcategory_id: int | None = None,
) -> tuple[dict[str, str | None], dict[str, float], dict[str, str]]:
    """
    Retourne (attributs, confiance, source).
    Les clés demandées par l'API sont brand, storage, ram, color, size, volume, weight.
    """
    _ = predicted_category_id, predicted_subcategory_id  # réservé pour raffinage futur
    text = _base_text(name, description)
    t = text
    lower = t.lower()

    attributes: dict[str, str | None] = {
        "brand": None,
        "storage": None,
        "ram": None,
        "color": None,
        "size": None,
        "volume": None,
        "weight": None,
    }
    source: dict[str, str] = {}
    conf: dict[str, float] = {k: 0.0 for k in attributes}

    # Marque (heuristique mots en tête capitalisés / marques fréquentes)
    brand_match = re.search(
        r"(?i)\b(apple|samsung|xiaomi|huawei|oppo|iphone|dell|hp|lenovo|lg|bosch|philips|dyson|chanel|dior|nivea)\b",
        lower,
    )
    if brand_match:
        attributes["brand"] = brand_match.group(1).title()
        source["brand"] = "heuristic"
        conf["brand"] = 0.62

    # Stockage téléphone / SSD
    stor = re.search(r"(?i)\b(\d+)\s*(go|gb|tb)\b", lower)
    if stor:
        attributes["storage"] = f"{stor.group(1)} {stor.group(2).lower()}"
        source["storage"] = "regex"
        conf["storage"] = 0.72

    ram = re.search(r"(?i)\b(\d+)\s*(go|gb)\s*(de\s*)?(ram)\b", lower)
    if ram:
        attributes["ram"] = f"{ram.group(1)} go"
        source["ram"] = "regex"
        conf["ram"] = 0.70

    vol = re.search(r"(?i)\b(\d+)\s*ml\b|\b(\d+)ml\b", lower)
    if vol:
        ml = vol.group(1) or vol.group(2)
        attributes["volume"] = f"{ml} ml"
        source["volume"] = "regex"
        conf["volume"] = 0.68

    weight = re.search(r"(?i)\b(\d+(?:[.,]\d+)?)\s*(kg|g|gr)\b", lower)
    if weight:
        attributes["weight"] = f"{weight.group(1)} {weight.group(2).lower()}"
        source["weight"] = "regex"
        conf["weight"] = 0.65

    size = re.search(r"(?i)\b(\d+)\s*(cm|mm)\b", lower)
    if size:
        attributes["size"] = f"{size.group(1)} {size.group(2).lower()}"
        source["size"] = "regex"
        conf["size"] = 0.64

    colors = [
        "noir",
        "blanc",
        "bleu",
        "rouge",
        "vert",
        "jaune",
        "rose",
        "violet",
        "gris",
        "argent",
        "or",
        "gold",
        "black",
        "white",
        "red",
        "green",
        "blue",
        "أحمر",
        "أزرق",
        "أسود",
        "أبيض",
    ]
    for c in colors:
        if re.search(rf"(?i)\b{re.escape(c)}\b", t):
            attributes["color"] = c
            source["color"] = "regex"
            conf["color"] = 0.58
            break

    for k, v in attributes.items():
        if v is None:
            conf[k] = 0.0
            source.pop(k, None)
        else:
            conf[k] = max(conf.get(k, 0.0), _conf(v))

    return attributes, conf, source
