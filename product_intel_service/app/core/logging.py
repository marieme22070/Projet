"""
Configuration du logging applicatif (stdout, niveau configurable).
"""

from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    """Initialise le logger root une seule fois avec un format lisible."""
    root = logging.getLogger()
    if root.handlers:
        return
    numeric = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(fmt)
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_extra(logger: logging.Logger, message: str, **kwargs: Any) -> None:
    """Helper pour logs avec contexte clé=valeur."""
    parts = " ".join(f"{k}={v!r}" for k, v in kwargs.items())
    logger.info("%s | %s", message, parts)
