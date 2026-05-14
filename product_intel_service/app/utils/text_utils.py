"""Petits helpers texte (concat sécurisée, None-safe)."""

from __future__ import annotations


def safe_str(value: object | None) -> str:
    if value is None:
        return ""
    return str(value).strip()


def join_non_empty(parts: list[str | None], sep: str = " ") -> str:
    cleaned = [p.strip() for p in parts if p and str(p).strip()]
    return sep.join(cleaned)
