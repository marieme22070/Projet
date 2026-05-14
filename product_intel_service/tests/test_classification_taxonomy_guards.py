"""Garde-fous taxonomie / fuite titre produit."""

from __future__ import annotations

from app.services.classification_sanity import (
    category_label_matches_product_title_exact,
    is_bad_category_label,
    normalize_for_taxonomy_policy,
    strip_bad_label_components,
)


def test_normalize_ar_brand_matches_bad_list() -> None:
    assert is_bad_category_label(None, "الصفا") is True
    raw = "\u0640الصفا\u0640"
    assert is_bad_category_label(None, raw) is True


def test_strip_bad_ar_merges_key_with_clean_fr() -> None:
    fr, ar = strip_bad_label_components("Jus", "الصفا")
    assert "Jus" in (fr or "")
    assert ar is None


def test_title_exact_leak_detection() -> None:
    body = {"name_fr": "Yaourt nature", "name_ar": "", "name": "Yaourt nature"}
    assert category_label_matches_product_title_exact("Yaourt nature", None, body) is True
    assert category_label_matches_product_title_exact("Jus", None, body) is False


def test_normalize_for_taxonomy_policy_nfkc() -> None:
    assert len(normalize_for_taxonomy_policy("  test\u0640 ")) >= 4
