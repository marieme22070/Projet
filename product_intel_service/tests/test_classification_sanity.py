from app.services.classification_sanity import (
    coalesce_category_display,
    fr_label_garbage,
    is_bad_category_label,
    strip_bad_label_components,
    taxonomy_display_usable,
)


def test_arabic_only_category_not_bad() -> None:
    assert is_bad_category_label("", "حليب") is False
    assert is_bad_category_label("", "") is True


def test_garbage_fr_token_bad() -> None:
    assert is_bad_category_label("the", None) is True
    assert fr_label_garbage("the") is True


def test_ar_junk_in_taxonomy_bad() -> None:
    assert is_bad_category_label("Lait", "الصفا") is True


def test_coalesce_swaps_garbage_fr_for_ar() -> None:
    fr, ar = coalesce_category_display("the", "منتجات ألبان")
    assert fr == "منتجات ألبان"
    assert ar == "منتجات ألبان"


def test_coalesce_keeps_good_fr() -> None:
    fr, ar = coalesce_category_display("Yaourt", "زبادي")
    assert fr == "Yaourt"
    assert ar == "زبادي"


def test_strip_bad_ar_keeps_good_fr() -> None:
    fr, ar = strip_bad_label_components("Jus", "الصفا")
    assert fr == "Jus"
    assert ar is None


def test_coalesce_drops_brand_ar() -> None:
    fr, ar = coalesce_category_display("Jus", "الصفا")
    assert fr == "Jus"
    assert ar is None


def test_taxonomy_usable_jus_without_bad_ar() -> None:
    assert taxonomy_display_usable("Jus", "الصفا") is True
    assert taxonomy_display_usable("الصفا", None) is False
