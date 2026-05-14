from app.services.text_normalizer import normalize_product_text


def test_normalize_units_go() -> None:
    p = {"name": "iphone 14 pro 128GB", "description": "", "pack_name": "", "name_fr": "", "description_fr": ""}
    t = normalize_product_text(p)
    assert "128 go" in t.lower() or "128 go" in t


def test_collapse_spaces_arabic_preserved() -> None:
    p = {"name": "هاتف   ذكي", "description": None, "pack_name": None, "name_fr": None, "description_fr": None}
    t = normalize_product_text(p)
    assert "  " not in t
