from app.services.feature_builder import build_text_for_tfidf, build_training_text


def test_manual_tokens_present() -> None:
    p = {
        "name": "Eau 500 ml",
        "description": "",
        "pack_name": "",
        "name_fr": "",
        "description_fr": "",
    }
    t = build_text_for_tfidf(p)
    assert "HAS_DIGITS" in t
    assert "UNIT_ML" in t or "500ml" in t.replace(" ", "")


def test_training_text_appends_excel_category_labels_twice() -> None:
    row = {
        "nom_fr": "Beurre demi-sel",
        "nom_ar": "زبدة مملحة",
        "description": "",
        "category_fr": "Beurre",
        "category_ar": "زبدة",
    }
    t = build_training_text(row)
    assert "Beurre" in t
    assert "زبدة" in t
    assert t.count("Beurre") >= 2


def test_tfidf_expands_when_arabic_category_label_in_text() -> None:
    display = {1: {"fr": "Jus", "ar": "عصير"}}
    p = {
        "name": "x",
        "description": "",
        "pack_name": "",
        "name_fr": "عصير برتقال",
        "description_fr": "",
    }
    t = build_text_for_tfidf(p, category_display=display)
    assert "عصير" in t
    assert "Jus" in t
