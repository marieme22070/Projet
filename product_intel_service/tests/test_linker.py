from app.services.linker_service import decide_link, rerank_score


def test_decide_link_thresholds() -> None:
    assert decide_link(0.95) == "auto_link"
    assert decide_link(0.75) == "audit"
    assert decide_link(0.3) == "draft"


def test_rerank_brand_bonus() -> None:
    base = 0.85
    s = rerank_score("apple iphone 12", "apple iphone 12 64 go", base)
    assert s >= base
