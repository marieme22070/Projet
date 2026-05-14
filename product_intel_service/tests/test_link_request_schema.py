"""LinkRequest accepts nested provider_product or flat client bodies."""

from app.api.routes_link import DecideLinkBody
from app.schemas.link import LinkRequest
from app.services.feature_builder import classify_request_dict_from_provider_product


def test_link_request_nested_unchanged() -> None:
    req = LinkRequest.model_validate(
        {"provider_product": {"name": "x", "description": "y"}, "top_k": 3}
    )
    assert req.provider_product.name == "x"
    assert req.provider_product.description == "y"
    assert req.top_k == 3


def test_link_request_flat_body() -> None:
    req = LinkRequest.model_validate(
        {"name": "حليب", "description_fr": "lait", "supplier_code": "S1"}
    )
    assert req.provider_product.name == "حليب"
    assert req.provider_product.description_fr == "lait"
    assert req.provider_product.supplier_code == "S1"
    assert req.top_k == 5


def test_link_request_product_alias() -> None:
    req = LinkRequest.model_validate({"product": {"name": "a"}, "top_k": 10})
    assert req.provider_product.name == "a"
    assert req.top_k == 10


def test_link_request_title_alias() -> None:
    req = LinkRequest.model_validate({"title": "item"})
    assert req.provider_product.name == "item"


def test_decide_link_body_maps_to_provider_fields() -> None:
    body = DecideLinkBody(text=" حليب ", description_fr="lait", supplier_code="S1")
    req = body.as_link_request()
    assert req.provider_product.name == "حليب"
    assert req.provider_product.description_fr == "lait"
    assert req.provider_product.supplier_code == "S1"


def test_classify_payload_from_provider_strips_supplier_keys() -> None:
    d = classify_request_dict_from_provider_product(
        {"name": "x", "supplier_code": "S1", "supplier_name": "ACME"}
    )
    assert d == {
        "name": "x",
        "description": None,
        "name_fr": None,
        "description_fr": None,
        "pack_name": None,
        "predict_subcategory": False,
    }
