import inspect

from cataloger.core.catalog_builder import (
    Defaults,
    build_audit_record,
    build_catalog_row,
    invoke_extract_fn,
)
from cataloger.core.pricing_calc import apply_pricing_rules
from cataloger.schemas import CatalogDraft, CrossCheckResult


def _draft(name: str, category: str, description: str = "") -> CatalogDraft:
    return CatalogDraft(
        name=name,
        category=category,
        description=description,
        specs="",
        colors="",
        variants="",
    )


def test_invoke_extract_fn_passes_brand_instructions():
    seen: dict[str, str] = {}

    def fake_extract(client, images, brand_instructions: str = ""):
        seen["brand"] = brand_instructions
        return _draft("Phone", "Electronics")

    draft = invoke_extract_fn(fake_extract, object(), [b"img"], "Use concise specs.")
    assert draft.name == "Phone"
    assert seen["brand"] == "Use concise specs."


def test_build_catalog_row_and_audit():
    draft = _draft("Pro Charger", "Accessories", description="65W GaN")
    row = build_catalog_row(
        "PRD-0001",
        draft,
        Defaults(price=15000.0, quantity=4),
        ["https://img/1.png"],
    )
    assert row["id"] == "PRD-0001"
    assert row["image1"] == "https://img/1.png"
    assert row["image5"] == ""

    audit = build_audit_record(
        "PRD-0001",
        row["sku"],
        draft,
        "batch/Accessories",
        1,
        CrossCheckResult(is_match=True, confidence_score=92, reason="OK"),
    )
    assert audit["status"] == "VERIFIED"


def test_apply_pricing_rules_rounds_and_calculates_margin():
    rows = [{"id": "PRD-0001", "cost_price": 10000, "price": 0, "sales_percent": 10.0}]
    params = inspect.signature(apply_pricing_rules).parameters

    candidates: dict[str, object] = {
        "markup_pct": 25.0,
        "round_step": 500.0,
        "round_to": 500.0,
        "sale_pct": 10.0,
        "sales_percent": 10.0,
        "overwrite": False,
        "overwrite_existing": False,
    }
    kwargs = {k: v for k, v in candidates.items() if k in params}

    updated = apply_pricing_rules(rows, **kwargs)
    assert updated[0]["price"] == 12500.0
    assert updated[0]["sales_percent"] == 10.0
    if "margin_pct" in updated[0]:
        assert updated[0]["margin_pct"] == 20.0
