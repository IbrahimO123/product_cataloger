from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

from PIL import Image

from cataloger.core.gemini_extractor import DEFAULT_MODEL as EXTRACTOR_MODEL, _normalize_model
from cataloger.core.group_overrides import apply_group_overrides, resolve_spec_note
from cataloger.core.ocr_assist import (
    DEFAULT_OCR_MODEL,
    _normalize_ocr_model,
    extract_label_ocr_gemini,
    extract_label_ocr_tesseract,
    merge_ocr_into_row,
)
from cataloger.core.piec_template import (
    PIEC_COLUMNS,
    build_piec_row,
    normalize_piec_rows,
    piec_rows_to_csv_bytes,
    prepare_studio_snap_bytes,
)
from cataloger.core.product_grouping import group_product_views, order_product_views
from cataloger.workers.cloudinary_worker import upload_group_assets


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (200, 200)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_group_product_views_keeps_angles_together_and_orders_front_first() -> None:
    front = _make_png((20, 40, 180))
    back = _make_png((25, 45, 185))
    side = _make_png((30, 50, 190))

    uploads = [
        SimpleNamespace(name="oraimo_side.png"),
        SimpleNamespace(name="oraimo_back.png"),
        SimpleNamespace(name="oraimo_front.png"),
    ]
    byte_map = {
        "oraimo_side.png": side,
        "oraimo_back.png": back,
        "oraimo_front.png": front,
    }

    grouped = group_product_views(uploads, byte_map, hash_threshold=20, hist_threshold=0.5)
    assert len(grouped) == 1
    _, items = grouped[0]
    assert [it.name for it in items] == ["oraimo_front.png", "oraimo_back.png", "oraimo_side.png"]

    ordered = order_product_views(list(reversed(uploads)), byte_map=byte_map)
    assert ordered[0].name == "oraimo_front.png"


def test_group_product_views_separates_same_brand_products_by_text() -> None:
    img_a = _make_png((15, 15, 15))
    img_b = _make_png((16, 16, 16))

    uploads = [
        SimpleNamespace(name="oraimo_10000mah_20w_front.png"),
        SimpleNamespace(name="oraimo_20000mah_45w_front.png"),
    ]
    byte_map = {
        "oraimo_10000mah_20w_front.png": img_a,
        "oraimo_20000mah_45w_front.png": img_b,
    }

    grouped = group_product_views(uploads, byte_map, hash_threshold=30, hist_threshold=0.9)
    assert len(grouped) == 2


def test_split_overrides_and_spec_note_fallback() -> None:
    uploads = [
        SimpleNamespace(name="box_a.png"),
        SimpleNamespace(name="box_b.png"),
    ]
    grouped = [("grp_01_box_a", uploads)]
    overrides = {
        "split_groups": {"grp_01_box_a": [["box_a.png"], ["box_b.png"]]},
        "spec_notes": {"box_a": "Oraimo 10000mAh", "box_b": "Oraimo 20000mAh"},
    }

    updated, warnings = apply_group_overrides(grouped, overrides)
    assert warnings == []
    assert len(updated) == 2
    assert resolve_spec_note(overrides["spec_notes"], updated[0][0], updated[0][1]) == "Oraimo 10000mAh"
    assert resolve_spec_note(overrides["spec_notes"], updated[1][0], updated[1][1]) == "Oraimo 20000mAh"


def test_rembg_fallback_reports_diagnostic_and_uploads_clean_image() -> None:
    raw = _make_png((200, 100, 50))
    snap_bytes, mode = prepare_studio_snap_bytes(raw, use_rembg=False, white_bg=True)
    assert len(snap_bytes) > 0
    assert mode == "pillow_studio"

    uploaded_calls: list[tuple[str, int, int]] = []
    diagnostics: list[str] = []

    def fake_upload(payload: bytes, filename: str, index: int) -> str:
        uploaded_calls.append((filename, index, len(payload)))
        return f"https://res.cloudinary.com/demo/image/upload/img{index}.png"

    cfg: dict[str, Any] = {
        "do_cloudinary": True,
        "clear_images": True,
        "use_rembg": True,
        "rembg_model": "nonexistent_model_for_test",
        "bypass_upload_cache": True,
        "upload_byte_map": {"p1_front.png": raw},
        "cloudinary_upload_fn": fake_upload,
        "ai_errors_sink": diagnostics,
    }
    assets = upload_group_assets([SimpleNamespace(name="p1_front.png")], cfg)
    assert len(assets) == 1
    assert assets[0]["url"].endswith("img1.png")
    assert any("fell back" in d or "session_unavailable" in d or "pillow_fallback" in d for d in diagnostics)


def test_model_normalization_and_ocr_assist_exports() -> None:
    assert EXTRACTOR_MODEL == "gemini-3.5-flash-lite"
    assert DEFAULT_OCR_MODEL == "gemini-3.5-flash-lite"
    assert _normalize_model("gemini-2.5-flash") == "gemini-3.5-flash-lite"
    assert _normalize_ocr_model("gemini-2.5-pro") == "gemini-3.5-flash-lite"

    assert extract_label_ocr_tesseract(b"") == ""
    assert extract_label_ocr_gemini(None, _make_png((1, 2, 3))) == ""

    merged = merge_ocr_into_row(
        {"id": "PRD-0001", "name": "Power Bank", "specs": "", "description": "", "variants": "Standard"},
        "OPB-1302 20000mAh 22.5W fast charge",
    )
    assert "20000mAh" in merged["specs"]
    assert merged["variants"] != "Standard"


def test_piec_row_and_csv_export_schema() -> None:
    items = [SimpleNamespace(name="front.png"), SimpleNamespace(name="back.png")]
    row = build_piec_row(
        "grp_01_powerbank",
        items,
        {
            "row_index": 1,
            "default_price": 10000,
            "markup_pct": 10,
            "ai_extraction": {
                "name": "Oraimo Traveler 3 Byte",
                "category": "Power Banks",
                "tag": "FLASH",
                "sales_percent": "10",
                "description": "Fast charging power bank.",
                "specs": "27000mAh, 130W",
                "colors": "Black",
                "variants": "27000mAh",
            },
            "uploaded_assets": [
                {"name": "front.png", "url": "https://example.com/1.png"},
                {"name": "back.png", "url": "https://example.com/2.png"},
            ],
        },
    )
    assert row["price"] == 11000.0
    assert row["image1"] == "https://example.com/1.png"
    assert row["image2"] == "https://example.com/2.png"

    normalized = normalize_piec_rows([row])
    assert list(normalized[0].keys()) == PIEC_COLUMNS
    csv_bytes = piec_rows_to_csv_bytes(normalized)
    assert b"image1,image2,image3,image4,image5" in csv_bytes
