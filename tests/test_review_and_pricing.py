from __future__ import annotations

from types import SimpleNamespace

from cataloger.core.group_overrides import apply_group_overrides, make_front, move_photo
from cataloger.core.piec_template import build_piec_row, rows_without_price

A, B, C = (SimpleNamespace(name=f"{n}.jpg") for n in "abc")


def _names(grouped):
    return [[i.name for i in items] for _k, items in grouped]


def test_make_front_and_move_photo_are_applied() -> None:
    layout = [["a.jpg", "b.jpg"], ["c.jpg"]]
    grouped = [("grp_01_a", [A, B]), ("grp_02_c", [C])]
    swapped, _ = apply_group_overrides(grouped, {"layout": make_front(layout, "b.jpg")})
    assert _names(swapped) == [["b.jpg", "a.jpg"], ["c.jpg"]]
    moved, _ = apply_group_overrides(grouped, {"layout": move_photo(layout, "b.jpg", 1)})
    assert _names(moved) == [["a.jpg"], ["c.jpg", "b.jpg"]]
    assert move_photo(layout, "b.jpg", None) == [["a.jpg"], ["c.jpg"], ["b.jpg"]]
    assert move_photo(layout, "c.jpg", 0) == [["a.jpg", "b.jpg", "c.jpg"]]


def test_new_uploads_survive_a_saved_layout() -> None:
    out, _ = apply_group_overrides([("grp_01_a", [A, B]), ("grp_02_c", [C])], {"layout": [["b.jpg", "a.jpg"]]})
    assert _names(out) == [["b.jpg", "a.jpg"], ["c.jpg"]]


def test_entered_price_stock_and_order_reach_the_row(tmp_path) -> None:
    row = build_piec_row("grp_01_b", [B, A], {
        "ai_extraction": {"name": "X"}, "keep_photo_order": True, "markup_pct": 25, "default_price": 100,
        "price_by_file": {"a.jpg": 18500.0}, "stock_by_file": {"a.jpg": 7},
        "memory_path": str(tmp_path / "m.json"),
    })
    assert (row["price"], row["quantity"], row["image1"], row["image2"]) == (18500.0, 7, "b.jpg", "a.jpg")


def test_missing_price_blocks_export() -> None:
    assert rows_without_price([{"name": "A", "price": 0}, {"name": "B", "price": "₦15,000 - ₦22,000"}]) == ["A"]
