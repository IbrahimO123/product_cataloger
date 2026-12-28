import glob
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from cataloger.core import product_library as lib
from cataloger.core.export_check import check_rows
from cataloger.core.photo_quality import photo_problems
from cataloger.core.piec_template import build_piec_row, extract_product_with_gemini

GOOD = {
    "name": "New Age 20000mAh Power Bank", "category": "Power Banks", "price": 15000,
    "description": "A solid power bank.", "variants": "Standard",
    "specs": "Model: A1 | Capacity: 20000mAh | Warranty: 365 Days",
    "image1": "https://x/1.png", "image2": "https://x/2.png",
}


def _jpeg(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _textured(level=130, size=1200):
    noise = np.random.default_rng(1).integers(-60, 60, (size // 8, size // 8))
    pixels = np.clip(level + noise, 0, 250).astype(np.uint8)
    return Image.fromarray(pixels).resize((size, size), Image.Resampling.NEAREST).convert("RGB")


def test_good_row_passes():
    assert check_rows([GOOD]) == []


def test_weak_and_duplicate_rows_are_flagged():
    weak = {"name": "New Age", "category": "Power Banks", "price": 0, "image1": "photo.jpg"}
    report = dict(check_rows([GOOD, weak, GOOD]))
    text = " ".join(report["2. New Age"])
    for expected in ("No price", "incomplete", "thin", "mAh", "description", "Only one photo", "upload"):
        assert expected in text
    assert "duplicate" in " ".join(report["3. New Age 20000mAh Power Bank"])


def test_photo_warnings():
    good = _textured()
    assert photo_problems(_jpeg(good)) == []
    assert any("Blurry" in p for p in photo_problems(_jpeg(good.filter(ImageFilter.GaussianBlur(4)))))
    assert any("dark" in p for p in photo_problems(_jpeg(good.point(lambda v: v // 4))))
    glare = good.copy()
    ImageDraw.Draw(glare).ellipse((400, 400, 700, 700), fill="white")
    assert any("Glare" in p for p in photo_problems(_jpeg(glare)))
    framed = Image.new("RGB", (1200, 1200), "white")
    framed.paste(_textured(size=600), (300, 300))
    assert not any("Glare" in p for p in photo_problems(_jpeg(framed)))
    assert any("resolution" in p for p in photo_problems(_jpeg(_textured(size=640))))
    assert photo_problems(b"junk")


@pytest.mark.parametrize("path", sorted(glob.glob("inbox_photos/**/*.jpg", recursive=True)) or [None])
def test_real_photos_are_not_nagged(path):
    if path is None:
        pytest.skip("no sample photos")
    with open(path, "rb") as handle:
        assert photo_problems(handle.read()) == []


def test_library_save_update_and_restore(tmp_path):
    path = tmp_path / "library.json"
    assert lib.save_products([GOOD, {"name": "No price item"}], path) == 1
    lib.save_products([{**GOOD, "price": 17000, "image1": "local.jpg"}], path)
    (entry,) = lib.load_library(path).values()
    assert entry["price"] == 17000 and entry["image1"] == "https://x/1.png" and "id" not in entry
    other = tmp_path / "other.json"
    assert lib.import_library(path.read_bytes(), other) == 1
    with pytest.raises(ValueError):
        lib.import_library(b'{"a": 1}', other)
    assert lib.restock_row(entry, 18000, 5)["quantity"] == 5
    assert check_rows([lib.restock_row(entry, 18000, 5)]) == []


def test_damaged_library_is_kept(tmp_path):
    path = tmp_path / "library.json"
    path.write_text("{broken", encoding="utf-8")
    assert lib.load_library(path) == {}
    assert (tmp_path / "library.damaged.json").read_text() == "{broken"


def test_restock_skips_extraction():
    cfg = {"client": None, "library_by_file": {"a.jpg": GOOD}, "price_by_file": {"a.jpg": 16000},
           "keep_photo_order": True}
    fields, status, error = extract_product_with_gemini("g", ["a.jpg"], cfg)
    assert (status, error, fields["name"]) == ("library", "", GOOD["name"])
    row = build_piec_row("g", ["a.jpg"], cfg)
    assert row["specs"] == GOOD["specs"] and row["price"] == 16000 and row["_ai_status"] == "library"
