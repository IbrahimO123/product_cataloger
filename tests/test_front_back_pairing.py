"""Two ratings of one brand whose back faces are identical artwork (Gemini mocked)."""
from __future__ import annotations

import io
import json
import sys
import types
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from cataloger.core import product_grouping as pg

NAMES = [
    "WhatsApp_Image_2026-12-23_at_4.09.07_PM_1.jpeg",
    "WhatsApp_Image_2026-12-23_at_4.09.07_PM.jpeg",
    "WhatsApp_Image_2026-12-23_at_4.09.10_PM_2.jpeg",
    "WhatsApp_Image_2026-12-23_at_4.09.10_PM.jpeg",
]
BACK = {"view": "back", "brand": "New Age", "model_code": "CA08008", "text": "Your Gadgets Bestie"}
ENTRIES = [
    BACK,
    {**BACK, "model_code": "CA88008"},  # certification number misread differently
    {"view": "front", "brand": "NEW AGE", "capacity_mah_or_wh": "33000", "wattage": "20W"},
    {"view": "front", "brand": "New Age", "capacity_mah_or_wh": "22500mAh", "text": "5V/3A"},
]


def _png(shade: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (60, 90), (200, shade, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def genai(monkeypatch):
    google, genai = types.ModuleType("google"), types.ModuleType("google.genai")
    genai.types = MagicMock()
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setattr(pg, "extract_label_ocr_tesseract", lambda raw: "")


def _run(order):
    client = MagicMock()

    def generate(**kwargs):
        reply = {"items": [{"index": i, **ENTRIES[n]} for i, n in enumerate(order)]}
        return SimpleNamespace(text=json.dumps(reply))

    client.models.generate_content.side_effect = generate
    uploads = [SimpleNamespace(name=NAMES[n]) for n in order]
    byte_map = {NAMES[n]: _png(40 + n * 10) for n in order}
    groups = pg.group_product_views(uploads, byte_map, client=client)
    return groups, byte_map, client


@pytest.mark.parametrize("order", list(permutations(range(4))))
def test_two_products_front_first_in_any_upload_order(genai, order):
    pg._PHOTO_VIEWS.clear()
    pg._CLASSIFY_CACHE.clear()
    groups, byte_map, _ = _run(order)
    assert len(groups) == 2
    for _key, items in groups:
        numbers = [NAMES.index(it.name) for it in items]
        assert numbers[0] in (2, 3) and numbers[1] in (0, 1)
        # Later re-ordering (extraction, upload) must keep the rating face first.
        assert pg.order_product_views(items[::-1], byte_map=byte_map) == items


def test_rerun_reuses_classification(genai):
    _run((0, 1, 2, 3))
    _groups, _bytes, client = _run((0, 1, 2, 3))
    client.models.generate_content.assert_not_called()


def test_failure_is_flagged(genai):
    client = MagicMock()
    client.models.generate_content.side_effect = RuntimeError("503")
    pg.group_product_views([SimpleNamespace(name=NAMES[0])], {NAMES[0]: _png(1)}, client=client)
    assert pg.last_classification_failed
