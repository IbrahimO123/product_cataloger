"""Faded-box edge cases with Gemini and Tesseract mocked (no network, no real OCR)."""
from __future__ import annotations

import io
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from cataloger.core import piec_template as piec
from cataloger.core import product_grouping as pg


def _png(color: tuple[int, int, int] = (20, 40, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def fake_genai(monkeypatch):
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai.types = MagicMock()
    google.genai = genai
    for name, mod in (("google", google), ("google.genai", genai), ("google.genai.types", genai.types)):
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def tesseract(monkeypatch):
    """Set the text Tesseract 'reads' for each image, keyed by the image bytes."""
    texts: dict[bytes, str] = {}
    monkeypatch.setattr(pg, "extract_label_ocr_tesseract", lambda raw: texts.get(raw, ""))
    return texts


def _client(signatures: str | Exception) -> MagicMock:
    client = MagicMock()

    def generate(**kwargs):
        if "Read the product identity" in kwargs["contents"][0]:
            if isinstance(signatures, Exception):
                raise signatures
            return SimpleNamespace(text=signatures)
        return SimpleNamespace(text="")  # view ordering: keep heuristic order

    client.models.generate_content.side_effect = generate
    return client


def _group(names: list[str], images: list[bytes], **kwargs):
    uploads = [SimpleNamespace(name=n) for n in names]
    return pg.group_product_views(uploads, dict(zip(names, images)), **kwargs)


def _signatures(*texts: str) -> str:
    return json.dumps({"items": [{"index": i, "text": t} for i, t in enumerate(texts)]})


@pytest.mark.parametrize("gemini_reply", [RuntimeError("503"), "not json", _signatures("", "")])
def test_tesseract_takes_over_and_splits_capacities(tesseract, gemini_reply):
    a, b = _png((20, 40, 180)), _png((21, 41, 181))
    tesseract.update({a: "oraimo 10000mAh", b: "oraimo 20000mAh"})
    assert len(_group(["a.png", "b.png"], [a, b], client=_client(gemini_reply))) == 2


def test_faded_back_with_no_text_stays_with_front(tesseract):
    a, b = _png((20, 40, 180)), _png((21, 41, 181))
    client = _client(_signatures("oraimo OPB-1302 20000mAh", ""))
    assert len(_group(["a.png", "b.png"], [a, b], client=client)) == 1


@pytest.mark.parametrize("names", [["IMG_1234.jpg", "IMG_1235.jpg"],
                                   ["IMG-20261224-WA0003.jpg", "IMG-20261224-WA0004.jpg"]])
def test_camera_filenames_are_not_model_codes(tesseract, names):
    assert len(_group(names, [_png(), _png()])) == 1


@pytest.mark.parametrize("front,back", [
    ("20000mAh 22.5W", "USB 20 up to 22.5W"),
    ("10,000mAh", "10000mAh"),
    ("OPB-1302", "input 5V output 22.5W OPB-1302"),
])
def test_label_noise_does_not_split_one_product(tesseract, front, back):
    a, b = _png((20, 40, 180)), _png((21, 41, 181))
    tesseract.update({a: front, b: back})
    assert len(_group(["a.png", "b.png"], [a, b])) == 1


def test_extraction_retries_then_falls_back_without_repeating_models(monkeypatch, tmp_path):
    monkeypatch.setattr(piec.time, "sleep", lambda _s: None)
    calls: list[str] = []

    def generate(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) <= 2:
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(text='{"name": "Faded Box"}')

    client = MagicMock()
    client.models.generate_content.side_effect = generate
    fields, status, error = piec.extract_product_with_gemini(
        "grp_01", [SimpleNamespace(name="a.png")],
        {"client": client, "gemini_model": "gemini-3.5-flash-lite", "max_retries": 2,
         "upload_byte_map": {"a.png": _png()}, "memory_path": str(tmp_path / "m.json")},
    )
    assert fields["name"] == "Faded Box" and error == ""
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash"]
