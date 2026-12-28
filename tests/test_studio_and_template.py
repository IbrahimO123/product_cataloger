from __future__ import annotations

import io
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image, ImageDraw

from cataloger.core import studio_image as si
from cataloger.core.piec_template import format_specs, piec_rows_to_csv_bytes


def _photo() -> bytes:
    img = Image.new("RGB", (600, 900), (90, 80, 70))
    ImageDraw.Draw(img).polygon([(120, 160), (470, 150), (490, 700), (110, 710)], fill=(30, 160, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _client(monkeypatch, reply: str) -> MagicMock:
    google, genai = types.ModuleType("google"), types.ModuleType("google.genai")
    genai.types = MagicMock()
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text=reply)
    return client


def test_box_is_straightened_onto_square_white_canvas(monkeypatch) -> None:
    reply = '{"is_box": true, "corners": [[178,200],[167,783],[778,817],[789,183]]}'
    out = Image.open(io.BytesIO(si.box_studio_shot(_photo(), _client(monkeypatch, reply), "m")))
    assert out.size == (1200, 1200)
    assert out.getpixel((5, 5)) == (255, 255, 255)
    r, g, b = out.getpixel((600, 600))
    assert g > r and g > b


def test_bad_or_missing_corners_fall_back(monkeypatch) -> None:
    for reply in ('{"is_box": false}', "oops", '{"is_box": true, "corners": [[0,0],[10,10]]}',
                  '{"is_box": true, "corners": [[0,0],[900,900],[0,900],[900,0]]}'):
        assert si.box_studio_shot(_photo(), _client(monkeypatch, reply), "m") is None
    assert si.box_studio_shot(_photo(), None, "m") is None


def test_specs_use_pipe_layout() -> None:
    assert format_specs({"Model": "A1420", "Input": "5V=3A, 9V=2A"}) == "Model: A1420 | Input: 5V=3A, 9V=2A"
    assert format_specs("Model: X;\n- Warranty: 12 Months") == "Model: X | Warranty: 12 Months"


def test_export_matches_template_columns() -> None:
    lines = piec_rows_to_csv_bytes([{"id": "PRD-0001", "name": "X", "sales_percent": 15}]).decode().splitlines()
    assert lines[0].split(",")[6] == "sale_percent"
    assert lines[1].split(",")[0] == "" and lines[1].split(",")[6] == "0.15"
