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
    monkeypatch.setattr(si, "find_box", lambda _img: None)  # exercise the Gemini path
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
                  '{"is_box": true, "corners": [[0,0],[0,500],[0,900],[900,0]]}'):
        assert si.box_studio_shot(_photo(), _client(monkeypatch, reply), "m") is None
    assert si.box_studio_shot(_photo(), None, "m") is None


def test_specs_use_pipe_layout() -> None:
    assert format_specs({"Model": "A1420", "Input": "5V=3A, 9V=2A"}) == "Model: A1420 | Input: 5V=3A, 9V=2A"
    assert format_specs("Model: X;\n- Warranty: 12 Months") == "Model: X | Warranty: 12 Months"


def test_export_matches_template_columns() -> None:
    lines = piec_rows_to_csv_bytes([{"id": "PRD-0001", "name": "X", "sales_percent": 15}]).decode().splitlines()
    assert lines[0].split(",")[6] == "sale_percent"
    assert lines[1].split(",")[0] == "" and lines[1].split(",")[6] == "0.15"


def test_box_detection_retries_a_failed_call(monkeypatch) -> None:
    client = _client(monkeypatch, "")
    good = '{"is_box": true, "corners": [[178,200],[167,783],[778,817],[789,183]]}'
    client.models.generate_content.side_effect = [RuntimeError("503"), SimpleNamespace(text=good)]
    assert si.box_studio_shot(_photo(), client, "m") is not None


def test_corner_order_does_not_matter() -> None:
    square = [(100, 100), (500, 110), (490, 700), (110, 690)]
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]):
        assert si.order_corners([square[i] for i in order], 600, 900) == square


def test_sideways_box_is_turned_upright(monkeypatch) -> None:
    reply = '{"is_box": true, "corners": [[178,200],[167,783],[778,817],[789,183]], "rotate_clockwise": 90}'
    out = Image.open(io.BytesIO(si.box_studio_shot(_photo(), _client(monkeypatch, reply), "m")))
    # The portrait box becomes landscape: white above, product at the sides.
    assert out.getpixel((600, 150)) == (255, 255, 255)
    assert out.getpixel((110, 600)) != (255, 255, 255)


def test_failure_reason_is_reported(monkeypatch) -> None:
    problems: list[str] = []
    assert si.box_studio_shot(_photo(), _client(monkeypatch, '{"is_box": false}'), "m", problems) is None
    assert "not a box" in problems[-1]


def test_manual_crop_needs_no_gemini() -> None:
    crop = {"corners": [[20, 18], [78, 17], [82, 78], [18, 79]], "turn": 0}
    out = Image.open(io.BytesIO(si.manual_box_shot(_photo(), crop)))
    assert out.size == (1200, 1200)
    r, g, b = out.getpixel((600, 600))
    assert g > r and g > b


def test_bowed_edges_come_out_straight() -> None:
    img = Image.new("RGB", (600, 800), (235, 235, 235))
    left = [(120 + 14 * (1 - ((y - 400) / 250) ** 2), y) for y in range(150, 651, 10)]  # bent inward
    ImageDraw.Draw(img).polygon(left + [(470, 650), (470, 150)], fill=(200, 40, 30))
    flat = si.straighten(img, [(120, 150), (470, 150), (470, 650), (120, 650)])
    for y in range(40, flat.height - 40, 50):
        r, g, _ = flat.getpixel((3, y))
        assert r - g > 80, f"table showing at row {y}"


def test_detection_error_keeps_the_whole_photo(monkeypatch) -> None:
    from cataloger.core.piec_template import prepare_studio_snap_bytes

    client = _client(monkeypatch, "garbled")
    _bytes, mode = prepare_studio_snap_bytes(_photo(), client=client)
    assert mode == "whole_photo"


def test_local_detector_needs_no_gemini() -> None:
    img = Image.new("RGB", (600, 900), (222, 220, 215))
    ImageDraw.Draw(img).polygon([(130, 170), (470, 162), (476, 700), (126, 708)], fill=(190, 45, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    out = Image.open(io.BytesIO(si.box_studio_shot(buf.getvalue(), None, "m")))
    assert out.size == (1200, 1200)
    r, g, _ = out.getpixel((600, 600))
    assert r - g > 80


def test_local_detector_declines_a_blank_table() -> None:
    from cataloger.core.local_box import find_box

    assert find_box(Image.new("RGB", (600, 900), (220, 220, 215))) is None
