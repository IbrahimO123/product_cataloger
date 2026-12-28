from __future__ import annotations

import io
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from cataloger.core.ai_studio import ai_retouch


def _png(size=(300, 500)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 40, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def genai(monkeypatch):
    google, mod = types.ModuleType("google"), types.ModuleType("google.genai")
    mod.types = MagicMock()
    google.genai = mod
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", mod)


def _client(person: bool, identical: bool) -> MagicMock:
    image = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(
        parts=[SimpleNamespace(inline_data=SimpleNamespace(data=_png()))]))])

    def generate(model, contents, config):
        if contents[0].startswith("Does this image"):
            return SimpleNamespace(text=json.dumps({"person": person}))
        if contents[0].startswith("Image A"):
            diff = [] if identical else ["22500 became 22800"]
            return SimpleNamespace(text=json.dumps({"identical_content": identical, "differences": diff}))
        return image

    client = MagicMock()
    client.models.generate_content.side_effect = generate
    return client


def test_verified_result_is_square() -> None:
    out = ai_retouch(_client(False, True), _png(), "m", [])
    assert Image.open(io.BytesIO(out)).size == (1200, 1200)


def test_changed_text_is_rejected_after_two_attempts() -> None:
    client, problems = _client(False, False), []
    assert ai_retouch(client, _png(), "m", problems) is None
    assert "22800" in problems[-1]
    assert client.models.generate_content.call_count == 5  # pre-check + 2 x (edit, check)


def test_photo_with_a_person_is_never_redrawn() -> None:
    client, problems = _client(True, True), []
    assert ai_retouch(client, _png(), "m", problems) is None
    assert client.models.generate_content.call_count == 1
    assert "person" in problems[-1]
