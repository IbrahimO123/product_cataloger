"""Automatic AI studio retouch with a second-pass accuracy check.

An image model can redraw small print, so every result is compared with the source
photo and rejected on any doubt. Photos showing a person are never sent for redrawing.
"""
from __future__ import annotations

import io
import json
import os
import re
from typing import Any

from PIL import Image, ImageOps

IMAGE_MODELS: tuple[str, ...] = ("gemini-nano-banana-2.1", "gemini-3.1-flash-image")

_EDIT_PROMPT = (
    "Turn this shop photo into a professional e-commerce product photo of the SAME item. "
    "Show the whole package, front-facing, upright, with straight edges, centred on a pure white "
    "background with a soft natural shadow, filling about 88% of a square frame. "
    "Remove the table, hands, clutter, glare and shrink-wrap wrinkles. Use even light and true colours. "
    "Copy every word, number, logo and graphic exactly as it is. Do not add, remove, correct, "
    "translate or invent anything. If something is unreadable, leave it as it is."
)
_PERSON_PROMPT = (
    "Does this image show a person or a face, including one printed on packaging? "
    'Return STRICT JSON: {"person": true or false}'
)
_CHECK_PROMPT = (
    "Image A is the original product photo. Image B is a retouched copy. Compare them strictly: "
    "brand, model, every number and unit (mAh, W, V, A), other words, logos, ports, colours and shape. "
    "Differences in background, lighting, glare, wrinkles, angle and sharpness are fine. "
    'Return STRICT JSON: {"identical_content": true or false, "differences": ["..."]}. '
    "Answer false if unsure or if any text in B is garbled."
)


def _part(types: Any, raw: bytes, max_side: int = 1800) -> Any:
    with Image.open(io.BytesIO(raw)) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=93)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def _ask_json(client: Any, model: str, contents: list[Any], types: Any) -> dict[str, Any]:
    resp = client.models.generate_content(
        model=model, contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(re.search(r"\{.*\}", resp.text or "", re.DOTALL).group(0))


def _image_from(resp: Any) -> bytes | None:
    for candidate in getattr(resp, "candidates", None) or []:
        for part in getattr(candidate.content, "parts", None) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if isinstance(data, bytes) and data:
                return data
    return None


def _square(raw: bytes, size: int = 1200) -> bytes:
    with Image.open(io.BytesIO(raw)) as src:
        img = src.convert("RGB")
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    fitted = ImageOps.contain(img, (size, size), Image.Resampling.LANCZOS)
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    out = io.BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()


def ai_retouch(client: Any, raw: bytes, check_model: str, problems: list[str]) -> bytes | None:
    """Return a verified retouched PNG, or None to keep the pixel-only version."""
    if client is None:
        problems.append("no Gemini client")
        return None
    try:
        from google.genai import types  # type: ignore

        source = _part(types, raw)
        if _ask_json(client, check_model, [_PERSON_PROMPT, source], types).get("person") is not False:
            problems.append("shows a person, so it was not redrawn")
            return None
    except Exception as exc:
        problems.append(f"pre-check failed ({type(exc).__name__}: {str(exc)[:80]})")
        return None

    preferred = os.getenv("GEMINI_IMAGE_MODEL", "").strip()
    models = list(dict.fromkeys(m for m in (preferred, *IMAGE_MODELS) if m))
    rejected = 0
    for model in [models[0], *models]:
        if rejected == 2:  # each attempt costs money
            break
        try:
            resp = client.models.generate_content(
                model=model, contents=[_EDIT_PROMPT, source],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            edited = _image_from(resp)
            if edited is None:
                problems.append(f"{model}: returned no image")
                continue
            verdict = _ask_json(
                client, check_model,
                [_CHECK_PROMPT, "Image A:", source, "Image B:", _part(types, edited)], types,
            )
            if verdict.get("identical_content") is True and not verdict.get("differences"):
                return _square(edited)
            rejected += 1
            problems.append(f"rejected, content changed: {'; '.join(map(str, verdict.get('differences') or []))[:160]}")
        except Exception as exc:
            problems.append(f"{model}: {type(exc).__name__}: {str(exc)[:100]}")
    return None
