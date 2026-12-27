from __future__ import annotations

import json
import os
import re
from typing import Any

from PIL import Image, ImageOps
import io

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def _normalize_model(model: str | None) -> str:
    candidate = str(model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if not candidate or candidate.startswith("gemini-2.5"):
        return DEFAULT_MODEL
    return candidate


def _prepare_jpeg_part(raw: bytes, max_side: int = 1400) -> bytes:
    with Image.open(io.BytesIO(raw)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue()


def extract_product_metadata(
    client: Any,
    images: list[tuple[str, bytes]],
    *,
    model: str | None = None,
    context_hint: str = "",
) -> dict[str, str]:
    if client is None or not images:
        return {}

    model_id = _normalize_model(model)
    prompt = (
        "Inspect ALL attached product photos carefully (front, back, side, box text, model code, "
        "capacity, wattage, ports, promo badges). Return STRICTLY a JSON object with keys: "
        "name, category, tag, sales_percent, description, specs, colors, variants.\n"
        f"Context: {context_hint or 'none'}"
    )

    try:
        from google.genai import types  # type: ignore

        contents: list[Any] = [prompt]
        for filename, raw in images[:5]:
            try:
                jpeg_bytes = _prepare_jpeg_part(raw)
            except Exception:
                jpeg_bytes = raw
            contents.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
            contents.append(f"Photo: {filename}")

        resp = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        raw_text = (getattr(resp, "text", "") or "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return {}
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            return {}
        keys = ("name", "category", "tag", "sales_percent", "description", "specs", "colors", "variants")
        return {k: str(parsed.get(k) or "").strip() for k in keys}
    except Exception:
        return {}
