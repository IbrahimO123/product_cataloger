from __future__ import annotations

import io
import os
import re
from typing import Any

from PIL import Image, ImageOps

DEFAULT_OCR_MODEL = "gemini-3.5-flash-lite"


def _normalize_ocr_model(model: str | None) -> str:
    candidate = str(
        model
        or os.getenv("GEMINI_OCR_MODEL")
        or os.getenv("GEMINI_MODEL")
        or DEFAULT_OCR_MODEL
    ).strip()
    if not candidate or candidate.startswith("gemini-2.5"):
        return DEFAULT_OCR_MODEL
    return candidate


def _to_jpeg_bytes(raw: bytes, max_side: int = 1600) -> bytes:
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
        img.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()


def extract_label_ocr_tesseract(image_bytes: bytes) -> str:
    if not image_bytes:
        return ""
    try:
        import pytesseract  # type: ignore

        cmd = str(os.getenv("TESSERACT_CMD") or "").strip()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            text = pytesseract.image_to_string(img)
            return str(text or "").strip()
    except Exception:
        return ""


def extract_label_ocr_gemini(
    client: Any,
    image_bytes: bytes,
    *,
    model: str = DEFAULT_OCR_MODEL,
    prompt: str = (
        "Transcribe all visible text, brand names, model numbers, mAh/Wh ratings, wattage, "
        "input/output specs, and stickers from this product photo accurately. Plain text only."
    ),
) -> str:
    if client is None or not image_bytes:
        return ""

    model_id = _normalize_ocr_model(model)
    try:
        from google.genai import types  # type: ignore

        try:
            payload = _to_jpeg_bytes(image_bytes)
        except Exception:
            payload = image_bytes

        resp = client.models.generate_content(
            model=model_id,
            contents=[
                prompt,
                types.Part.from_bytes(data=payload, mime_type="image/jpeg"),
            ],
        )
        return (getattr(resp, "text", "") or "").strip()
    except Exception:
        return ""


def extract_label_text_with_gemini(
    client: Any,
    image_bytes: bytes,
    *,
    model: str = DEFAULT_OCR_MODEL,
    prompt: str = (
        "Transcribe all visible text, brand names, model numbers, mAh/Wh ratings, wattage, "
        "input/output specs, and stickers from this product photo accurately. Plain text only."
    ),
) -> str:
    return extract_label_ocr_gemini(client, image_bytes, model=model, prompt=prompt)


def run_label_ocr(
    image_bytes: bytes,
    *,
    client: Any = None,
    model: str = DEFAULT_OCR_MODEL,
    prefer_gemini: bool = True,
) -> tuple[str, str]:
    """Return (text, engine_used) with Gemini Vision first and Tesseract fallback."""
    if prefer_gemini and client is not None:
        gemini_text = extract_label_ocr_gemini(client, image_bytes, model=model)
        if gemini_text:
            return gemini_text, f"gemini:{_normalize_ocr_model(model)}"

    tess_text = extract_label_ocr_tesseract(image_bytes)
    if tess_text:
        return tess_text, "tesseract"
    return "", "none"


def merge_ocr_into_row(row: dict[str, Any], ocr_text: str, *, overwrite: bool = False) -> dict[str, Any]:
    """Merge extracted OCR label text into a PIEC catalog row safely."""
    updated = dict(row or {})
    cleaned = re.sub(r"\s+", " ", str(ocr_text or "")).strip()
    if not cleaned:
        return updated

    existing_specs = str(updated.get("specs") or "").strip()
    if overwrite or not existing_specs:
        updated["specs"] = cleaned[:500]
    elif cleaned.lower() not in existing_specs.lower():
        updated["specs"] = f"{existing_specs}; {cleaned}"[:500]

    existing_desc = str(updated.get("description") or "").strip()
    if not existing_desc:
        updated["description"] = cleaned[:300]

    current_variant = str(updated.get("variants") or "").strip()
    if not current_variant or current_variant.lower() == "standard":
        match = re.search(
            r"\b(\d{3,5}\s*mAh(?:\s*,?\s*\d{1,3}\s*W)?|\d{1,3}\s*W|\b[A-Z]{2,5}[-_ ]?\d{2,5}[A-Z0-9]*\b)",
            cleaned,
        )
        if match:
            updated["variants"] = match.group(1).strip()

    return updated
