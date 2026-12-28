"""Studio photos for boxed products: locate the package, straighten it, centre it on white.

Pixels come only from the original photo (crop, perspective fix, mild exposure),
so printed text and artwork are never redrawn.
"""
from __future__ import annotations

import io
import json
import re
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

_PROMPT = (
    "Find the main product package in this photo. Ignore tables, paper, laptops, hands and feet. "
    "If it is a flat-faced rectangular box, return the 4 corners of the face turned to the camera, "
    "ordered top-left, top-right, bottom-right, bottom-left OF THE PRINTED DESIGN AS READ UPRIGHT "
    "(if the box lies sideways, the first corner is the design's own top-left, not the photo's), "
    "each as [y, x] normalised to 0-1000. "
    "Include the whole face; never cut off printed text. "
    'Return STRICT JSON: {"is_box": true, "corners": [[y,x],[y,x],[y,x],[y,x]]} '
    'or {"is_box": false} for anything that is not a rectangular box.'
)


def locate_package(client: Any, model_id: str, img: Image.Image) -> list[tuple[float, float]] | None:
    """Return 4 pixel corners (x, y), or None if there is no usable box."""
    if client is None:
        return None
    try:
        from google.genai import types  # type: ignore

        small = img.convert("RGB")
        small.thumbnail((1400, 1400))
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=88)
        resp = client.models.generate_content(
            model=model_id,
            contents=[_PROMPT, types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        match = re.search(r"\{.*\}", getattr(resp, "text", "") or "", re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
        if not data.get("is_box"):
            return None
        pts = [(float(x) * img.width / 1000, float(y) * img.height / 1000) for y, x in data["corners"]]
        return pts if _is_sane(pts, img.width, img.height) else None
    except Exception:
        return None


def _is_sane(pts: list[tuple[float, float]], width: int, height: int) -> bool:
    """Four in-frame corners, clockwise and convex, covering a plausible share of the photo."""
    if len(pts) != 4 or any(not (0 <= x <= width and 0 <= y <= height) for x, y in pts):
        return False
    crosses = []
    for i in range(4):
        (ax, ay), (bx, by), (cx, cy) = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        crosses.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    if not all(c > 0 for c in crosses):
        return False
    area = abs(sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))) / 2
    return 0.08 <= area / (width * height) <= 0.97


def straighten(img: Image.Image, corners: list[tuple[float, float]]) -> Image.Image:
    """Perspective-correct the quadrilateral into a rectangle."""
    tl, tr, br, bl = [np.array(p, dtype=float) for p in corners]
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    rows, values = [], []
    for (x, y), (u, v) in zip([(0, 0), (w, 0), (w, h), (0, h)], [tl, tr, br, bl]):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values.extend([u, v])
    coeffs = np.linalg.solve(np.array(rows, dtype=float), np.array(values, dtype=float))
    return img.convert("RGB").transform(
        (w, h), Image.Transform.PERSPECTIVE, tuple(coeffs), Image.Resampling.BICUBIC
    )


def brighten(img: Image.Image) -> Image.Image:
    """Lift dim indoor shots. One gain for all channels, so brand colours keep their hue."""
    rgb = img.convert("RGB")
    high = float(np.percentile(np.asarray(rgb.convert("L")), 99))
    gain = min(1.4, max(1.0, 245.0 / max(high, 1.0)))
    rgb = rgb.point(lambda p: min(255, int(p * gain + 0.5)))
    rgb = ImageEnhance.Color(rgb).enhance(1.05)
    return rgb.filter(ImageFilter.UnsharpMask(radius=1.5, percent=60, threshold=3))


def studio_canvas(product: Image.Image, size: int = 1200, margin: float = 0.06) -> Image.Image:
    """Centre on a square white canvas with a soft shadow."""
    inner = int(size * (1 - 2 * margin))
    fitted = ImageOps.contain(product, (inner, inner), Image.Resampling.LANCZOS)
    x, y = (size - fitted.width) // 2, (size - fitted.height) // 2
    shade = Image.new("L", (size, size), 0)
    drop = size // 100
    shade.paste(60, (x, y + drop, x + fitted.width, y + fitted.height + drop))
    shade = shade.filter(ImageFilter.GaussianBlur(size // 80))
    canvas = Image.composite(Image.new("RGB", (size, size), (0, 0, 0)),
                             Image.new("RGB", (size, size), (255, 255, 255)), shade)
    canvas.paste(fitted, (x, y))
    return canvas


def box_studio_shot(raw: bytes, client: Any, model_id: str) -> bytes | None:
    """PNG bytes of the straightened box, or None so the caller can use background removal."""
    with Image.open(io.BytesIO(raw)) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    corners = locate_package(client, model_id, img)
    if corners is None:
        return None
    out = io.BytesIO()
    studio_canvas(brighten(straighten(img, corners))).save(out, format="PNG", optimize=True)
    return out.getvalue()
