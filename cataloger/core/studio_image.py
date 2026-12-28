"""Studio photos for boxed products: locate the package, straighten it, centre it on white.

Pixels come only from the original photo (crop, perspective fix, mild exposure),
so printed text and artwork are never redrawn.
"""
from __future__ import annotations

import io
import json
import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from cataloger.core.local_box import find_box
from cataloger.core.product_grouping import photo_turn

_PROMPT = (
    "Find the main product package in this photo. Ignore tables, paper, laptops, hands and feet. "
    "If it is a rectangular box, give the 4 corners of the large face turned to the camera, as they "
    "appear in the photo, each as [y, x] normalised to 0-1000. Include the whole face but not the hang tab. "
    "Also give rotate_clockwise: the degrees (0, 90, 180 or 270) the photo must be turned clockwise "
    "so the box's printed text reads upright. "
    'Return STRICT JSON: {"is_box": true, "corners": [[y,x],[y,x],[y,x],[y,x]], "rotate_clockwise": 0} '
    'or {"is_box": false} for anything that is not a rectangular box.'
)


def locate_package(
    client: Any, model_id: str, img: Image.Image, problems: list[str] | None = None
) -> tuple[list[tuple[float, float]], int] | None:
    """Return (4 pixel corners clockwise from the photo's top-left, clockwise rotation) or None."""
    problems = [] if problems is None else problems
    if client is None:
        problems.append("no Gemini client")
        return None
    try:
        from google.genai import types  # type: ignore

        small = img.convert("RGB")
        small.thumbnail((1400, 1400))
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=88)
        part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
        config = types.GenerateContentConfig(response_mime_type="application/json")
    except Exception as exc:
        problems.append(f"could not prepare the request ({type(exc).__name__})")
        return None

    # Any failed or doubtful reply is retried, including "not a box".
    for model in (model_id, model_id, "gemini-3.5-flash"):
        try:
            resp = client.models.generate_content(model=model, contents=[_PROMPT, part], config=config)
            data = json.loads(re.search(r"\{.*\}", resp.text or "", re.DOTALL).group(0))
            if not data.get("is_box"):
                problems.append(f"{model}: says it is not a box")
                continue
            raw = [(float(x) * img.width / 1000, float(y) * img.height / 1000) for y, x in data["corners"]]
            pts = order_corners(raw, img.width, img.height)
            if pts is None:
                problems.append(f"{model}: unusable corners {data['corners']}")
                continue
            return pts, int(data.get("rotate_clockwise") or 0) % 360
        except Exception as exc:
            problems.append(f"{model}: {type(exc).__name__}: {str(exc)[:80]}")
    return None


def order_corners(pts: list[tuple[float, float]], width: int, height: int) -> list[tuple[float, float]] | None:
    """Sort 4 points clockwise from the top-left, whatever order they arrived in."""
    if len(pts) != 4:
        return None
    # A corner may be estimated slightly outside the frame; far outside means a bad answer.
    if any(not (-0.03 * width <= x <= 1.03 * width and -0.03 * height <= y <= 1.03 * height) for x, y in pts):
        return None
    pts = [(min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))) for x, y in pts]
    cx, cy = sum(x for x, _ in pts) / 4, sum(y for _, y in pts) / 4
    ring = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: ring[i][0] + ring[i][1])
    ring = ring[start:] + ring[:start]
    for i in range(4):
        (ax, ay), (bx, by), (dx, dy) = ring[i], ring[(i + 1) % 4], ring[(i + 2) % 4]
        if (bx - ax) * (dy - by) - (by - ay) * (dx - bx) <= 0:
            return None  # not a convex quadrilateral
    area = abs(sum(ring[i][0] * ring[(i + 1) % 4][1] - ring[(i + 1) % 4][0] * ring[i][1] for i in range(4))) / 2
    return ring if 0.08 <= area / (width * height) <= 0.97 else None


def _edge_bend(pixels: np.ndarray, start: np.ndarray, end: np.ndarray, outward: np.ndarray, reach: int) -> np.ndarray:
    """Fit how far the real box edge strays from the straight line start->end (quadratic in t)."""
    ts = np.linspace(0.06, 0.94, 45)
    offsets = np.arange(-reach, reach + 1)
    base = start + ts[:, None] * (end - start)

    def sample(shift: int) -> np.ndarray:
        pts = base[:, None, :] + (offsets + shift)[None, :, None] * outward
        x = np.clip(np.rint(pts[..., 0]).astype(int), 0, pixels.shape[1] - 1)
        y = np.clip(np.rint(pts[..., 1]).astype(int), 0, pixels.shape[0] - 1)
        return pixels[y, x]

    strength = np.abs(sample(2) - sample(-2)).sum(axis=2)
    # Prefer edges near the estimate, so printing inside the box does not win.
    best = np.argmax(strength * np.exp(-0.5 * (offsets / (reach * 0.7)) ** 2), axis=1)
    found = offsets[best].astype(float)
    keep = strength[np.arange(len(ts)), best] > 30
    for _ in range(4):
        if keep.sum() < 18:
            return np.zeros(3)
        fit = np.polyfit(ts[keep], found[keep], 2)
        error = np.abs(np.polyval(fit, ts) - found)
        keep &= error <= max(2.0, 2 * float(np.median(error[keep])))
    return fit if np.abs(np.polyval(fit, ts)).max() <= reach else np.zeros(3)


def straighten(img: Image.Image, corners: list[tuple[float, float]], follow_edges: bool = True) -> Image.Image:
    """Flatten the box face into a rectangle, correcting perspective and slightly bowed sides."""
    img = img.convert("RGB")
    tl, tr, br, bl = [np.array(p, dtype=float) for p in corners]
    # Each side as (start, end); top and bottom run left to right, left and right run downwards.
    sides = {"top": (tl, tr), "bottom": (bl, br), "left": (tl, bl), "right": (tr, br)}
    centre = (tl + tr + br + bl) / 4
    reach = max(4, int(0.035 * min(np.linalg.norm(tr - tl), np.linalg.norm(bl - tl))))
    pixels = np.asarray(img, dtype=float) if follow_edges else None
    bends = {}
    for name, (a, b) in sides.items():
        direction = (b - a) / max(np.linalg.norm(b - a), 1.0)
        normal = np.array([direction[1], -direction[0]])
        if np.dot(normal, (a + b) / 2 - centre) < 0:
            normal = -normal
        fit = _edge_bend(pixels, a, b, normal, reach) if follow_edges else np.zeros(3)
        bends[name] = (a, b, normal, fit)

    def edge(name: str, t: float) -> np.ndarray:
        a, b, normal, fit = bends[name]
        return a + t * (b - a) + normal * float(np.polyval(fit, t))

    c00 = edge("top", 0) + edge("left", 0) - tl
    c10 = edge("top", 1) + edge("right", 0) - tr
    c11 = edge("bottom", 1) + edge("right", 1) - br
    c01 = edge("bottom", 0) + edge("left", 1) - bl

    def point(u: float, v: float) -> np.ndarray:  # Coons patch between the four edges
        return (
            (1 - v) * edge("top", u) + v * edge("bottom", u)
            + (1 - u) * edge("left", v) + u * edge("right", v)
            - ((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + u * v * c11 + (1 - u) * v * c01)
        )

    w = max(16, int(round(max(np.linalg.norm(c10 - c00), np.linalg.norm(c11 - c01)))))
    h = max(16, int(round(max(np.linalg.norm(c01 - c00), np.linalg.norm(c11 - c10)))))
    steps, inset = 16, 0.005 if follow_edges else 0.0  # the inset drops slivers of table
    xs = [round(i * w / steps) for i in range(steps + 1)]
    ys = [round(i * h / steps) for i in range(steps + 1)]
    mesh = []
    for j in range(steps):
        for i in range(steps):
            quad: list[float] = []
            for dx, dy in ((0, 0), (0, 1), (1, 1), (1, 0)):
                u = inset + (1 - 2 * inset) * xs[i + dx] / w
                v = inset + (1 - 2 * inset) * ys[j + dy] / h
                quad.extend(float(n) for n in point(u, v))
            mesh.append(((xs[i], ys[j], xs[i + 1], ys[j + 1]), quad))
    return img.transform((w, h), Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)


def table_gains(img: Image.Image) -> tuple[float, float, float]:
    """The table is white: use its tint to undo the room light's colour cast (limited to 8%)."""
    pixels = np.asarray(img.convert("RGB").resize((200, 200)), dtype=float).reshape(-1, 3)
    level = pixels.mean(axis=1)
    pale = pixels[(np.ptp(pixels, axis=1) < 28) & (level > np.percentile(level, 55))]
    if len(pale) < 800:
        return (1.0, 1.0, 1.0)
    tint = np.median(pale, axis=0)
    r, g, b = np.clip(tint.mean() / np.maximum(tint, 1.0), 0.92, 1.08)
    return (float(r), float(g), float(b))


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


def _balance(img: Image.Image, gains: tuple[float, float, float]) -> Image.Image:
    return Image.merge("RGB", [c.point(lambda p, k=k: min(255, int(p * k + 0.5))) for c, k in zip(img.split(), gains)])


def _render(img: Image.Image, corners: list[tuple[float, float]], turn: int, follow_edges: bool) -> bytes:
    flat = _balance(straighten(img, corners, follow_edges), table_gains(img))
    if turn in (90, 180, 270):
        flat = flat.rotate(-turn, expand=True)
    out = io.BytesIO()
    studio_canvas(brighten(flat)).save(out, format="PNG", optimize=True)
    return out.getvalue()


def _open(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as src:
        return ImageOps.exif_transpose(src).convert("RGB")


def manual_box_shot(raw: bytes, crop: dict[str, Any]) -> bytes:
    """Studio shot from corners set on the review screen, as percentages of the photo."""
    img = _open(raw)
    corners = [(x * img.width / 100, y * img.height / 100) for x, y in crop["corners"]]
    return _render(img, corners, int(crop.get("turn") or 0), follow_edges=False)


def whole_photo_shot(raw: bytes) -> bytes:
    """Nothing removed: the full photo, brightened, on a square white canvas."""
    out = io.BytesIO()
    studio_canvas(brighten(_open(raw))).save(out, format="PNG", optimize=True)
    return out.getvalue()


def box_studio_shot(
    raw: bytes, client: Any, model_id: str, problems: list[str] | None = None
) -> bytes | None:
    """PNG bytes of the straightened box, or None if no box was located.

    The free local detector goes first; Gemini is asked only when it is not sure.
    """
    img = _open(raw)
    corners = find_box(img)
    if corners is not None:
        ordered = order_corners(corners, img.width, img.height)
        if ordered is not None:
            return _render(img, ordered, photo_turn(raw), follow_edges=True)
    found = locate_package(client, model_id, img, problems)
    return None if found is None else _render(img, *found, follow_edges=True)
