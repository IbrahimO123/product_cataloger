"""Offline warnings for photos worth retaking: blurry, dark, glare or too small."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MIN_SHARPNESS = 40.0  # sharp phone photos score 100+, clearly blurred ones under 10
MIN_BRIGHTNESS = 65.0
MAX_GLARE = 0.015  # share of the photo taken by one blown-out patch
MIN_LONG_SIDE = 900


def photo_problems(raw: bytes) -> list[str]:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            long_side = max(img.size)
            small = ImageOps.exif_transpose(img).convert("RGB")
        small.thumbnail((1000, 1000))
    except Exception:
        return ["Could not open this photo."]
    pixels = np.asarray(small)
    grey = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)

    problems = []
    # Sharpness of the most detailed tiles, so a plain table does not count as blur.
    edges = cv2.Laplacian(grey, cv2.CV_64F)
    tiles = [
        edges[y:y + 50, x:x + 50].var()
        for y in range(0, grey.shape[0] - 49, 50)
        for x in range(0, grey.shape[1] - 49, 50)
    ]
    if tiles and np.percentile(tiles, 95) < MIN_SHARPNESS:
        problems.append("Blurry. Retake it.")
    if grey.mean() < MIN_BRIGHTNESS:
        problems.append("Too dark. Retake in better light.")
    # Glare is a blown-out patch inside the picture; one touching the edge is a white background.
    blown = (pixels.min(axis=2) >= 253).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(blown)
    height, width = grey.shape
    for left, top, w, h, area in stats[1:count]:
        inside = left > 0 and top > 0 and left + w < width and top + h < height
        if inside and area > MAX_GLARE * height * width:
            problems.append("Glare hides part of it. Tilt away from the light.")
            break
    if long_side < MIN_LONG_SIDE:
        problems.append("Low resolution. Send the original, not a forwarded copy.")
    return problems
