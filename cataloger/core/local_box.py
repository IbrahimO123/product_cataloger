"""Find a boxed product on a light table with OpenCV: free, offline, no API quota.

Tuned to prefer "not found" over a wrong crop: a candidate must be a near-rectangle
inside the frame whose side lines do not carry on past its corners.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

try:
    import cv2  # installed with rembg
except Exception:  # pragma: no cover
    cv2 = None


def _candidate_masks(rgb: np.ndarray, lab: np.ndarray, chroma: np.ndarray, table: np.ndarray):
    """Several ways of separating the box from the table; no single one works for every box."""
    distance = np.sqrt((((lab - table) * np.array([0.55, 1.6, 1.6])) ** 2).sum(axis=2))
    for threshold in (10, 14, 18, 24, 32, 42, 55, 70):
        yield (distance > threshold).astype(np.uint8)
    h, w = chroma.shape
    smooth = cv2.bilateralFilter(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 9, 40, 9)
    for low, high in ((10, 30), (20, 60), (40, 110)):
        edges = cv2.dilate(cv2.Canny(smooth, low, high), np.ones((3, 3), np.uint8))
        reach = (edges == 0).astype(np.uint8)
        visited = np.zeros((h + 2, w + 2), np.uint8)
        border = [(x, y) for x in range(0, w, 7) for y in (0, h - 1)]
        border += [(x, y) for y in range(0, h, 7) for x in (0, w - 1)]
        for x, y in border:
            if reach[y, x] == 1:
                cv2.floodFill(reach, visited, (x, y), 2)
        yield (reach != 2).astype(np.uint8)  # everything the border cannot reach
    yield (chroma > 35).astype(np.uint8)
    yield (lab[..., 0] < table[0] - 60).astype(np.uint8)


def _lines_continue(rgb: np.ndarray, pts: np.ndarray) -> float:
    """How strongly a side carries on past a corner, which means the quad is only part of a box."""
    h, w = rgb.shape[:2]
    pixels = rgb.astype(int)

    def strength(point: np.ndarray, normal: np.ndarray) -> float | None:
        best = 0.0
        for offset in range(-3, 4):
            a, b = point + normal * (offset + 2), point + normal * (offset - 2)
            if not all(0 <= q[0] < w - 1 and 0 <= q[1] < h - 1 for q in (a, b)):
                return None
            best = max(best, float(np.abs(pixels[int(a[1]), int(a[0])] - pixels[int(b[1]), int(b[0])]).sum()))
        return best

    worst = 0.0
    for i in range(4):
        for j in (i - 1, (i + 1) % 4):
            direction = (pts[i] - pts[j]) / max(np.linalg.norm(pts[i] - pts[j]), 1.0)
            normal = np.array([-direction[1], direction[0]])
            found = [strength(pts[i] + direction * t, normal) for t in range(9, 56, 2)]
            found = [v for v in found if v is not None]
            if len(found) > 10:
                worst = max(worst, float(np.mean([v > 28 for v in found])))
    return worst


def find_box(img: Image.Image) -> list[tuple[float, float]] | None:
    """Four pixel corners of the box, or None when not confident."""
    if cv2 is None:
        return None
    scale = 700 / max(img.size)
    small = img.convert("RGB").resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    rgb = np.array(small)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = rgb.shape[:2]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    pale = (chroma < 14) & (lab[..., 0] > np.percentile(lab[..., 0], 45))
    if not pale.any():
        return None
    table = np.median(lab[pale], axis=0)

    best_score, best = 0.0, None
    seen: set[tuple[int, ...]] = set()
    for base in _candidate_masks(rgb, lab, chroma, table):
        closed = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        for kernel in (7, 21, 41):  # larger kernels remove hang tabs and clutter
            mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 0.12 * h * w:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                    continue
                if (x, y, bw, bh) in seen:
                    continue
                seen.add((x, y, bw, bh))
                hull = cv2.convexHull(contour)
                for tolerance in (0.01, 0.02, 0.03, 0.05):
                    quad = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
                    if len(quad) == 4:
                        break
                else:
                    quad = cv2.boxPoints(cv2.minAreaRect(hull)).reshape(-1, 1, 2)
                fill = area / max(cv2.contourArea(quad.astype(np.float32)), 1)
                if not 0.9 <= fill <= 1.07:
                    continue
                pts = quad.reshape(4, 2).astype(float)
                skew = 0.0
                for i in range(4):
                    u, v = pts[i - 1] - pts[i], pts[(i + 1) % 4] - pts[i]
                    cosine = np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1.0), -1, 1)
                    skew = max(skew, abs(float(np.degrees(np.arccos(cosine))) - 90))
                if skew > 14:
                    continue
                carried = _lines_continue(rgb, pts)
                if carried > 0.7:
                    continue
                score = min(fill, 2 - fill) * (1 - skew / 60) * (area / (h * w)) ** 0.8 * (1 - 0.5 * carried)
                if score > best_score:
                    best_score, best = score, pts / scale
    return None if best is None else [(float(x), float(y)) for x, y in best]
