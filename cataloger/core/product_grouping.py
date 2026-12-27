from __future__ import annotations

import io
import json
import os
import re
from typing import Any

from PIL import Image, ImageOps

from cataloger.core.ocr_assist import DEFAULT_OCR_MODEL, _normalize_ocr_model, extract_label_ocr_tesseract

_VIEW_WORDS = (
    "front",
    "back",
    "side",
    "left",
    "right",
    "top",
    "bottom",
    "rear",
    "angle",
    "view",
    "img",
    "photo",
    "pic",
    "snap",
    "box",
    "pack",
)

_BRAND_WORDS = {
    "oraimo",
    "itel",
    "tecno",
    "infinix",
    "anker",
    "baseus",
    "ugreen",
    "samsung",
    "apple",
    "xiaomi",
    "redmi",
    "realme",
    "jbl",
    "sony",
    "newaim",
    "romoss",
}


# Camera / chat-app filenames (IMG_1234, IMG-20261224-WA0003) are not model codes.
_CAMERA_NAME_RE = re.compile(r"(?<![a-z])(?:img|dsc[nf]?|pxl|mvimg)(?:[-_ ]?(?:wa)?\d+)+")

# Words that precede a number on labels without naming a model ("USB 20", "up to 22").
_NON_MODEL_PREFIXES = {"to", "up", "usb", "input", "output", "in", "out", "dc", "ac", "ip"}


def _item_name(item: Any) -> str:
    return str(getattr(item, "name", None) or item or "").strip()


def _item_bytes(item: Any, byte_map: dict[str, bytes] | None = None) -> bytes | None:
    name = _item_name(item)
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if byte_map and name in byte_map:
        return byte_map[name]
    if hasattr(item, "getvalue"):
        try:
            return bytes(item.getvalue())
        except Exception:
            return None
    return None


def _image_pixels(img: Image.Image) -> list[Any]:
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def _compute_dhash_and_hist(raw: bytes) -> tuple[int, list[float]] | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            small = img.resize((9, 8), Image.Resampling.BILINEAR)
            gray = _image_pixels(small.convert("L"))
            bits = 0
            for r in range(8):
                row_start = r * 9
                for c in range(8):
                    bits = (bits << 1) | (1 if gray[row_start + c] > gray[row_start + c + 1] else 0)

            thumb = img.resize((32, 32), Image.Resampling.BILINEAR)
            raw_hist = thumb.histogram()
            bins: list[float] = []
            for ch in range(3):
                start = ch * 256
                for b in range(8):
                    bins.append(float(sum(raw_hist[start + b * 32 : start + (b + 1) * 32])))
            norm = sum(x * x for x in bins) ** 0.5 or 1.0
            bins = [x / norm for x in bins]
            return bits, bins
    except Exception:
        return None


def _hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _hist_dist(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, 1.0 - dot)


def _stem_tokens(filename: str) -> set[str]:
    stem = re.sub(r"\.[^.]+$", "", filename.lower())
    pattern = r"\b(?:" + "|".join(_VIEW_WORDS) + r")[_-]?\d*\b"
    stem = re.sub(pattern, " ", stem)
    return {t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 2 and not t.isdigit()}


def _extract_text_discriminators(text: str) -> dict[str, set[str]]:
    """Pull brand, model codes, capacities (mAh/Wh), and wattages from label/filename text."""
    src = _CAMERA_NAME_RE.sub(" ", (text or "").lower())
    src = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", src)  # 10,000mAh -> 10000mAh
    brands = {b for b in _BRAND_WORDS if re.search(rf"\b{re.escape(b)}\b", src)}

    capacities = {
        re.sub(r"\s+", "", m.group(0))
        for m in re.finditer(r"\d{3,6}\s*(?:mah|wh)", src)
    }
    wattages = {
        re.sub(r"\s+", "", m.group(0))
        for m in re.finditer(r"(?<![\d.])\d{1,3}(?:\.\d+)?\s*w(?![a-z])", src)
    }
    models = {
        re.sub(r"[\s_-]+", "", m.group(0))
        for m in re.finditer(r"\b[a-z]{2,6}[-_ ]?\d{2,5}[a-z0-9]*\b", src)
        if not re.fullmatch(r"(?:img|dsc|pxl|photo|pic|view|front|back|side)\d*", m.group(0))
        and re.match(r"[a-z]+", m.group(0)).group(0) not in _NON_MODEL_PREFIXES
        and not re.fullmatch(r"\d{3,6}(?:mah|wh)", re.sub(r"[\s_-]+", "", m.group(0)))
        and not re.fullmatch(r"\d{1,3}w", re.sub(r"[\s_-]+", "", m.group(0)))
    }
    words = {
        w
        for w in re.findall(r"\b[a-z0-9]{3,}\b", src)
        if w not in _VIEW_WORDS and not w.isdigit()
    }
    return {
        "brands": brands,
        "capacities": capacities,
        "wattages": wattages,
        "models": models,
        "words": words,
    }


def _gemini_batch_text_signatures(
    items: list[Any],
    byte_map: dict[str, bytes] | None,
    client: Any,
    model_id: str,
) -> dict[int, str]:
    """Read short product-identity text from every uploaded photo in one Gemini call."""
    if client is None or not items:
        return {}
    try:
        from google.genai import types  # type: ignore

        parts: list[Any] = [
            "Read the product identity text from EACH photo so different models/capacities of the same brand "
            "are NOT merged together. For each photo index, return brand, product_line, model_code, "
            "capacity_mah_or_wh, wattage, and view_type (front/back/side/detail).\n"
            'Return STRICT JSON: {"items": [{"index": 0, "text": "..."}]}'
        ]
        valid = 0
        for idx, item in enumerate(items[:40]):
            raw = _item_bytes(item, byte_map)
            if not raw:
                continue
            with Image.open(io.BytesIO(raw)) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((640, 640))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75)
                parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
                parts.append(f"index={idx} file={_item_name(item)}")
                valid += 1
        if valid == 0:
            return {}

        resp = client.models.generate_content(
            model=_normalize_ocr_model(model_id),
            contents=parts,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        raw_text = (getattr(resp, "text", "") or "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return {}
        data = json.loads(match.group(0))
        out: dict[int, str] = {}
        for entry in data.get("items") or []:
            if isinstance(entry, dict) and isinstance(entry.get("index"), int):
                summary = " ".join(
                    str(entry.get(k) or "").strip()
                    for k in ("brand", "product_line", "model_code", "capacity_mah_or_wh", "wattage", "text")
                    if str(entry.get(k) or "").strip()
                )
                if summary:
                    out[entry["index"]] = summary
        return out
    except Exception:
        return {}


def _has_text_conflict(sig_a: dict[str, set[str]], sig_b: dict[str, set[str]]) -> bool:
    """True when two photos explicitly show different capacities, wattages, or model codes."""
    for field in ("capacities", "wattages", "models"):
        a = sig_a.get(field) or set()
        b = sig_b.get(field) or set()
        if a and b and not (a & b):
            return True
    return False


def _has_text_match(sig_a: dict[str, set[str]], sig_b: dict[str, set[str]]) -> bool:
    for field in ("models", "capacities"):
        if (sig_a.get(field) or set()) & (sig_b.get(field) or set()):
            return True
    return False


def group_product_views(
    uploads: list[Any],
    byte_map: dict[str, bytes] | None = None,
    *,
    hash_threshold: int = 14,
    hist_threshold: float = 0.22,
    client: Any = None,
    model_id: str = DEFAULT_OCR_MODEL,
) -> list[tuple[str, list[Any]]]:
    """
    Group multi-angle photos (front, back, side, detail) into one product bucket per SKU,
    keeping distinct products of the same brand in separate rows using image text cues.
    """
    items = list(uploads or [])
    if not items:
        return []

    resolved_model = str(model_id or os.getenv("GEMINI_MODEL") or DEFAULT_OCR_MODEL).strip()
    ai_texts = _gemini_batch_text_signatures(items, byte_map, client, resolved_model)

    features: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        name = _item_name(item)
        raw = _item_bytes(item, byte_map)
        dh, hist = (None, None)
        ocr_text = ai_texts.get(idx, "")
        if raw:
            parsed = _compute_dhash_and_hist(raw)
            if parsed is not None:
                dh, hist = parsed
            if not ocr_text:
                ocr_text = extract_label_ocr_tesseract(raw)

        combined_text = f"{name} {ocr_text}".strip()
        sig = _extract_text_discriminators(combined_text)
        features.append(
            {
                "idx": idx,
                "item": item,
                "name": name,
                "tokens": _stem_tokens(name),
                "sig": sig,
                "dhash": dh,
                "hist": hist,
            }
        )

    clusters: list[list[dict[str, Any]]] = []
    for feat in features:
        best_cluster = -1
        best_score = 999.0

        for c_idx, cluster in enumerate(clusters):
            if any(_has_text_conflict(feat["sig"], m["sig"]) for m in cluster):
                continue

            for member in cluster:
                text_match = _has_text_match(feat["sig"], member["sig"])
                shared_tokens = len(feat["tokens"] & member["tokens"]) if (feat["tokens"] and member["tokens"]) else 0

                if text_match:
                    score = -20.0 - shared_tokens * 4.0
                    if score < best_score:
                        best_score = score
                        best_cluster = c_idx
                    break

                if feat["dhash"] is not None and member["dhash"] is not None:
                    hd = _hamming_dist(feat["dhash"], member["dhash"])
                    hist_d = _hist_dist(feat["hist"], member["hist"]) if (feat["hist"] and member["hist"]) else 1.0
                    if hd <= hash_threshold or (hist_d <= hist_threshold and (shared_tokens >= 1 or hd <= 20)):
                        score = hd * 0.6 + hist_d * 40.0 - shared_tokens * 4.0
                        if score < best_score:
                            best_score = score
                            best_cluster = c_idx
                        break
                elif shared_tokens >= 2:
                    score = 10.0 - shared_tokens * 3.0
                    if score < best_score:
                        best_score = score
                        best_cluster = c_idx
                    break

        if best_cluster >= 0:
            clusters[best_cluster].append(feat)
        else:
            clusters.append([feat])

    grouped: list[tuple[str, list[Any]]] = []
    for i, cluster in enumerate(clusters, start=1):
        ordered = order_product_views(
            [f["item"] for f in cluster],
            byte_map=byte_map,
            client=client,
            model_id=resolved_model,
        )
        lead_name = re.sub(r"\.[^.]+$", "", _item_name(ordered[0])) or f"product_{i}"
        key = f"grp_{i:02d}_{lead_name}"
        grouped.append((key, ordered))
    return grouped


def _heuristic_view_rank(filename: str, raw: bytes | None) -> tuple[int, str]:
    """Lower rank = earlier in image1..image5 (0 is front/hero)."""
    lower = filename.lower()
    if any(k in lower for k in ("front", "hero", "main", "cover", "01", "_1", "-1")):
        return 0, "front"
    if any(k in lower for k in ("back", "rear", "02", "_2", "-2")):
        return 1, "back"
    if any(k in lower for k in ("side", "left", "right", "profile", "03", "_3", "-3")):
        return 2, "side"
    if any(k in lower for k in ("top", "bottom", "port", "detail", "zoom", "box", "spec")):
        return 3, "detail"

    sharpness_score = 0.0
    if raw:
        try:
            with Image.open(io.BytesIO(raw)) as img:
                gray = ImageOps.exif_transpose(img).convert("L").resize((256, 256))
                px = _image_pixels(gray)
                diffs = [abs(px[i] - px[i + 1]) for i in range(0, len(px) - 1, 4)]
                sharpness_score = sum(diffs) / max(1, len(diffs))
        except Exception:
            sharpness_score = 0.0
    return (1 if sharpness_score > 18.0 else 2), "angle"


def _gemini_order_views(
    items: list[Any],
    byte_map: dict[str, bytes] | None,
    client: Any,
    model_id: str,
) -> list[int] | None:
    if client is None or len(items) <= 1:
        return None
    try:
        from google.genai import types  # type: ignore

        parts: list[Any] = [
            "You are given multiple photos of the SAME product. "
            "Order them from best FRONT/HERO view first to BACK, SIDE, and detail views. "
            'Return STRICT JSON: {"order": [0, 2, 1, ...]} using 0-based indices of all photos.'
        ]
        valid_indices: list[int] = []
        for idx, item in enumerate(items[:5]):
            raw = _item_bytes(item, byte_map)
            if not raw:
                continue
            with Image.open(io.BytesIO(raw)) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((768, 768))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=82)
                parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
                parts.append(f"index={idx} filename={_item_name(item)}")
                valid_indices.append(idx)

        if len(valid_indices) <= 1:
            return None

        resp = client.models.generate_content(
            model=_normalize_ocr_model(model_id),
            contents=parts,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = (getattr(resp, "text", "") or "").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        payload = json.loads(match.group(0))
        order = payload.get("order")
        if not isinstance(order, list):
            return None
        seen: list[int] = []
        for val in order:
            if isinstance(val, int) and 0 <= val < len(items) and val not in seen:
                seen.append(val)
        for i in range(len(items)):
            if i not in seen:
                seen.append(i)
        return seen
    except Exception:
        return None


def order_product_views(
    items: list[Any],
    byte_map: dict[str, bytes] | None = None,
    *,
    client: Any = None,
    model_id: str = DEFAULT_OCR_MODEL,
) -> list[Any]:
    """Return items ordered as [front/hero, back, side, detail, ...]."""
    seq = list(items or [])
    if len(seq) <= 1:
        return seq

    scored: list[tuple[tuple[int, int], Any]] = []
    for idx, item in enumerate(seq):
        raw = _item_bytes(item, byte_map)
        rank, _label = _heuristic_view_rank(_item_name(item), raw)
        scored.append(((rank, idx), item))
    scored.sort(key=lambda pair: pair[0])
    ordered = [item for _key, item in scored]

    ai_order = _gemini_order_views(ordered, byte_map, client, model_id)
    if ai_order:
        ordered = [ordered[i] for i in ai_order]
    return ordered
