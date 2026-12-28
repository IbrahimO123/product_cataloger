from __future__ import annotations

import hashlib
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
_CAMERA_NAME_RE = re.compile(
    r"whatsapp[-_ ]image[-_ ]\d{4}-\d{2}-\d{2}[-_ ]at[-_ ][\d.]+(?:[-_ ][ap]m)?(?:[-_ ]*\(?\d+\)?)?"
    r"|(?<![a-z])(?:img|dsc[nf]?|pxl|mvimg)(?:[-_ ]?(?:wa)?\d+)+"
)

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


_CLASSIFY_PROMPT = (
    "Read the product identity text from EACH photo so different models/capacities of the same brand "
    "are NOT merged together. Text may be printed sideways; read it anyway.\n"
    "For each photo index return: view, brand, capacity_mah_or_wh, wattage, model_code, text, rotate_clockwise.\n"
    "rotate_clockwise is 0, 90, 180 or 270: the turn needed so the printed text reads upright.\n"
    "view is one of:\n"
    "  front = the face that shows the product itself and/or its rating (e.g. 33000mAh, 45W);\n"
    "  back = the other large face: a person or lifestyle artwork, slogans, small print or legal marks, "
    "even if it looks like a cover;\n"
    "  side = a narrow edge of the box; detail = a close-up.\n"
    "brand is the maker's name. Leave a field empty if it is not printed on that photo. "
    "Certification numbers, phone numbers and websites are NOT model codes.\n"
    'Return STRICT JSON: {"items": [{"index": 0, "view": "front", "brand": "", '
    '"capacity_mah_or_wh": "", "wattage": "", "model_code": "", "text": ""}]}'
)

_VIEW_RANK = {"front": 0, "back": 1, "side": 2, "detail": 3}
# Keyed by image content, so Streamlit reruns reuse one answer and ordering stays stable.
_PHOTO_VIEWS: dict[str, str] = {}
_PHOTO_TURNS: dict[str, int] = {}
_CLASSIFY_CACHE: dict[tuple[str, ...], dict[int, dict[str, str]]] = {}
last_classification_failed = False


def _digest(raw: bytes) -> str:
    return hashlib.sha1(raw).hexdigest()


def _classify_photos(
    items: list[Any],
    byte_map: dict[str, bytes] | None,
    client: Any,
    model_id: str,
) -> dict[int, dict[str, str]]:
    """Ask Gemini which face each photo shows and which brand/rating is printed on it."""
    global last_classification_failed
    last_classification_failed = False
    if client is None or not items:
        return {}
    raws = [_item_bytes(item, byte_map) for item in items[:40]]
    key = tuple(_digest(r) if r else "" for r in raws)
    if key in _CLASSIFY_CACHE:
        return _CLASSIFY_CACHE[key]
    try:
        from google.genai import types  # type: ignore

        parts: list[Any] = [_CLASSIFY_PROMPT]
        for idx, raw in enumerate(raws):
            if not raw:
                continue
            with Image.open(io.BytesIO(raw)) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((1024, 1024))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
            parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
            parts.append(f"index={idx}")
        if len(parts) == 1:
            return {}
    except Exception:
        last_classification_failed = True
        return {}

    first = _normalize_ocr_model(model_id)
    for model in dict.fromkeys([first, first, DEFAULT_OCR_MODEL, "gemini-3.5-flash"]):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            match = re.search(r"\{.*\}", getattr(resp, "text", "") or "", re.DOTALL)
            data = json.loads(match.group(0))
            out = {
                entry["index"]: {k: str(v or "").strip() for k, v in entry.items() if k != "index"}
                for entry in data.get("items") or []
                if isinstance(entry, dict) and isinstance(entry.get("index"), int)
            }
            if not out:
                continue
            for idx, entry in out.items():
                if 0 <= idx < len(key) and key[idx] and entry.get("view", "").lower() in _VIEW_RANK:
                    _PHOTO_VIEWS[key[idx]] = entry["view"].lower()
                turn = entry.get("rotate_clockwise", "")
                if 0 <= idx < len(key) and key[idx] and turn in ("90", "180", "270"):
                    _PHOTO_TURNS[key[idx]] = int(turn)
            _CLASSIFY_CACHE[key] = out
            return out
        except Exception:
            continue
    last_classification_failed = True
    return {}


def photo_turn(raw: bytes) -> int:
    """Clockwise turn that makes this photo's text upright, if the batch read reported one."""
    return _PHOTO_TURNS.get(_digest(raw), 0)


def _is_generic_back(entry: dict[str, str]) -> bool:
    """A back face with no rating of its own: often identical artwork across capacities."""
    if entry.get("view", "").lower() != "back":
        return False
    printed = " ".join(entry.get(k, "") for k in ("capacity_mah_or_wh", "wattage", "text"))
    found = _extract_text_discriminators(printed)
    bare_capacity = entry.get("capacity_mah_or_wh", "")
    return not (bare_capacity or entry.get("wattage") or found["capacities"] or found["wattages"])


def _brand_key(entry: dict[str, str]) -> str:
    return re.sub(r"[^a-z0-9]", "", entry.get("brand", "").lower())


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
    ai_info = _classify_photos(items, byte_map, client, resolved_model)

    features: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        name = _item_name(item)
        raw = _item_bytes(item, byte_map)
        dh, hist = (None, None)
        entry = ai_info.get(idx, {})
        ocr_text = " ".join(
            entry.get(k, "") for k in ("brand", "model_code", "capacity_mah_or_wh", "wattage", "text")
        ).strip()
        if raw:
            parsed = _compute_dhash_and_hist(raw)
            if parsed is not None:
                dh, hist = parsed
            if not ocr_text:
                ocr_text = extract_label_ocr_tesseract(raw)

        combined_text = f"{name} {ocr_text}".strip()
        sig = _extract_text_discriminators(combined_text)
        # Gemini may give a bare number ("33000"); the unit is implied by the field.
        capacity = re.sub(r"[,\s]", "", entry.get("capacity_mah_or_wh", "").lower())
        if capacity.isdigit():
            sig["capacities"].add(f"{capacity}mah")
        features.append(
            {
                "idx": idx,
                "item": item,
                "name": name,
                "tokens": _stem_tokens(name),
                "sig": sig,
                "dhash": dh,
                "hist": hist,
                "ai": entry,
            }
        )

    clusters: list[list[dict[str, Any]]] = []
    # Unrated backs wait until the rated photos have formed the products.
    backs = [f for f in features if _is_generic_back(f["ai"])]
    if len(backs) == len(features):
        backs = []
    for feat in [f for f in features if f not in backs]:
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

    # One back per product of the same brand, in upload order. Identical backs are interchangeable.
    taken = [0] * len(clusters)
    for back in backs:
        brand = _brand_key(back["ai"])
        matches = [
            i for i, cluster in enumerate(clusters[: len(taken)])
            if not brand or any(_brand_key(m["ai"]) in ("", brand) for m in cluster)
        ]
        if not matches:
            clusters.append([back])
            continue
        target = min(
            matches,
            key=lambda i: (taken[i], not any(back["sig"]["models"] & m["sig"]["models"] for m in clusters[i]), i),
        )
        clusters[target].append(back)
        taken[target] += 1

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
    lower = _CAMERA_NAME_RE.sub("", filename.lower())  # dates in names are not view numbers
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

    raws = [_item_bytes(item, byte_map) for item in seq]
    views = [_PHOTO_VIEWS.get(_digest(r)) if r else None for r in raws]
    if all(views):
        return [item for _v, item in sorted(zip(views, seq), key=lambda p: _VIEW_RANK[p[0]])]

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
