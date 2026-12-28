from __future__ import annotations

import csv
import io
import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageOps

from cataloger.core.ai_studio import ai_retouch
from cataloger.core.group_overrides import resolve_spec_note
from cataloger.core.product_grouping import order_product_views
from cataloger.core.studio_image import box_studio_shot, manual_box_shot, whole_photo_shot

PIEC_COLUMNS: list[str] = [
    "id",
    "name",
    "category",
    "price",
    "quantity",
    "tag",
    "sales_percent",
    "description",
    "specs",
    "colors",
    "variants",
    "image1",
    "image2",
    "image3",
    "image4",
    "image5",
]

DEFAULT_MEMORY_PATH = Path("data/piec_learning_memory.json")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.0-flash",
)
_MEMORY_LOCK = threading.Lock()
_REMBG_LOCK = threading.Lock()
_REMBG_SESSION: Any = None
_REMBG_LAST_ERROR: str = ""

_KNOWN_COLORS = (
    "Black",
    "White",
    "Blue",
    "Red",
    "Green",
    "Gold",
    "Silver",
    "Grey",
    "Gray",
    "Navy",
    "Purple",
    "Orange",
    "Pink",
)


def slugify_segment(value: str, fallback: str = "item", max_len: int = 64) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (value or "").strip()).strip("_")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len].strip("_") or fallback


def slugify_folder(value: str, fallback: str = "general") -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    return cleaned or fallback


def format_product_id(index: int) -> str:
    return f"PRD-{max(1, int(index)):04d}"


def _default_memory() -> dict[str, Any]:
    return {
        "categories": ["Power Banks", "Audio", "Chargers & Cables", "Phones", "Accessories"],
        "color_names": list(_KNOWN_COLORS),
        "examples": [],
        "correction_notes": [],
    }


def load_learning_memory(path: Path | str = DEFAULT_MEMORY_PATH) -> dict[str, Any]:
    p = Path(path)
    with _MEMORY_LOCK:
        if not p.exists():
            return _default_memory()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            base = _default_memory()
            if isinstance(data, dict):
                base["categories"] = list(dict.fromkeys((data.get("categories") or []) + base["categories"]))
                base["color_names"] = list(dict.fromkeys((data.get("color_names") or []) + base["color_names"]))
                base["examples"] = list(data.get("examples") or [])[-30:]
                base["correction_notes"] = list(data.get("correction_notes") or [])[-25:]
            return base
        except Exception:
            return _default_memory()


def save_learning_memory(memory: dict[str, Any], path: Path | str = DEFAULT_MEMORY_PATH) -> None:
    p = Path(path)
    with _MEMORY_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "categories": list(dict.fromkeys(memory.get("categories") or []))[:50],
            "color_names": list(dict.fromkeys(memory.get("color_names") or []))[:40],
            "examples": list(memory.get("examples") or [])[-30:],
            "correction_notes": list(memory.get("correction_notes") or [])[-25:],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _clean_color_text(raw_colors: str, known_colors: list[str]) -> str:
    text = (raw_colors or "").strip()
    if not text:
        return "Black"
    cleaned_parts: list[str] = []
    for part in re.split(r"[|;,]", text):
        piece, _, hex_code = (x.strip() for x in part.partition(":"))
        if not piece:
            continue
        matched = next((c for c in known_colors if c.lower() == piece.lower()), None)
        val = matched or piece.title()
        if re.fullmatch(r"#[0-9A-Fa-f]{6}", hex_code):
            val = f"{val}:{hex_code}"
        if val not in cleaned_parts:
            cleaned_parts.append(val)
    return " | ".join(cleaned_parts) if cleaned_parts else "Black"


def format_specs(value: Any) -> str:
    """PIEC specs layout: 'Key: value | Key: value'.

    Commas are left alone because they belong inside values ("5V=3A, 9V=2A").
    """
    if isinstance(value, dict):
        parts = [f"{k}: {', '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in value.items() if v]
    elif isinstance(value, list):
        parts = [str(v) for v in value]
    else:
        parts = re.split(r"\s*(?:\||;|\r?\n)\s*", str(value or ""))
    cleaned = [p.strip(" \t-*\u2022") for p in parts]
    return " | ".join(p for p in cleaned if p)


def record_user_corrections(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    path: Path | str = DEFAULT_MEMORY_PATH,
) -> int:
    memory = load_learning_memory(path)
    learned = 0
    before_by_id = {
        str(r.get("id") or r.get("name") or "").strip().lower(): r
        for r in before_rows
        if isinstance(r, dict)
    }

    for row in after_rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        cat = str(row.get("category") or "").strip()
        if cat and cat not in memory["categories"]:
            memory["categories"].append(cat)

        colors = _clean_color_text(str(row.get("colors") or ""), memory["color_names"])
        for c in [x.strip() for x in colors.split(",") if x.strip()]:
            if c not in memory["color_names"]:
                memory["color_names"].append(c)

        lookup = str(row.get("id") or name).strip().lower()
        prev = before_by_id.get(lookup)
        diffs: list[str] = []
        if prev:
            for col in ("name", "category", "tag", "sales_percent", "description", "specs", "colors", "variants"):
                old_v = str(prev.get(col) or "").strip()
                new_v = str(row.get(col) or "").strip()
                if old_v != new_v and new_v:
                    diffs.append(f"{col}: '{old_v}' -> '{new_v}'")
        if diffs:
            rule = f"Keep style like '{name}' (" + "; ".join(diffs[:3]) + ")"
            if rule not in memory["correction_notes"]:
                memory["correction_notes"].append(rule)
                learned += 1

        example = {
            col: str(row.get(col) or "").strip()
            for col in ("name", "category", "tag", "sales_percent", "description", "specs", "colors", "variants")
        }
        memory["examples"] = [
            e for e in memory["examples"] if (e.get("final") or {}).get("name") != name
        ] + [{"group_hint": name, "final": example}]
        memory["examples"] = memory["examples"][-30:]

    if learned or after_rows:
        save_learning_memory(memory, path)
    return learned


def _get_rembg_session(model_name: str = "u2net") -> Any:
    global _REMBG_SESSION, _REMBG_LAST_ERROR
    with _REMBG_LOCK:
        if _REMBG_SESSION is not None:
            return _REMBG_SESSION
        try:
            from rembg import new_session  # type: ignore

            _REMBG_SESSION = new_session(model_name)
            _REMBG_LAST_ERROR = ""
            return _REMBG_SESSION
        except Exception as exc:
            _REMBG_LAST_ERROR = f"{type(exc).__name__}: {exc}"
            return None


def prepare_studio_snap_bytes(
    raw: bytes,
    max_side: int = 1600,
    quality: int = 92,
    *,
    retouch: bool = False,
    retouch_problems: list[str] | None = None,
    **options: Any,
) -> tuple[bytes, str]:
    """Pixel-only studio shot, upgraded by a verified AI retouch when requested."""
    payload, mode = _prepare_pixels(raw, max_side, quality, **options)
    # A hand-set crop is the operator's choice, so it is left alone.
    if retouch and mode != "manual_crop":
        edited = ai_retouch(
            options.get("client"), raw, str(options.get("model_id") or DEFAULT_GEMINI_MODEL),
            retouch_problems if retouch_problems is not None else [],
        )
        if edited is not None:
            return edited, "ai_retouch"
    return payload, mode


def _prepare_pixels(
    raw: bytes,
    max_side: int = 1600,
    quality: int = 92,
    *,
    use_rembg: bool = True,
    rembg_model: str = "u2net",
    white_bg: bool = True,
    client: Any = None,
    model_id: str = DEFAULT_GEMINI_MODEL,
    problems: list[str] | None = None,
    crop: dict[str, Any] | None = None,
) -> tuple[bytes, str]:
    """
    Returns (png_bytes, mode_used).
    Removes background with rembg, trims/centers onto a clean studio canvas,
    and falls back to Pillow studio cleanup with an explicit reason if rembg fails.
    """
    mode_used = "pillow_studio"
    # Boxed products: straighten and crop. A cutout can erase parts of the packaging.
    if crop:
        return manual_box_shot(raw, crop), "manual_crop"
    found_problems: list[str] = [] if problems is None else problems
    boxed = box_studio_shot(raw, client, model_id, found_problems)
    if boxed is not None:
        return boxed, "package_crop"
    # Only cut out when Gemini clearly says it is not a box. On errors, remove nothing.
    if client is not None and not (found_problems and all("not a box" in p for p in found_problems)):
        return whole_photo_shot(raw), "whole_photo"

    with Image.open(io.BytesIO(raw)) as img:
        img = ImageOps.exif_transpose(img)
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )

        working = img.convert("RGBA") if img.mode != "RGBA" else img.copy()

        if use_rembg:
            session = _get_rembg_session(rembg_model)
            if session is not None:
                try:
                    from rembg import remove  # type: ignore

                    buf_in = io.BytesIO()
                    working.save(buf_in, format="PNG")
                    removed = remove(buf_in.getvalue(), session=session)
                    with Image.open(io.BytesIO(removed)) as cut_img:
                        working = cut_img.convert("RGBA")
                    alpha = working.getchannel("A").point(lambda a: 0 if a < 40 else a)
                    working.putalpha(alpha)
                    bbox = alpha.getbbox()
                    if bbox:
                        cropped = working.crop(bbox)
                        cw, ch = cropped.size
                        pad = int(max(cw, ch) * 0.08)
                        canvas_side = max(cw, ch) + pad * 2
                        canvas = Image.new("RGBA", (canvas_side, canvas_side), (0, 0, 0, 0))
                        canvas.paste(cropped, ((canvas_side - cw) // 2, (canvas_side - ch) // 2), cropped)
                        working = canvas
                    mode_used = f"rembg:{rembg_model}"
                except Exception as exc:
                    mode_used = f"pillow_fallback({type(exc).__name__}:{exc})"
            else:
                mode_used = f"pillow_fallback({_REMBG_LAST_ERROR or 'session_unavailable'})"

        if white_bg and working.mode == "RGBA":
            bg = Image.new("RGBA", working.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, working).convert("RGB")
        else:
            composited = working.convert("RGB")

        composited = ImageOps.autocontrast(composited, cutoff=1)
        composited = ImageEnhance.Contrast(composited).enhance(1.08)
        composited = ImageEnhance.Sharpness(composited).enhance(1.22)

        out = io.BytesIO()
        composited.save(out, format="PNG", optimize=True)
        return out.getvalue(), mode_used


def _collect_vision_bytes(items: list[Any], cfg: dict[str, Any], limit: int = 5) -> list[tuple[str, bytes]]:
    byte_map = dict(cfg.get("upload_byte_map") or {})
    out: list[tuple[str, bytes]] = []
    for item in items[:limit]:
        name = getattr(item, "name", None) or str(item)
        raw: bytes | None = None
        if isinstance(item, (bytes, bytearray)):
            raw = bytes(item)
        elif name in byte_map:
            raw = byte_map[name]
        elif hasattr(item, "getvalue"):
            try:
                raw = bytes(item.getvalue())
            except Exception:
                raw = None
        if raw:
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    w, h = img.size
                    longest = max(w, h)
                    if longest > 2200:
                        scale = 2200 / float(longest)
                        img = img.resize(
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            Image.Resampling.LANCZOS,
                        )
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=90, optimize=True)
                    out.append((name, buf.getvalue()))
            except Exception:
                out.append((name, raw))
    return out


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "429",
            "resource_exhausted",
            "rate limit",
            "deadline_exceeded",
            "timed out",
            "connection reset",
            "internal",
            "500",
            "502",
            "504",
        )
    )


def _candidate_gemini_models(preferred: str, cfg: dict[str, Any]) -> list[str]:
    extra = cfg.get("fallback_models") or os.getenv("GEMINI_FALLBACK_MODELS", "")
    extra_list: list[str] = []
    if isinstance(extra, (list, tuple)):
        extra_list = [str(m).strip() for m in extra if str(m).strip()]
    elif isinstance(extra, str) and extra.strip():
        extra_list = [part.strip() for part in extra.split(",") if part.strip()]

    raw_candidates = [preferred, *FALLBACK_GEMINI_MODELS, *extra_list]
    normalized: list[str] = []
    for cand in raw_candidates:
        model = str(cand or "").strip()
        if not model or model.startswith("gemini-2.5"):
            model = DEFAULT_GEMINI_MODEL
        if model not in normalized:
            normalized.append(model)
    return normalized


def extract_product_with_gemini(
    group_key: str,
    items: list[Any],
    cfg: dict[str, Any],
) -> tuple[dict[str, str], str, str]:
    # A restock reuses the approved details instead of reading the photos again.
    library = cfg.get("library_by_file") or {}
    saved = next((v for x in items if (v := library.get(str(getattr(x, "name", x))))), None)
    if saved:
        keys = ("name", "category", "tag", "sales_percent", "description", "specs", "colors", "variants")
        return {k: str(saved.get(k) or "") for k in keys}, "library", ""

    client = cfg.get("client")
    if client is None:
        return {}, "fallback_no_key", "GEMINI_API_KEY / client not configured."

    byte_map = dict(cfg.get("upload_byte_map") or {})
    preferred = str(cfg.get("gemini_model") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    ordered_items = (
        list(items[:5])
        if cfg.get("keep_photo_order")
        else order_product_views(items[:5], byte_map=byte_map, client=client, model_id=preferred)
    )
    vision_images = _collect_vision_bytes(ordered_items, cfg, limit=5)
    if not vision_images:
        return {}, "fallback_no_bytes", "No image bytes available for Gemini Vision."

    memory = load_learning_memory(Path(cfg.get("memory_path") or DEFAULT_MEMORY_PATH))
    models = _candidate_gemini_models(preferred, cfg)
    max_retries_per_model = max(1, int(cfg.get("gemini_retries") or cfg.get("max_retries") or 2))
    base_delay = float(cfg.get("gemini_retry_backoff_sec") or 1.5)

    note = resolve_spec_note(cfg.get("group_spec_notes"), group_key, items)
    categories = ", ".join(memory.get("categories") or [])
    notes = (memory.get("correction_notes") or [])[-8:]
    examples = (memory.get("examples") or [])[-6:]

    prompt = (
        "Inspect ALL attached product photos of the SAME product (photo 1 is the front/hero view; "
        "subsequent photos are back, side, and detail angles). Combine all visible details.\n"
        "Return STRICTLY a JSON object with keys: "
        "name, category, tag, sales_percent, description, specs, colors, variants.\n"
        "Rules:\n"
        "- name: exact brand + product line + model/capacity/wattage as printed on the box.\n"
        f"- category: plural store category (e.g. {categories}).\n"
        "- tag: 8-12 lowercase search keywords, comma-separated (brand, model, capacity, type).\n"
        "- sales_percent: numeric string like '0' or '15'.\n"
        "- description: 2-4 sentence retail description covering the main benefit, ports/features and warranty.\n"
        "- colors: colour of the product itself, not the box, e.g. 'Black' or 'Black | White'.\n"
        "- variants: 'Standard (<capacity> / <wattage>)', e.g. 'Standard (20000mAh / 15W)', else 'Standard'.\n"
        f"Group hint: {group_key}\n"
        f"Operator note: {note or 'none'}\n"
    )
    if notes:
        prompt += "Learned store edits:\n- " + "\n- ".join(notes) + "\n"
    if examples:
        prompt += "Approved catalog examples:\n" + json.dumps(examples, ensure_ascii=False) + "\n"

    # Last, so older examples in learning memory cannot override the layout.
    prompt += (
        "\nSPECS FORMAT (mandatory): one string of 'Key: value' pairs separated by ' | '.\n"
        "Order: Model, Capacity, Technology, each Input port, each Output port, Total Output, "
        "Features, Included, Warranty. Give every port its own pair with its full ratings. Example:\n"
        "Model: OPB-1302 | Capacity: 30000mAh (111Wh) | Input 1 (Type-C): 5V/3A, 15W Max | "
        "Output 1 (USB-A): 5V/3A, 15W Max | Cable: 100cm Type-C Included | Warranty: 365 Days\n"
        "The example shows layout only. Include only what is printed on these photos; "
        "leave out any pair you cannot read, and never guess a value.\n"
    )

    errors: list[str] = []
    try:
        from google.genai import types  # type: ignore

        contents: list[Any] = [prompt]
        for idx, (fname, jpeg_bytes) in enumerate(vision_images, start=1):
            view_label = "FRONT/HERO" if idx == 1 else f"ANGLE_{idx}"
            contents.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
            contents.append(f"View={view_label} Photo={fname}")

        gen_cfg = types.GenerateContentConfig(response_mime_type="application/json")
        for model_id in models:
            for attempt in range(max_retries_per_model):
                try:
                    resp = client.models.generate_content(model=model_id, contents=contents, config=gen_cfg)
                    raw = (getattr(resp, "text", "") or "").strip()
                    match = re.search(r"\{.*\}", raw, re.DOTALL)
                    if not match:
                        errors.append(f"Gemini ({model_id}) returned non-JSON output.")
                        break
                    parsed = json.loads(match.group(0))
                    if not isinstance(parsed, dict):
                        errors.append(f"Gemini ({model_id}) JSON root was not an object.")
                        break
                    keys = ("name", "category", "tag", "sales_percent", "description", "specs", "colors", "variants")
                    cleaned = {k: str(parsed.get(k) or "").strip() for k in keys}
                    cleaned["specs"] = format_specs(parsed.get("specs"))
                    return cleaned, f"gemini:{model_id}", ""
                except Exception as exc:
                    err_msg = f"Gemini ({model_id}) attempt {attempt + 1}/{max_retries_per_model} failed: {type(exc).__name__}: {exc}"
                    errors.append(err_msg)
                    if attempt + 1 < max_retries_per_model and _is_transient_gemini_error(exc):
                        sleep_for = base_delay * (2**attempt) + random.uniform(0.15, 0.75)
                        time.sleep(min(sleep_for, 12.0))
                        continue
                    break
        return {}, "fallback_error", " | ".join(errors[-4:])
    except Exception as exc:
        return {}, "fallback_error", f"Gemini SDK error: {type(exc).__name__}: {exc}"


def build_piec_row(group_key: str, items: list[Any], cfg: dict[str, Any]) -> dict[str, Any]:
    memory = load_learning_memory(Path(cfg.get("memory_path") or DEFAULT_MEMORY_PATH))
    row_index = int(cfg.get("row_index") or 1)
    product_id = str(cfg.get("product_id") or format_product_id(row_index)).strip()

    ai = dict(cfg.get("ai_extraction") or {})
    ai_status = str(cfg.get("ai_status") or "unknown")
    ai_error = str(cfg.get("ai_error") or "")

    if not ai:
        ai, ai_status, ai_error = extract_product_with_gemini(group_key, items, cfg)

    base_key = group_key.split(" [", 1)[0].strip()
    note = resolve_spec_note(cfg.get("group_spec_notes"), group_key, items)

    ordered_items = list(items[:5]) if cfg.get("keep_photo_order") else order_product_views(
        items[:5],
        byte_map=dict(cfg.get("upload_byte_map") or {}),
        client=cfg.get("client"),
        model_id=str(cfg.get("gemini_model") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL),
    )
    uploads = list(cfg.get("uploaded_assets") or [])
    urls = [str(u.get("url") or "").strip() for u in uploads if u.get("url")]
    fallback_names = [str(getattr(x, "name", x) or "").strip() for x in ordered_items]
    media = urls if urls else fallback_names

    name = ai.get("name") or note or base_key
    category = ai.get("category") or ("Power Banks" if "power" in f"{name} {note}".lower() else "Electronics")

    base_price = float(cfg.get("default_price") or 0.0)
    markup = float(cfg.get("markup_pct") or 0.0)
    price = round(base_price * (1.0 + markup / 100.0), 2) if base_price > 0 else 0

    sales_raw = ai.get("sales_percent") or "0"
    try:
        parsed_sale = float(sales_raw)
        sales_percent: Any = int(parsed_sale) if parsed_sale.is_integer() else parsed_sale
    except Exception:
        sales_percent = 0

    # A price typed on the review screen is the selling price: no markup.
    names = [str(getattr(x, "name", x)) for x in items]
    entered_price = next((v for n in names if (v := (cfg.get("price_by_file") or {}).get(n))), None)
    entered_stock = next((v for n in names if (v := (cfg.get("stock_by_file") or {}).get(n))), None)
    if entered_price:
        price = float(entered_price)

    row: dict[str, Any] = {
        "id": product_id,
        "name": name,
        "category": category,
        "price": price,
        "quantity": int(entered_stock or cfg.get("default_quantity") or 1),
        "tag": ai.get("tag") or "",
        "sales_percent": sales_percent,
        "description": ai.get("description") or f"{name} product listing.",
        "specs": format_specs(ai.get("specs") or note),
        "colors": _clean_color_text(ai.get("colors") or "", memory.get("color_names") or list(_KNOWN_COLORS)),
        "variants": ai.get("variants") or "Standard",
        "_ai_status": ai_status,
        "_ai_error": ai_error,
    }
    for i in range(1, 6):
        row[f"image{i}"] = media[i - 1] if i - 1 < len(media) else ""
    return row


def rows_without_price(rows: list[Any]) -> list[str]:
    """Names of products that must not be exported yet."""
    missing = []
    for row in normalize_piec_rows(rows):
        text = re.sub(r"[^\d.]", "", str(row["price"]).split("-")[0])
        try:
            priced = float(text) > 0
        except ValueError:
            priced = False
        if not priced:
            missing.append(str(row["name"] or "(unnamed)"))
    return missing


def normalize_piec_rows(rows: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(rows, start=1):
        src = dict(raw) if isinstance(raw, dict) else {}
        if "sales_percent" not in src and "sale_percent" in src:
            src["sales_percent"] = src["sale_percent"]
        urls = src.get("image_urls")
        if isinstance(urls, list):
            for i in range(1, 6):
                if not src.get(f"image{i}") and i - 1 < len(urls):
                    src[f"image{i}"] = urls[i - 1]
        if not str(src.get("id") or "").strip():
            src["id"] = format_product_id(idx)
        if src.get("price") in ("", None):
            src["price"] = 0
        if src.get("sales_percent") in ("", None):
            src["sales_percent"] = 0
        if src.get("quantity") in ("", None):
            src["quantity"] = 1
        out.append({col: src.get(col, "") for col in PIEC_COLUMNS})
    return out


EXPORT_COLUMNS: list[str] = ["sale_percent" if c == "sales_percent" else c for c in PIEC_COLUMNS]


def _export_rows(rows: list[Any]) -> list[dict[str, Any]]:
    """Match the PIEC import template: blank id, 'sale_percent' as a fraction (15 -> 0.15)."""
    out = []
    for row in normalize_piec_rows(rows):
        try:
            sale = float(str(row["sales_percent"]).strip().rstrip("%") or 0)
        except ValueError:
            sale = 0.0
        row["sale_percent"] = round(sale / 100, 4) if sale >= 1 else sale
        row["id"] = ""
        out.append({col: row[col] for col in EXPORT_COLUMNS})
    return out


def piec_rows_to_csv_bytes(rows: list[Any]) -> bytes:
    normalized = _export_rows(rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(normalized)
    return buf.getvalue().encode("utf-8")


def piec_rows_to_excel_bytes(rows: list[Any]) -> tuple[bytes, str, str]:
    normalized = _export_rows(rows)
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(normalized, columns=EXPORT_COLUMNS)
        for engine in ("openpyxl", "xlsxwriter"):
            try:
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine=engine) as writer:
                    df.to_excel(writer, index=False, sheet_name="Catalog")
                return (
                    buf.getvalue(),
                    "Catalog_piec_import.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except Exception:
                continue
    except Exception:
        pass
    return piec_rows_to_csv_bytes(normalized), "Catalog_piec_import.csv", "text/csv"
