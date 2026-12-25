from dataclasses import dataclass
import hashlib
import re
from typing import Callable, Literal
from google import genai
from .schemas import CatalogDraft, CrossCheckResult
from .image_pipeline import (
    build_category_folder,
    clean_product_image,
    prepare_clear_image,
    sanitize_id,
    upload_cleared_image,
)

OnRetry = Callable[[int, BaseException, float], None] | None
ImageMode = Literal["auto_clean", "already_clear"]

_COLOR_ALIASES: dict[str, str] = {
    "midnight black": "black",
    "jet black": "black",
    "space black": "black",
    "obsidian": "black",
    "graphite": "gray",
    "space gray": "gray",
    "space grey": "gray",
    "natural titanium": "titanium",
    "desert titanium": "titanium",
    "starlight": "cream",
    "alpine green": "green",
}


def normalize_variant_text(text: str) -> str:
    """Normalize spacing, storage units, and common color aliases for stable hashing."""
    s = (text or "").strip().lower()
    s = re.sub(r"(\d+)\s*(gb|tb|mb|mah|w)\b", r"\1\2", s)
    s = re.sub(r"\s+", " ", s)
    for alias, canonical in _COLOR_ALIASES.items():
        s = re.sub(rf"\b{re.escape(alias)}\b", canonical, s)
    return s.strip()


def _slug(text: str, length: int = 4) -> str:
    cleaned = re.sub(r"[^A-Z0-9]+", "", (text or "").upper())
    return (cleaned[:length] or "GEN").ljust(length, "X")


def generate_sku(category: str, name: str, variant: str = "", color: str = "") -> str:
    """Generate a deterministic SKU from normalized category, model, variant, and color."""
    norm_cat = normalize_variant_text(category)
    norm_name = normalize_variant_text(name)
    norm_var = normalize_variant_text(variant)
    norm_color = normalize_variant_text(color)

    cat_code = _slug(norm_cat, 3)
    model_code = _slug(norm_name, 5)
    var_code = _slug(f"{norm_var}{norm_color}", 4)

    fingerprint = "|".join(p for p in (norm_cat, norm_name, norm_var, norm_color) if p)
    digest = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:4].upper()
    return f"{cat_code}-{model_code}-{var_code}-{digest}"


@dataclass
class Defaults:
    price: float = 0.0
    quantity: int = 1
    sales_percent: float = 0.0


@dataclass
class ProcessedItem:
    row: dict
    audit: dict
    cleared_images: list[bytes]
    draft: CatalogDraft
    check: CrossCheckResult


def process_product_group(
    client: genai.Client | None,
    prod_id: str,
    raw_images: list[bytes],
    folder: str,
    defaults: Defaults,
    extract_fn: Callable,
    audit_fn: Callable,
    image_mode: ImageMode = "auto_clean",
    upload_to_cloudinary: bool = True,
    run_gemini_extraction: bool = True,
    include_batch_prefix: bool = True,
    confidence_threshold: int = 80,
    on_retry: OnRetry = None,
) -> ProcessedItem:
    selected = raw_images[:5]
    if image_mode == "already_clear":
        cleared_list = [prepare_clear_image(b) for b in selected]
    else:
        cleared_list = [clean_product_image(b) for b in selected]

    if run_gemini_extraction and client is not None:
        draft: CatalogDraft = extract_fn(client, cleared_list, on_retry=on_retry)
        check: CrossCheckResult = audit_fn(client, cleared_list, draft, on_retry=on_retry)
    else:
        draft = CatalogDraft(name=prod_id, category="Uncategorized")
        check = CrossCheckResult(is_match=True, confidence_score=100, reason="Skipped Gemini extraction")

    category_folder = build_category_folder(
        folder,
        draft.category,
        include_batch_prefix=include_batch_prefix,
    )
    safe_base = sanitize_id(f"{prod_id}_{draft.name}")

    if upload_to_cloudinary:
        urls = [
            upload_cleared_image(
                img,
                public_id=f"{safe_base}_img{idx}",
                folder=category_folder,
                on_retry=on_retry,
            )
            for idx, img in enumerate(cleared_list, start=1)
        ]
    else:
        urls = []

    img_slots = {f"image{n}": (urls[n - 1] if n <= len(urls) else "") for n in range(1, 6)}
    status = "VERIFIED" if (check.is_match and check.confidence_score >= confidence_threshold) else "NEEDS_REVIEW"

    sku = generate_sku(
        category=draft.category,
        name=draft.name,
        variant=draft.variants,
        color=draft.colors,
    )

    row = {
        "id": prod_id,
        "sku": sku,
        "name": draft.name,
        "category": draft.category,
        "price": draft.price if draft.price > 0 else defaults.price,
        "quantity": draft.quantity if draft.quantity > 0 else defaults.quantity,
        "tag": draft.tag,
        "sales_percent": draft.sales_percent if draft.sales_percent > 0 else defaults.sales_percent,
        "description": draft.description,
        "specs": draft.specs,
        "colors": draft.colors,
        "variants": draft.variants,
        **img_slots,
    }
    audit = {
        "id": prod_id,
        "sku": sku,
        "name": draft.name,
        "cloudinary_folder": category_folder if upload_to_cloudinary else "(skipped)",
        "photos_used": len(cleared_list),
        "status": status,
        "confidence_score": check.confidence_score,
        "reason": check.reason,
    }
    return ProcessedItem(row=row, audit=audit, cleared_images=cleared_list, draft=draft, check=check)
