from dataclasses import dataclass
import inspect
from typing import Any, Callable

from cataloger.core.image_pipeline import sanitize_id
from cataloger.schemas import CatalogDraft, CrossCheckResult


@dataclass
class Defaults:
    price: float = 0.0
    quantity: int = 1
    sales_percent: float = 0.0


@dataclass
class ProcessedItem:
    prod_id: str
    group_key: str
    draft: CatalogDraft
    audit: dict[str, Any]
    row: dict[str, Any]
    cleared_images: list[bytes]


def invoke_extract_fn(
    extract_fn: Callable[..., CatalogDraft],
    client: Any,
    images: list[bytes],
    brand_template_prompt: str = "",
) -> CatalogDraft:
    """Call extract_fn while injecting optional brand-template instructions if supported."""
    if not brand_template_prompt:
        return extract_fn(client, images)
    try:
        params = inspect.signature(extract_fn).parameters
        if "brand_instructions" in params:
            return extract_fn(client, images, brand_instructions=brand_template_prompt)
        if "template_prompt" in params:
            return extract_fn(client, images, template_prompt=brand_template_prompt)
        if len(params) >= 3:
            return extract_fn(client, images, brand_template_prompt)
    except (TypeError, ValueError):
        pass
    return extract_fn(client, images)


def build_catalog_row(
    prod_id: str,
    draft: CatalogDraft,
    defaults: Defaults,
    urls: list[str],
) -> dict[str, Any]:
    """Assemble the normalized spreadsheet/export row with image1..image5 slots."""
    slots = {f"image{n}": (urls[n - 1] if n <= len(urls) else "") for n in range(1, 6)}
    return {
        "id": prod_id,
        "sku": sanitize_id(f"{prod_id}_{draft.name}")[:32],
        "name": draft.name,
        "category": draft.category,
        "description": draft.description,
        "specs": draft.specs,
        "colors": draft.colors,
        "variants": draft.variants,
        "price": defaults.price,
        "quantity": defaults.quantity,
        "sales_percent": defaults.sales_percent,
        **slots,
    }


def build_audit_record(
    prod_id: str,
    sku: str,
    draft: CatalogDraft,
    target_folder: str,
    photos_used: int,
    check: CrossCheckResult,
) -> dict[str, Any]:
    """Build the QC cross-check audit entry for a processed product."""
    status = "VERIFIED" if (check.is_match and check.confidence_score >= 80) else "NEEDS_REVIEW"
    return {
        "id": prod_id,
        "sku": sku,
        "name": draft.name,
        "cloudinary_folder": target_folder,
        "photos_used": photos_used,
        "status": status,
        "confidence_score": check.confidence_score,
        "reason": check.reason,
    }
