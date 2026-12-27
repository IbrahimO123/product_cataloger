from typing import Any, Callable

from cataloger.core.catalog_builder import (
    Defaults,
    ProcessedItem,
    build_audit_record,
    build_catalog_row,
    invoke_extract_fn,
)
from cataloger.core.image_pipeline import (
    build_cloudinary_folder,
    clean_product_images,
    group_uploads,
    sanitize_id,
    upload_cleared_image,
)
from cataloger.schemas import CatalogDraft, CrossCheckResult


def process_product_group(
    client: Any,
    prod_id: str,
    raw_images: list[bytes],
    folder: str,
    defaults: Defaults,
    extract_fn: Callable[..., CatalogDraft],
    audit_fn: Callable[[Any, list[bytes], CatalogDraft], CrossCheckResult],
    image_mode: str = "auto_clean",
    upload_to_cloudinary: bool = True,
    run_gemini_extraction: bool = True,
    include_batch_prefix: bool = True,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    brand_template_prompt: str = "",
) -> ProcessedItem:
    _ = on_retry
    images = list(raw_images[:5])
    cleared_images = images if image_mode == "already_clear" else clean_product_images(images)

    if run_gemini_extraction and client is not None:
        draft = invoke_extract_fn(extract_fn, client, cleared_images, brand_template_prompt)
        check = audit_fn(client, cleared_images, draft)
    else:
        draft = CatalogDraft(
            name=f"Product {prod_id}",
            category="Uncategorized",
            description="",
            specs="",
            colors="",
            variants="",
        )
        check = CrossCheckResult(is_match=True, confidence_score=80, reason="Gemini extraction skipped")

    target_folder = build_cloudinary_folder(
        base_folder=folder,
        category=draft.category,
        include_batch_prefix=include_batch_prefix,
    )

    urls: list[str] = []
    if upload_to_cloudinary:
        safe_base = sanitize_id(f"{prod_id}_{draft.name}")
        for idx, img_bytes in enumerate(cleared_images, start=1):
            urls.append(
                upload_cleared_image(
                    img_bytes,
                    public_id=f"{safe_base}_img{idx}",
                    folder=target_folder,
                )
            )

    row = build_catalog_row(prod_id, draft, defaults, urls)
    audit = build_audit_record(prod_id, row["sku"], draft, target_folder, len(cleared_images), check)

    return ProcessedItem(
        prod_id=prod_id,
        group_key=prod_id,
        draft=draft,
        audit=audit,
        row=row,
        cleared_images=cleared_images,
    )


__all__ = [
    "Defaults",
    "ProcessedItem",
    "group_uploads",
    "process_product_group",
]
