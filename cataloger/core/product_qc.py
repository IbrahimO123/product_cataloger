import time
from typing import Any
import streamlit as st

from cataloger.checkpoints import persist_session_checkpoint
from cataloger.core.image_pipeline import rotate_image_bytes, sanitize_id, upload_cleared_image
from cataloger.gemini_extractor import cross_check_draft, extract_catalog_draft
from cataloger.pipeline import Defaults, process_product_group
from cataloger.schemas import CatalogDraft, CrossCheckResult
from cataloger.workers.worker_manager import parse_prod_num, upsert_item_results


def _find_item(prod_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    entry = next((e for e in st.session_state["rendered_items"] if e.get("prod_id") == prod_id), None)
    row = next((r for r in st.session_state["catalog_rows"] if r.get("id") == prod_id), None)
    if not entry or not row:
        raise ValueError(f"Product {prod_id} not found.")
    return entry, row


def _next_product_id() -> str:
    max_num = 0
    for row in st.session_state["catalog_rows"]:
        max_num = max(max_num, parse_prod_num(str(row.get("id", ""))))
    for entry in st.session_state["rendered_items"]:
        max_num = max(max_num, parse_prod_num(str(entry.get("prod_id", ""))))
    return f"PRD-{max_num + 1:04d}"


def reorder_product_images(prod_id: str, new_urls: list[str], signature: str) -> None:
    ordered = [u.strip() for u in new_urls if str(u or "").strip()][:5]
    slots = {f"image{n}": (ordered[n - 1] if n <= len(ordered) else "") for n in range(1, 6)}
    for row in st.session_state["catalog_rows"]:
        if row.get("id") == prod_id:
            row.update(slots)
    for entry in st.session_state["rendered_items"]:
        if entry.get("prod_id") == prod_id:
            entry["urls"] = ordered
            if isinstance(entry.get("row"), dict):
                entry["row"].update(slots)
            imgs = entry.get("images") or []
            if len(imgs) == len(ordered) and entry.get("old_urls"):
                url_to_img = {u: imgs[i] for i, u in enumerate(entry["old_urls"]) if i < len(imgs)}
                entry["images"] = [url_to_img[u] for u in ordered if u in url_to_img]
            entry["old_urls"] = list(ordered)
    persist_session_checkpoint(signature)


def rotate_product_image(
    prod_id: str,
    slot_idx: int,
    degrees: int,
    config: dict[str, Any],
    signature: str,
) -> None:
    entry, row = _find_item(prod_id)
    imgs = list(entry.get("images") or [])
    if slot_idx < 0 or slot_idx >= len(imgs):
        raise ValueError(f"No cached image bytes for {prod_id} slot {slot_idx + 1}.")
    rotated = rotate_image_bytes(imgs[slot_idx], degrees)
    imgs[slot_idx] = rotated
    entry["images"] = imgs
    if config.get("do_cloudinary", True):
        safe_base = sanitize_id(f"{prod_id}_{row.get('name', prod_id)}")
        folder = entry.get("folder") or config.get("batch_folder", "catalog")
        new_url = upload_cleared_image(
            rotated,
            public_id=f"{safe_base}_img{slot_idx + 1}_rot{int(time.time())}",
            folder=folder,
        )
        if slot_idx < 5:
            row[f"image{slot_idx + 1}"] = new_url
            entry["row"] = dict(row)
        clean_urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
        clean_urls = [u for u in clean_urls if u]
        entry["urls"] = clean_urls
        entry["old_urls"] = list(clean_urls)
    persist_session_checkpoint(signature)


def rerun_single_product(
    prod_id: str,
    config: dict[str, Any],
    signature: str,
    use_existing_urls_only: bool = True,
) -> None:
    entry, row = _find_item(prod_id)
    urls = [
        str(row.get(f"image{n}") or "").strip()
        for n in range(1, 6)
        if str(row.get(f"image{n}") or "").strip()
    ]
    raw_images = entry.get("images") or []
    client = config.get("client")
    run_gemini = bool(config.get("run_gemini", True))

    if use_existing_urls_only and urls:
        if run_gemini and client is not None and raw_images:
            draft = extract_catalog_draft(client, raw_images[:5])
            check = cross_check_draft(client, raw_images[:5], draft)
        else:
            draft = CatalogDraft(
                name=row.get("name") or prod_id,
                category=row.get("category") or "Uncategorized",
            )
            check = CrossCheckResult(is_match=True, confidence_score=85, reason="Regrouped manually")
        status = "VERIFIED" if (check.is_match and check.confidence_score >= 80) else "NEEDS_REVIEW"
        updated_row = {
            **row,
            "name": draft.name or row.get("name", prod_id),
            "category": draft.category or row.get("category", "Uncategorized"),
            "description": draft.description or row.get("description", ""),
            "specs": draft.specs or row.get("specs", ""),
            "colors": draft.colors or row.get("colors", ""),
            "variants": draft.variants or row.get("variants", ""),
        }
        updated_audit = {
            "id": prod_id,
            "sku": updated_row.get("sku", ""),
            "name": updated_row["name"],
            "cloudinary_folder": entry.get("folder", ""),
            "photos_used": len(urls),
            "status": status,
            "confidence_score": check.confidence_score,
            "reason": check.reason,
        }
        updated_entry = {
            **entry,
            "title": f"{prod_id} — {updated_row['name']} [{status} | {check.confidence_score}%]",
            "urls": urls,
            "old_urls": list(urls),
            "row": updated_row,
        }
        upsert_item_results(prod_id, updated_row, updated_audit, updated_entry)
        persist_session_checkpoint(signature)
        return

    if not raw_images:
        raise ValueError(f"No cached image bytes for {prod_id} to re-process.")
    defaults = Defaults(
        price=config.get("default_price", 0.0),
        quantity=config.get("default_qty", 1),
        sales_percent=config.get("default_sales", 0.0),
    )
    item = process_product_group(
        client=client,
        prod_id=prod_id,
        raw_images=raw_images,
        folder=config["batch_folder"],
        defaults=defaults,
        extract_fn=extract_catalog_draft,
        audit_fn=cross_check_draft,
        image_mode=config["image_mode"],
        upload_to_cloudinary=bool(config.get("do_cloudinary", True)),
        run_gemini_extraction=run_gemini,
        include_batch_prefix=config["include_batch_prefix"],
    )
    new_urls = [item.row[f"image{n}"] for n in range(1, 6) if item.row.get(f"image{n}")] or urls
    updated_entry = {
        "prod_id": prod_id,
        "title": f"{prod_id} — {item.draft.name} [{item.audit['status']} | {item.audit['confidence_score']}%]",
        "folder": item.audit["cloudinary_folder"],
        "images": item.cleared_images,
        "urls": new_urls,
        "old_urls": list(new_urls),
        "row": item.row,
    }
    upsert_item_results(prod_id, item.row, item.audit, updated_entry)
    persist_session_checkpoint(signature)


def split_product_group(
    prod_id: str,
    split_urls: list[str],
    config: dict[str, Any],
    signature: str,
) -> str:
    selected = {u.strip() for u in split_urls if str(u or "").strip()}
    if not selected:
        raise ValueError("Select at least one image URL to split.")
    entry, row = _find_item(prod_id)
    current = [
        str(row.get(f"image{n}") or "").strip()
        for n in range(1, 6)
        if str(row.get(f"image{n}") or "").strip()
    ]
    remaining = [u for u in current if u not in selected]
    moved = [u for u in current if u in selected]
    if not remaining:
        raise ValueError("Cannot split all images out; use Re-run Only This Product.")

    rem_slots = {f"image{n}": (remaining[n - 1] if n <= len(remaining) else "") for n in range(1, 6)}
    row.update(rem_slots)
    entry.update({"urls": remaining, "old_urls": list(remaining)})
    if isinstance(entry.get("row"), dict):
        entry["row"].update(rem_slots)

    new_id = _next_product_id()
    moved_slots = {f"image{n}": (moved[n - 1] if n <= len(moved) else "") for n in range(1, 6)}
    new_row = {**row, "id": new_id, "name": f"{new_id} (Split)", **moved_slots}
    new_audit = {
        "id": new_id,
        "sku": "",
        "name": new_row["name"],
        "cloudinary_folder": entry.get("folder", ""),
        "photos_used": len(moved),
        "status": "NEEDS_REVIEW",
        "confidence_score": 0,
        "reason": f"Split from {prod_id}",
    }
    new_entry = {
        "prod_id": new_id,
        "title": f"{new_id} — {new_row['name']} [NEEDS_REVIEW | 0%]",
        "folder": entry.get("folder", ""),
        "images": [],
        "urls": moved,
        "old_urls": list(moved),
        "row": new_row,
    }
    upsert_item_results(new_id, new_row, new_audit, new_entry)
    rerun_single_product(prod_id, config, signature, use_existing_urls_only=True)
    rerun_single_product(new_id, config, signature, use_existing_urls_only=True)
    return new_id
