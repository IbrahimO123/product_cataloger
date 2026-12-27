import time
from typing import Any
import pandas as pd
import streamlit as st

from cataloger.checkpoints import persist_session_checkpoint
from cataloger.core.brand_templates import (
    BrandTemplate,
    build_template_prompt_instructions,
    load_brand_templates,
    save_brand_template,
)
from cataloger.core.canvas_normalizer import normalize_product_canvas
from cataloger.core.image_pipeline import sanitize_id, upload_cleared_image
from cataloger.core.inbox_sync import cache_uploaded_files, get_file_bytes
from cataloger.core.ocr_assist import (
    extract_label_ocr_gemini,
    extract_label_ocr_tesseract,
    merge_ocr_into_row,
)
from cataloger.core.pricing_calc import apply_pricing_rules
from cataloger.core.zip_batch import extract_zip_to_staged_uploads


def render_zip_batch_panel(disabled: bool = False) -> None:
    with st.expander("ZIP Batch Upload (Folder-per-Product)", expanded=False):
        zip_file = st.file_uploader("Upload catalog ZIP", type=["zip"], key="zip_batch_uploader")
        if zip_file and st.button("Extract ZIP into Staging", disabled=disabled):
            items = extract_zip_to_staged_uploads(zip_file.getvalue())
            existing = list(st.session_state.get("direct_staged_uploads") or [])
            seen = {x.source_key for x in existing}
            merged = existing + [x for x in items if x.source_key not in seen]
            st.session_state["direct_staged_uploads"] = merged
            cache_uploaded_files(merged)
            st.success(f"Staged {len(items)} image(s) from ZIP.")
            st.rerun()


def render_brand_template_panel() -> BrandTemplate:
    templates = load_brand_templates()
    names = list(templates.keys())
    with st.expander("Brand Voice & Taxonomy Templates", expanded=False):
        selected = st.selectbox("Active template", options=names, key="active_brand_template")
        tpl = templates[selected]
        voice = st.text_area("Voice rules", value=tpl.voice, key="tpl_voice")
        naming = st.text_input("Naming rule", value=tpl.naming_rule, key="tpl_naming")
        cats_raw = st.text_input("Categories (comma-separated)", value=", ".join(tpl.categories), key="tpl_cats")
        max_chars = st.number_input("Max description chars", min_value=80, max_value=2000, value=tpl.max_description_chars)
        if st.button("Save Template"):
            updated = BrandTemplate(
                name=selected,
                voice=voice.strip(),
                naming_rule=naming.strip() or "{Product Name}",
                categories=[c.strip() for c in cats_raw.split(",") if c.strip()] or ["Uncategorized"],
                max_description_chars=int(max_chars),
            )
            save_brand_template(updated)
            st.success(f"Saved template '{selected}'.")
            tpl = updated
        st.caption("Prompt snippet")
        st.code(build_template_prompt_instructions(tpl), language="text")
    return tpl


def render_bulk_pricing_and_edits(rows: list[dict[str, Any]], disabled: bool = False) -> list[dict[str, Any]]:
    if not rows:
        return rows
    updated = [dict(r) for r in rows]
    with st.expander("Bulk Editing & Pricing / Margin Calculator", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        markup = c1.number_input("Markup %", min_value=0.0, max_value=500.0, value=25.0, step=5.0)
        step = c2.number_input("Round to", min_value=0.0, max_value=10000.0, value=500.0, step=100.0)
        sale_pct = c3.number_input("Sale %", min_value=0.0, max_value=90.0, value=0.0, step=5.0)
        overwrite = c4.checkbox("Overwrite prices", value=False)
        if st.button("Apply Pricing & Margin Rules", disabled=disabled):
            updated = apply_pricing_rules(updated, markup, step, sale_pct, overwrite)
            st.session_state["catalog_rows"] = updated
            st.rerun()

        b1, b2, b3 = st.columns(3)
        bulk_cat = b1.text_input("Bulk category", key="bulk_cat_input")
        bulk_qty = b2.number_input("Bulk quantity", min_value=0, value=1, key="bulk_qty_input")
        if b3.button("Apply Bulk Category & Qty", disabled=disabled):
            for r in updated:
                if bulk_cat.strip():
                    r["category"] = bulk_cat.strip()
                r["quantity"] = int(bulk_qty)
            st.session_state["catalog_rows"] = updated
            st.rerun()

        summary_cols = [
            c for c in ("id", "sku", "name", "cost_price", "price", "margin_pct", "sales_percent")
            if any(c in r for r in updated)
        ]
        if summary_cols:
            st.dataframe(pd.DataFrame(updated)[summary_cols], use_container_width=True)
    return updated


def _sync_normalized_urls_to_rows(prod_id: str, urls: list[str]) -> None:
    slots = {f"image{n}": (urls[n - 1] if n <= len(urls) else "") for n in range(1, 6)}
    for row in st.session_state.get("catalog_rows") or []:
        if row.get("id") == prod_id:
            row.update(slots)


def render_ocr_and_canvas_tools(
    client: Any,
    disabled: bool = False,
    signature: str = "",
    do_cloudinary: bool = True,
    batch_folder: str = "catalog",
) -> None:
    staged = (
        list(st.session_state.get("direct_staged_uploads") or [])
        + list(st.session_state.get("inbox_uploads") or [])
    )
    rows = list(st.session_state.get("catalog_rows") or [])
    with st.expander("OCR Assist & Canvas Normalization", expanded=False):
        if staged:
            names = [f.name for f in staged]
            pick = st.selectbox("Photo for OCR", options=names, key="ocr_photo_pick")
            engine = st.radio("OCR engine", ["Gemini Vision", "Tesseract"], horizontal=True)
            row_labels = [
                f"{r.get('id', f'row-{i}')} — {r.get('name', '')} ({r.get('sku', 'no-sku')})"
                for i, r in enumerate(rows)
            ]
            target_idx = 0
            if row_labels:
                chosen = st.selectbox("Target product row for OCR", options=row_labels, key="ocr_target_row")
                target_idx = row_labels.index(chosen)

            if st.button("Run Label OCR", disabled=disabled):
                target = next(f for f in staged if f.name == pick)
                raw = get_file_bytes(target)
                data = (
                    extract_label_ocr_gemini(client, raw)
                    if engine == "Gemini Vision"
                    else extract_label_ocr_tesseract(raw)
                )
                st.json(data)
                if rows:
                    rows[target_idx] = merge_ocr_into_row(rows[target_idx], data)
                    st.session_state["catalog_rows"] = rows
                    if signature:
                        persist_session_checkpoint(signature)

        entries = list(st.session_state.get("rendered_items") or [])
        if entries:
            ratio = st.selectbox("Aspect ratio", ["1:1", "4:5", "16:9"], key="canvas_ratio")
            size = st.selectbox("Canvas px", [800, 1000, 1200, 1600], index=1, key="canvas_size")
            pad = st.slider("Padding ratio", min_value=0.0, max_value=0.35, value=0.1, step=0.05)
            transp = st.checkbox("Transparent PNG background", value=False)
            reupload = st.checkbox("Re-upload normalized images to Cloudinary & update URLs", value=do_cloudinary)
            if st.button("Normalize All Cached Product Canvases", disabled=disabled):
                count = 0
                stamp = int(time.time())
                for entry in entries:
                    imgs = entry.get("images") or []
                    norm_imgs = [
                        normalize_product_canvas(
                            b,
                            aspect_ratio=ratio,
                            target_size=int(size),
                            padding_ratio=pad,
                            transparent_bg=transp,
                        )
                        for b in imgs
                    ]
                    entry["images"] = norm_imgs
                    count += len(norm_imgs)

                    if reupload and norm_imgs:
                        prod_id = entry.get("prod_id", "PRD")
                        folder = entry.get("folder") or batch_folder
                        safe_base = sanitize_id(f"{prod_id}_norm_{ratio.replace(':', 'x')}_{stamp}")
                        new_urls = [
                            upload_cleared_image(
                                img_bytes,
                                public_id=f"{safe_base}_img{idx}",
                                folder=folder,
                            )
                            for idx, img_bytes in enumerate(norm_imgs[:5], start=1)
                        ]
                        entry["urls"] = new_urls
                        entry["old_urls"] = list(new_urls)
                        if isinstance(entry.get("row"), dict):
                            entry["row"].update({f"image{n}": (new_urls[n - 1] if n <= len(new_urls) else "") for n in range(1, 6)})
                        _sync_normalized_urls_to_rows(prod_id, new_urls)
                if signature:
                    persist_session_checkpoint(signature)
                st.success(f"Normalized {count} cached image(s) to {ratio}.")
