from __future__ import annotations

from typing import Any
import streamlit as st


def _resolve_prod_id(entry: dict[str, Any], index: int) -> str:
    for key in ("prod_id", "id", "sku", "name"):
        val = entry.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return f"item_{index}"


def _resolve_images(entry: dict[str, Any]) -> list[str]:
    imgs: list[str] = []
    raw_imgs = entry.get("images") or entry.get("image_urls")
    if isinstance(raw_imgs, list):
        imgs.extend(str(u).strip() for u in raw_imgs if str(u or "").strip())
    for i in range(1, 6):
        val = entry.get(f"image{i}")
        if val and str(val).strip():
            url = str(val).strip()
            if url not in imgs:
                imgs.append(url)
    return imgs


def render_rendered_items(
    currency: str,
    signature: str,
    settings: dict[str, Any],
    busy: bool,
) -> None:
    items = list(st.session_state.get("rendered_items") or [])
    if not items:
        return

    st.subheader("Rendered QC Preview")
    sig_tag = (signature or "default").strip() or "default"

    for idx, raw_entry in enumerate(items, start=1):
        if not isinstance(raw_entry, dict):
            continue
        entry = dict(raw_entry)
        prod_id = _resolve_prod_id(entry, idx)
        entry.setdefault("prod_id", prod_id)

        name = str(entry.get("name") or prod_id)
        price = entry.get("price", "")
        tag = str(entry.get("tag") or "")
        imgs = _resolve_images(entry)

        with st.expander(f"{idx}. {name} ({prod_id})", expanded=False):
            meta_cols = st.columns(3)
            meta_cols[0].write(f"**ID:** `{prod_id}`")
            meta_cols[1].write(f"**Price:** {currency}{price}" if price != "" else "**Price:** —")
            meta_cols[2].write(f"**Tag:** {tag or '—'}")

            if entry.get("description"):
                st.write(str(entry["description"]))
            if entry.get("specs"):
                st.caption(f"Specs: {entry['specs']}")

            if imgs:
                img_cols = st.columns(min(len(imgs), 5))
                for col, url in zip(img_cols, imgs[:5]):
                    try:
                        col.image(url, use_container_width=True)
                    except Exception:
                        col.caption(url)

            if not busy:
                approve_key = f"qc_approve_{sig_tag}_{prod_id}_{idx}"
                if st.checkbox("Approved for export", value=bool(entry.get("approved", True)), key=approve_key):
                    entry["approved"] = True
                else:
                    entry["approved"] = False
                items[idx - 1] = entry

    st.session_state["rendered_items"] = items
    _ = settings
