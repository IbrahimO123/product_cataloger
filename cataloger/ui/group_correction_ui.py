"""Review screen: check each product's photos, order and price before the batch."""
from __future__ import annotations

import hashlib
import io
from typing import Any

import streamlit as st
from PIL import Image, ImageOps

from cataloger.core.group_overrides import make_front, move_photo


def _name(item: Any) -> str:
    return str(getattr(item, "name", None) or item or "").strip()


def _thumb(raw: bytes | None) -> bytes | None:
    if not raw:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((360, 360))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            return buf.getvalue()
    except Exception:
        return None


def render_group_correction_panel(grouped: list[tuple[str, list[Any]]], sig: str) -> None:
    """Expects groups with overrides already applied; saves changes and reruns."""
    if not grouped:
        return
    sig_key = str(sig or "").strip() or "default"
    store = dict(st.session_state.get("group_overrides_by_sig") or {})
    ov = dict(store.get(sig_key) or {})
    prices = dict(ov.get("prices") or {})
    stock = dict(ov.get("stock") or {})
    notes = dict(ov.get("spec_notes") or {})
    byte_map = st.session_state.get("upload_byte_map") or {}
    busy = bool(st.session_state.get("job_running"))
    layout = [[_name(i) for i in items] for _k, items in grouped]

    def save(**changes: Any) -> None:
        ov.update(changes)
        store[sig_key] = ov
        st.session_state["group_overrides_by_sig"] = store

    def rearrange(new_layout: list[list[str]], moved: str = "") -> None:
        # A moved photo must not carry its old product's price or note with it.
        for values in (prices, stock, notes):
            values.pop(moved, None)
        save(layout=new_layout, prices=prices, stock=stock, spec_notes=notes)
        st.rerun()

    missing = sum(1 for names in layout if not any(prices.get(n) for n in names))
    with st.expander(f"Review products ({len(layout)}; {missing} without a price)", expanded=True):
        if st.button("Undo all photo changes", disabled=busy or not ov.get("layout"), key=f"undo_{sig_key}"):
            save(layout=[], split_groups={}, reassignments={})
            st.rerun()

        for g, (_key, items) in enumerate(grouped):
            names = layout[g]
            uid = hashlib.sha1("|".join([sig_key, *names]).encode()).hexdigest()[:10]
            st.markdown(f"**Product {g + 1}**")
            cols = st.columns(max(3, min(len(items), 5)))
            for p, item in enumerate(items):
                name = names[p]
                with cols[p % len(cols)]:
                    thumb = _thumb(byte_map.get(name))
                    if thumb:
                        st.image(thumb, use_container_width=True)
                    st.caption(("FRONT: " if p == 0 else "") + name)
                    if p and st.button("Make front", key=f"front_{uid}_{p}", disabled=busy):
                        rearrange(make_front(layout, name))
                    others = [i for i in range(len(layout)) if i != g]
                    options = ["Keep here", *[f"Product {i + 1}" for i in others]]
                    if len(items) > 1:
                        options.append("New product")
                    choice = st.selectbox("Move photo to", options, key=f"move_{uid}_{p}", disabled=busy)
                    if choice != "Keep here":
                        target = None if choice == "New product" else int(choice.split()[-1]) - 1
                        rearrange(move_photo(layout, name, target), name)

            c1, c2, c3 = st.columns([1, 1, 2])
            old_price = next((prices[n] for n in names if prices.get(n)), 0.0)
            old_stock = next((stock[n] for n in names if stock.get(n)), 1)
            old_note = next((notes[n] for n in names if notes.get(n)), "")
            price = c1.number_input("Selling price", min_value=0.0, step=500.0, value=float(old_price),
                                    key=f"price_{uid}", disabled=busy)
            qty = c2.number_input("Stock", min_value=1, step=1, value=int(old_stock),
                                  key=f"qty_{uid}", disabled=busy)
            note = c3.text_input("Spec / brand hint (optional)", value=old_note,
                                 key=f"note_{uid}", disabled=busy).strip()
            if (price, qty, note) != (old_price, old_stock, old_note):
                prices.update(dict.fromkeys(names, price))
                stock.update(dict.fromkeys(names, int(qty)))
                notes.update(dict.fromkeys(names, note))
                save(prices=prices, stock=stock, spec_notes=notes)
            st.divider()
