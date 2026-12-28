"""Review screen: check each product's photos, order and price before the batch."""
from __future__ import annotations

import hashlib
import io
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from cataloger.core.group_overrides import make_front, move_photo
from cataloger.core.photo_quality import photo_problems
from cataloger.core.product_library import load_library
from cataloger.core.studio_image import manual_box_shot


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


@st.cache_data(show_spinner=False, max_entries=500)
def _problems(raw: bytes) -> list[str]:
    return photo_problems(raw)


def _crop_editor(name: str, raw: bytes, saved: dict[str, Any] | None, key: str, busy: bool) -> dict[str, Any] | None:
    """Sliders for the 4 box corners with a live result. Returns the new crop, or None for automatic."""
    start = (saved or {}).get("corners") or [[15, 15], [85, 15], [85, 85], [15, 85]]
    corners = []
    for i, label in enumerate(("Top-left", "Top-right", "Bottom-right", "Bottom-left")):
        a, b = st.columns(2)
        x = a.slider(f"{label}: across %", 0.0, 100.0, float(start[i][0]), 0.5, key=f"{key}_x{i}", disabled=busy)
        y = b.slider(f"{label}: down %", 0.0, 100.0, float(start[i][1]), 0.5, key=f"{key}_y{i}", disabled=busy)
        corners.append([x, y])
    turns = [0, 90, 180, 270]
    turn = st.selectbox("Turn clockwise", turns, index=turns.index((saved or {}).get("turn", 0)),
                        key=f"{key}_turn", disabled=busy)
    crop = {"corners": corners, "turn": turn}
    try:
        with Image.open(io.BytesIO(raw)) as img:
            guide = ImageOps.exif_transpose(img).convert("RGB")
        guide.thumbnail((900, 900))
        points = [(x * guide.width / 100, y * guide.height / 100) for x, y in corners]
        ImageDraw.Draw(guide).line([*points, points[0]], fill=(0, 255, 0), width=4)
        left, right = st.columns(2)
        left.image(guide, caption=f"Put the green lines on the box edges: {name}", use_container_width=True)
        right.image(manual_box_shot(raw, crop), caption="Result", use_container_width=True)
    except Exception:
        st.warning("These corners cross over. Keep them in their named positions.")
        return saved
    if not saved and corners == start and turn == 0:
        return None  # untouched sliders must not replace the automatic crop
    return crop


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
    crops = dict(ov.get("crops") or {})
    saved_as = dict(ov.get("library") or {})  # photo name -> library key
    library = load_library()
    byte_map = st.session_state.get("upload_byte_map") or {}
    busy = bool(st.session_state.get("job_running"))
    layout = [[_name(i) for i in items] for _k, items in grouped]

    def save(**changes: Any) -> None:
        ov.update(changes)
        store[sig_key] = ov
        st.session_state["group_overrides_by_sig"] = store

    def rearrange(new_layout: list[list[str]], moved: str = "") -> None:
        # A moved photo must not carry its old product's price or note with it.
        for values in (prices, stock, notes, saved_as):
            values.pop(moved, None)
        save(layout=new_layout, prices=prices, stock=stock, spec_notes=notes, library=saved_as)
        st.rerun()

    missing = sum(1 for names in layout if not any(prices.get(n) for n in names))
    flagged = sum(1 for names in layout for n in names if byte_map.get(n) and _problems(byte_map[n]))
    title = f"Review products ({len(layout)}; {missing} without a price"
    title += f"; {flagged} photo(s) to check)" if flagged else ")"
    with st.expander(title, expanded=True):
        if st.button("Undo all photo changes", disabled=busy or not ov.get("layout"), key=f"undo_{sig_key}"):
            save(layout=[], split_groups={}, reassignments={})
            st.rerun()

        for g, (_key, items) in enumerate(grouped):
            names = layout[g]
            uid = hashlib.sha1("|".join([sig_key, *names]).encode()).hexdigest()[:10]
            st.markdown(f"**Product {g + 1}**")
            cols = st.columns(max(3, min(len(items), 5)))
            editing: list[tuple[str, bytes, str]] = []
            for p, item in enumerate(items):
                name = names[p]
                with cols[p % len(cols)]:
                    thumb = _thumb(byte_map.get(name))
                    if thumb:
                        st.image(thumb, use_container_width=True)
                    st.caption(("FRONT: " if p == 0 else "") + name)
                    for problem in _problems(byte_map[name]) if byte_map.get(name) else []:
                        st.warning(problem)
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
                    raw = byte_map.get(name)
                    if raw and st.checkbox("Set crop", value=name in crops, key=f"crop_on_{uid}_{p}", disabled=busy):
                        editing.append((name, raw, f"crop_{uid}_{p}"))
                    elif name in crops:
                        crops.pop(name)
                        save(crops=crops)


            for name, raw, key in editing:  # full width, below the thumbnails
                crop = _crop_editor(name, raw, crops.get(name), key, busy)
                if crop and crop != crops.get(name):
                    crops[name] = crop
                    save(crops=crops)

            if library:
                old_key = next((saved_as[n] for n in names if saved_as.get(n) in library), "")
                options = ["", *sorted(library, key=lambda k: str(library[k].get("name", "")).lower())]
                choice = st.selectbox(
                    "Restock of a saved product? Its details are reused, no new extraction.",
                    options, index=options.index(old_key), key=f"lib_{uid}", disabled=busy,
                    format_func=lambda k: f"{library[k].get('name')} ({library[k].get('variants') or 'Standard'})"
                    if k else "No, read it from the photos",
                )
                if choice != old_key:
                    for n in names:
                        saved_as[n] = choice
                    if choice and not any(prices.get(n) for n in names):
                        try:
                            last = float(library[choice].get("price") or 0)
                        except (TypeError, ValueError):
                            last = 0.0
                        prices.update(dict.fromkeys(names, last))
                        st.session_state.pop(f"price_{uid}", None)
                    save(library=saved_as, prices=prices)
                    st.rerun()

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
