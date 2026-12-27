from __future__ import annotations

import io
import re
from typing import Any

from PIL import Image, ImageOps
import streamlit as st


def _item_name(item: Any) -> str:
    return str(getattr(item, "name", None) or item or "").strip()


def _thumb_bytes(item: Any, byte_map: dict[str, bytes]) -> bytes | None:
    name = _item_name(item)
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
    if not raw:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((240, 240))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            return buf.getvalue()
    except Exception:
        return raw


def _sig_key(sig: str) -> str:
    return str(sig or "").strip() or "default"


def _get_overrides(sig: str) -> dict[str, Any]:
    store = dict(st.session_state.get("group_overrides_by_sig") or {})
    key = _sig_key(sig)
    current = dict(store.get(key) or {})
    current.setdefault("split_groups", {})
    current.setdefault("spec_notes", {})
    current.setdefault("reassignments", {})
    return current


def _save_overrides(sig: str, overrides: dict[str, Any]) -> None:
    store = dict(st.session_state.get("group_overrides_by_sig") or {})
    store[_sig_key(sig)] = overrides
    st.session_state["group_overrides_by_sig"] = store


def _split_single_group(group_key: str, items: list[Any]) -> list[tuple[str, list[Any]]]:
    """Turn one multi-photo group into individual single-photo groups."""
    base = re.sub(r"^grp_\d+_", "", group_key).strip() or group_key
    out: list[tuple[str, list[Any]]] = []
    for idx, item in enumerate(items, start=1):
        stem = re.sub(r"\.[^.]+$", "", _item_name(item)) or f"photo_{idx}"
        out.append((f"{base}_split_{idx:02d}_{stem}", [item]))
    return out


def render_group_correction_panel(
    grouped: list[tuple[str, list[Any]]],
    sig: str,
) -> None:
    if not grouped:
        return

    byte_map: dict[str, bytes] = dict(st.session_state.get("upload_byte_map") or {})
    overrides = _get_overrides(sig)
    split_map: dict[str, list[list[str]]] = dict(overrides.get("split_groups") or {})
    spec_notes: dict[str, str] = dict(overrides.get("spec_notes") or {})

    multi_groups = [(k, items) for k, items in grouped if len(items) > 1]

    with st.expander(f"Fix Wrong Pre-Groups ({len(grouped)} groups)", expanded=False):
        top_c1, top_c2, top_c3 = st.columns([2, 2, 2])
        if top_c1.button(
            "Split all multi-photo groups",
            disabled=not multi_groups or bool(st.session_state.get("job_running")),
            key=f"split_all_{_sig_key(sig)}",
        ):
            for gk, items in multi_groups:
                split_map[gk] = [[_item_name(it)] for it in items]
            overrides["split_groups"] = split_map
            st.session_state["group_overrides_by_sig"] = {
                **dict(st.session_state.get("group_overrides_by_sig") or {}),
                _sig_key(sig): overrides,
            }
            st.rerun()

        if top_c2.button(
            "Reset group splits & notes",
            disabled=bool(st.session_state.get("job_running")),
            key=f"reset_ov_{_sig_key(sig)}",
        ):
            overrides["split_groups"] = {}
            overrides["spec_notes"] = {}
            overrides["reassignments"] = {}
            _save_overrides(sig, overrides)
            st.rerun()

        top_c3.caption("Use Split group when two same-brand boxes were merged.")

        for idx, (group_key, items) in enumerate(grouped):
            st.markdown(f"**{idx + 1}. `{group_key}`** ({len(items)} photo(s))")
            cols = st.columns(min(len(items) + 1, 6))
            for p_idx, item in enumerate(items[:5]):
                col = cols[p_idx % len(cols)]
                thumb = _thumb_bytes(item, byte_map)
                if thumb:
                    col.image(thumb, caption=f"img{p_idx + 1}: {_item_name(item)}", use_container_width=True)
                else:
                    col.caption(f"img{p_idx + 1}: {_item_name(item)}")

            action_c1, action_c2 = st.columns([1, 3])
            if len(items) > 1:
                if action_c1.button(
                    "Split group",
                    key=f"split_grp_{_sig_key(sig)}_{idx}_{group_key}",
                    disabled=bool(st.session_state.get("job_running")),
                    help="Separate every photo in this group into its own product row.",
                ):
                    split_map[group_key] = [[_item_name(it)] for it in items]
                    overrides["split_groups"] = split_map
                    _save_overrides(sig, overrides)
                    st.rerun()

            note_val = action_c2.text_input(
                "Operator spec / brand hint (optional)",
                value=str(spec_notes.get(group_key) or ""),
                key=f"note_grp_{_sig_key(sig)}_{idx}_{group_key}",
                disabled=bool(st.session_state.get("job_running")),
                placeholder="e.g. Oraimo 20000mAh 22.5W vs 10000mAh",
            ).strip()
            if note_val != str(spec_notes.get(group_key) or "").strip():
                spec_notes[group_key] = note_val
                overrides["spec_notes"] = spec_notes
                _save_overrides(sig, overrides)

            st.divider()
