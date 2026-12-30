"""Clear a finished batch from the screen. Nothing is deleted from Cloudinary or the library."""
from __future__ import annotations

import hashlib

import streamlit as st

from cataloger.checkpoints import clear_checkpoint
from cataloger.core import inbox_sync
from cataloger.workers import worker_manager

_WIDGET_PREFIXES = (
    "catalog_baseline_", "catalog_editor_", "qc_approve_", "price_", "qty_", "note_",
    "lib_", "move_", "crop_", "re_price_", "re_qty_", "confirm_clear_",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clear_batch(signature: str) -> int:
    """Reset the screen for the next batch. Returns how many inbox photos were moved aside."""
    state = st.session_state
    # Move only this batch's inbox photos to _processed, so they do not load again.
    used = {_digest(raw) for raw in (state.get("upload_byte_map") or {}).values()}
    done = [u for u in inbox_sync.load_inbox_uploads(inbox_sync.INBOX_DIR) if _digest(u.data) in used]
    moved = inbox_sync.archive_inbox_uploads(done, inbox_sync.INBOX_DIR)

    # The finished worker still holds its results and would put them straight back.
    worker_manager.default_worker_manager.reset_state()
    mailbox = state.get("completion_mailbox")
    if mailbox is not None:
        mailbox.consume()
    clear_checkpoint(signature)

    for key in ("catalog_rows", "rendered_items", "edited_rows", "inbox_uploads",
                "direct_staged_uploads", "ai_groups_val"):
        state[key] = []
    for key in ("upload_byte_map", "raw_uploads", "group_overrides_by_sig"):
        state[key] = {}
    state["pushed_phone_keys"] = set()
    state["run_state"] = {"status": "idle", "processed": 0, "total": 0, "error": "", "ai_errors": []}
    state["inbox_last_fp"] = ""
    state["ai_groups_key"] = ""
    for key in [k for k in list(state.keys()) if str(k).startswith(_WIDGET_PREFIXES)]:
        del state[key]
    # A new key is the only way to empty a file uploader.
    state["uploader_round"] = state.get("uploader_round", 0) + 1
    return moved


def render_clear_button(signature: str) -> None:
    st.divider()
    sure = st.checkbox("I have downloaded my file", key=f"confirm_clear_{signature or 'default'}")
    if st.button("Clear output and start a new batch", disabled=not sure,
                 key=f"btn_clear_{signature or 'default'}"):
        moved = clear_batch(signature)
        note = "Cleared. Upload your next photos."
        if moved:
            note += f" {moved} finished photo(s) moved to inbox_photos/_processed."
        st.session_state["cleared_note"] = note
        st.rerun()
