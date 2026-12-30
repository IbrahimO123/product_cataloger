from typing import Any
import streamlit as st

from cataloger.core.inbox_sync import (
    INBOX_DIR,
    archive_inbox_uploads,
    cache_uploaded_files,
    clear_inbox_uploads,
    get_file_bytes,
    load_inbox_uploads,
    push_uploads_to_inbox,
    rename_staged_upload,
    rotate_staged_upload,
    sync_direct_uploads,
    sync_inbox_if_changed,
)
from cataloger.workers.worker_manager import is_any_worker_alive


def _render_staging_gallery(title: str, files: list[Any], prefix: str, is_inbox: bool, disabled: bool) -> None:
    if not files:
        return
    with st.expander(f"{title} ({len(files)} photos — view, rotate, rename before batch)", expanded=True):
        shown = files[:24]
        cols = st.columns(min(len(shown), 3))
        for idx, upload in enumerate(shown):
            with cols[idx % len(cols)]:
                st.image(get_file_bytes(upload), caption=upload.name, width=160)
                new_name = st.text_input(
                    "Filename",
                    value=upload.name,
                    key=f"{prefix}_name_{idx}_{upload.name}",
                    disabled=disabled,
                    label_visibility="collapsed",
                )
                a_ren, r_ccw, r_cw = st.columns(3)
                if a_ren.button("Rename", key=f"{prefix}_ren_{idx}", disabled=disabled):
                    rename_staged_upload(upload, new_name, is_inbox=is_inbox)
                    st.rerun()
                if r_ccw.button("↺ 90°", key=f"{prefix}_rot_ccw_{idx}", disabled=disabled):
                    rotate_staged_upload(upload, 270, is_inbox=is_inbox)
                    st.rerun()
                if r_cw.button("↻ 90°", key=f"{prefix}_rot_cw_{idx}", disabled=disabled):
                    rotate_staged_upload(upload, 90, is_inbox=is_inbox)
                    st.rerun()
        if len(files) > 24:
            st.caption(f"Showing first 24 of {len(files)} files.")


def _render_inbox_controls(watch_enabled: bool, disabled: bool) -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    c_path, c_scan, c_arch, c_del = st.columns([2, 1, 1, 1])
    c_path.caption(f"Folder: `{INBOX_DIR.resolve()}`")
    if c_scan.button("Scan inbox_photos/", disabled=disabled):
        loaded = load_inbox_uploads(INBOX_DIR)
        st.session_state["inbox_uploads"] = loaded
        st.session_state["inbox_last_fp"] = ""
        cache_uploaded_files(loaded)
        st.rerun()
    if c_arch.button("Archive Loaded", disabled=disabled or not st.session_state["inbox_uploads"]):
        moved = archive_inbox_uploads(st.session_state["inbox_uploads"], INBOX_DIR)
        st.session_state["inbox_uploads"] = []
        st.session_state["inbox_last_fp"] = ""
        st.success(f"Moved {moved} file(s) to `{INBOX_DIR}/_processed`.")
        st.rerun()
    if c_del.button("Delete Inbox", disabled=disabled):
        deleted = clear_inbox_uploads(INBOX_DIR, include_processed=False)
        st.success(f"Deleted {deleted} file(s) from `{INBOX_DIR}/`.")
        st.rerun()

    w1, w2 = st.columns([1, 2])
    autowatch = w1.checkbox("Auto-watch inbox_photos/", value=watch_enabled, key="inbox_autowatch_toggle")
    interval_s = w2.slider(
        "Check every (seconds)",
        2,
        30,
        int(st.session_state.get("inbox_watch_interval", 5)),
        disabled=not autowatch,
        key="inbox_watch_interval_slider",
    )
    st.session_state["inbox_autowatch"] = autowatch
    st.session_state["inbox_watch_interval"] = int(interval_s)
    if autowatch and sync_inbox_if_changed(INBOX_DIR):
        st.rerun()


def render_photo_sources() -> tuple[list[Any], bool]:
    is_busy = is_any_worker_alive(st.session_state.get("batch_signature"))
    source_mode = st.radio(
        "Photo input source",
        [
            "Direct Upload (Phone -> Laptop inbox_photos/)",
            "Synced Folder (inbox_photos/ via LocalSend / Drive)",
            "Both (Merge Upload + inbox_photos/)",
        ],
        horizontal=True,
    )
    staged: list[Any] = []
    if source_mode.startswith("Direct") or source_mode.startswith("Both"):
        raw = (
            st.file_uploader(
                "Select up to 5 images per product",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=f"direct_photo_uploader_{st.session_state.get('uploader_round', 0)}",
            )
            or []
        )
        staged = sync_direct_uploads(raw)
        if staged:
            _render_staging_gallery("Laptop Upload Staging", staged, "direct", is_inbox=False, disabled=is_busy)
            auto_push = st.checkbox("Send selected photos to laptop automatically", value=True, key="auto_push_phone_photos")
            if auto_push or st.button("Send Selected to Laptop Now", disabled=is_busy):
                saved = push_uploads_to_inbox(staged, INBOX_DIR)
                if saved:
                    st.success(f"Sent {len(saved)} new photo(s) to laptop.")
                else:
                    st.caption("Already synced.")

    uses_inbox = source_mode.startswith("Synced") or source_mode.startswith("Both")
    if uses_inbox:
        _render_inbox_controls(bool(st.session_state.get("inbox_autowatch", False)), is_busy)
    inbox_files = list(st.session_state["inbox_uploads"]) if uses_inbox else []
    if uses_inbox:
        _render_staging_gallery("Laptop Inbox Gallery", inbox_files, "inbox", is_inbox=True, disabled=is_busy)

    if source_mode.startswith("Direct"):
        combined = staged
    else:
        seen = {f"{f.name}:{f.size}" for f in staged}
        combined = [*staged, *[f for f in inbox_files if f"{f.name}:{f.size}" not in seen]]
    cache_uploaded_files(combined)
    return combined, uses_inbox and bool(st.session_state.get("inbox_autowatch", False))
