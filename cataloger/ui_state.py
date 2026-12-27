from typing import Any
import streamlit as st

from cataloger.checkpoints import (
    clear_checkpoint,
    load_checkpoint,
    persist_session_checkpoint,
)
from cataloger.core.image_pipeline import group_uploads, group_uploads_by_visual_hash, make_thumbnail_bytes
from cataloger.core.inbox_sync import (  # noqa: F401
    INBOX_DIR,
    DiskImageUpload,
    StagedUpload,
    archive_inbox_uploads,
    cache_uploaded_files,
    clear_inbox_uploads,
    file_key,
    get_file_bytes,
    get_local_network_url,
    inbox_fingerprint,
    load_inbox_uploads,
    push_uploads_to_inbox,
    rename_staged_upload,
    rotate_staged_upload,
    sync_direct_uploads,
    sync_inbox_if_changed,
)
from cataloger.core.product_qc import (  # noqa: F401
    reorder_product_images,
    rerun_single_product,
    rotate_product_image,
    split_product_group,
)
from cataloger.gemini_extractor import group_images_with_gemini
from cataloger.workers.worker_manager import (  # noqa: F401
    is_any_worker_alive,
    poll_background_batch,
    request_background_pause,
    request_background_stop,
    start_background_batch,
)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "run_state": "idle",
        "batch_signature": "",
        "active_worker_sig": "",
        "next_index": 0,
        "raw_uploads": {},
        "direct_staged_uploads": [],
        "inbox_uploads": [],
        "inbox_autowatch": False,
        "inbox_watch_interval": 5,
        "inbox_last_fp": "",
        "pushed_phone_keys": set(),
        "catalog_rows": [],
        "edited_rows": [],
        "audit_rows": [],
        "error_rows": [],
        "retry_queue": [],
        "retry_index": 0,
        "rendered_items": [],
        "sheet_url": "",
        "sheet_title": "",
        "ai_groups_key": "",
        "ai_groups_val": [],
        "checkpoint_loaded_sig": "",
        "status_log": [],
        "worker_current_task": "",
        "worker_elapsed_s": 0.0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def build_batch_signature(
    batch_folder: str,
    image_mode: str,
    grouping_mode: str,
    run_gemini: bool,
    do_cloudinary: bool,
    do_export: bool,
    include_batch_prefix: bool,
    group_count: int,
    uploaded_files: list[Any] | None,
) -> str:
    names = ",".join(file_key(f) for f in (uploaded_files or []))
    return (
        f"{batch_folder}|{image_mode}|{grouping_mode}|{run_gemini}|{do_cloudinary}|{do_export}|"
        f"{include_batch_prefix}|{group_count}|{names}"
    )


def persist_checkpoint(signature: str) -> None:
    persist_session_checkpoint(signature)


def reset_run_outputs(signature: str | None = None, delete_disk: bool = False) -> None:
    for key in ("next_index", "retry_index"):
        st.session_state[key] = 0
    for key in ("active_worker_sig", "sheet_url", "sheet_title", "worker_current_task"):
        st.session_state[key] = ""
    for key in (
        "catalog_rows",
        "edited_rows",
        "audit_rows",
        "error_rows",
        "retry_queue",
        "rendered_items",
        "status_log",
    ):
        st.session_state[key] = []
    st.session_state["worker_elapsed_s"] = 0.0
    if delete_disk and signature:
        clear_checkpoint(signature)


def restore_checkpoint_if_available(batch_signature: str, total_groups: int) -> bool:
    if not total_groups or st.session_state["checkpoint_loaded_sig"] == batch_signature:
        return False
    ckpt = load_checkpoint(batch_signature)
    st.session_state["checkpoint_loaded_sig"] = batch_signature
    if not ckpt or not (ckpt.get("catalog_rows") or ckpt.get("next_index", 0) > 0):
        return False
    st.session_state["batch_signature"] = batch_signature
    for k in (
        "next_index",
        "catalog_rows",
        "audit_rows",
        "error_rows",
        "retry_queue",
        "retry_index",
        "rendered_items",
        "sheet_url",
        "sheet_title",
    ):
        if k in ckpt:
            st.session_state[k] = ckpt[k]
    st.session_state["edited_rows"] = []
    saved_state = ckpt.get("run_state", "paused")
    st.session_state["run_state"] = "paused" if saved_state in ("running", "retrying") else saved_state
    return True


def build_groups(files: list[Any] | None, grouping_mode: str, client: Any) -> list[tuple[str, list[Any]]]:
    if not files:
        return []
    raw_map = {file_key(f): get_file_bytes(f) for f in files}
    if grouping_mode.startswith("Filename"):
        return group_uploads(files, prefix_grouping=True)
    if grouping_mode.startswith("Visual"):
        return group_uploads_by_visual_hash(files, raw_map, max_distance=14)
    cache_key = "ai_groups|" + "|".join(f"{f.name}:{len(raw_map[file_key(f)])}" for f in files)
    if st.session_state["ai_groups_key"] != cache_key and client is not None:
        thumbs = [make_thumbnail_bytes(raw_map[file_key(f)]) for f in files]
        names = [f.name for f in files]
        try:
            clusters = group_images_with_gemini(client, thumbs, names)
            st.session_state["ai_groups_key"] = cache_key
            st.session_state["ai_groups_val"] = [
                (f"ai_group_{i + 1}", [files[j] for j in idxs]) for i, idxs in enumerate(clusters)
            ]
        except Exception as exc:
            st.warning(f"AI grouping fell back to visual hash: {exc}")
            return group_uploads_by_visual_hash(files, raw_map, max_distance=14)
    return st.session_state["ai_groups_val"] or group_uploads_by_visual_hash(files, raw_map, max_distance=14)
