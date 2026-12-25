from datetime import datetime
import io
import json
from typing import Any
import pandas as pd
import streamlit as st

from cataloger.captions import format_all_whatsapp_captions, format_whatsapp_caption
from cataloger.config import SHEET_HEADERS
from cataloger.image_pipeline import build_images_zip
from cataloger.sheets_exporter import build_excel_bytes, create_new_google_sheet, find_duplicate_skus
from cataloger.ui_state import (
    INBOX_DIR,
    archive_inbox_uploads,
    cache_uploaded_files,
    clear_inbox_uploads,
    get_file_bytes,
    get_local_network_url,
    is_any_worker_alive,
    load_inbox_uploads,
    persist_checkpoint,
    push_uploads_to_inbox,
    reorder_product_images,
    request_background_pause,
    request_background_stop,
    rerun_single_product,
    reset_run_outputs,
    rotate_inbox_upload,
    rotate_product_image,
    split_product_group,
    start_background_batch,
    sync_inbox_if_changed,
)
from cataloger.video_compressor import compress_for_whatsapp, is_ffmpeg_available


def _make_qr_png(url: str) -> bytes | None:
    try:
        import qrcode  # optional dependency

        img = qrcode.make(url)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def render_sidebar() -> str:
    with st.sidebar:
        st.header("Phone Direct Link")
        phone_url = get_local_network_url(port=8501)
        st.caption("Same Wi-Fi / hotspot:")
        st.code(phone_url, language="text")
        qr_bytes = _make_qr_png(phone_url)
        if qr_bytes:
            st.image(qr_bytes, caption="Scan on phone", width=160)
        else:
            st.caption("Tip: `pip install qrcode[pil]` for a scannable QR code.")

        st.divider()
        st.header("WhatsApp Video Compressor")
        if not is_ffmpeg_available():
            st.caption("Install `ffmpeg` to enable video compression.")
        else:
            wa_file = st.file_uploader(
                "Video to compress",
                type=["mp4", "mov", "mkv", "webm", "avi"],
                key="wa_video_uploader",
            )
            wa_target_mb = st.slider("Target size (MB)", min_value=5, max_value=64, value=15)
            wa_max_res = st.selectbox("Max resolution", options=[720, 1080], index=1)

            if wa_file and st.button("Compress for WhatsApp", use_container_width=True):
                with st.spinner("Compressing (2-pass H.264)..."):
                    try:
                        raw_bytes = wa_file.getvalue()
                        out_bytes, out_name = compress_for_whatsapp(
                            raw_bytes,
                            filename=wa_file.name,
                            target_mb=float(wa_target_mb),
                            max_height=int(wa_max_res),
                        )
                        orig_mb = len(raw_bytes) / (1024 * 1024)
                        new_mb = len(out_bytes) / (1024 * 1024)
                        st.success(f"{orig_mb:.1f} MB → {new_mb:.1f} MB")
                        st.download_button(
                            "Download WhatsApp MP4",
                            data=out_bytes,
                            file_name=out_name,
                            mime="video/mp4",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        st.error(f"Compression failed: {exc}")

        st.divider()
        return st.text_input("Caption Currency Symbol", value="₦")


def _render_inbox_gallery(inbox_files: list[Any], disabled: bool) -> None:
    if not inbox_files:
        return
    with st.expander(f"Laptop Inbox Gallery ({len(inbox_files)} photos ready — rotate before batch)", expanded=True):
        shown = inbox_files[:24]
        cols = st.columns(min(len(shown), 4))
        for idx, upload in enumerate(shown):
            with cols[idx % len(cols)]:
                st.image(get_file_bytes(upload), caption=upload.name, width=140)
                r1, r2 = st.columns(2)
                if r1.button("↺ 90°", key=f"inbox_rot_ccw_{idx}", disabled=disabled):
                    rotate_inbox_upload(upload, 270)
                    st.rerun()
                if r2.button("↻ 90°", key=f"inbox_rot_cw_{idx}", disabled=disabled):
                    rotate_inbox_upload(upload, 90)
                    st.rerun()
        if len(inbox_files) > 24:
            st.caption(f"Showing first 24 of {len(inbox_files)} files.")


def _render_inbox_controls(watch_enabled: bool, disabled: bool) -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    col_a, col_b, col_c, col_d = st.columns([2, 1, 1, 1])
    col_a.caption(f"Folder: `{INBOX_DIR.resolve()}`")
    if col_b.button("Scan inbox_photos/", disabled=disabled):
        loaded = load_inbox_uploads(INBOX_DIR)
        st.session_state["inbox_uploads"] = loaded
        st.session_state["inbox_last_fp"] = ""
        cache_uploaded_files(loaded)
        st.rerun()
    if col_c.button("Archive Loaded", disabled=disabled or not st.session_state["inbox_uploads"]):
        moved = archive_inbox_uploads(st.session_state["inbox_uploads"], INBOX_DIR)
        st.session_state["inbox_uploads"] = []
        st.session_state["inbox_last_fp"] = ""
        st.success(f"Moved {moved} file(s) to `{INBOX_DIR}/_processed`.")
        st.rerun()
    if col_d.button("Delete Inbox", disabled=disabled):
        deleted = clear_inbox_uploads(INBOX_DIR, include_processed=False)
        st.success(f"Deleted {deleted} file(s) from `{INBOX_DIR}/`.")
        st.rerun()

    w1, w2 = st.columns([1, 2])
    autowatch = w1.checkbox("Auto-watch inbox_photos/", value=watch_enabled, key="inbox_autowatch_toggle")
    interval_s = w2.slider(
        "Check every (seconds)",
        min_value=2,
        max_value=30,
        value=int(st.session_state.get("inbox_watch_interval", 5)),
        disabled=not autowatch,
        key="inbox_watch_interval_slider",
    )
    st.session_state["inbox_autowatch"] = autowatch
    st.session_state["inbox_watch_interval"] = int(interval_s)

    if autowatch and sync_inbox_if_changed(INBOX_DIR):
        st.rerun()


def render_photo_sources() -> tuple[list[Any], bool]:
    """Support direct phone/PC upload (pushed to inbox_photos/), folder sync, or both."""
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

    uploaded_files: list[Any] = []
    if source_mode.startswith("Direct") or source_mode.startswith("Both"):
        uploaded_files = (
            st.file_uploader(
                "Select up to 5 images per product (from phone gallery or PC)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="direct_photo_uploader",
            )
            or []
        )
        if uploaded_files:
            cache_uploaded_files(uploaded_files)
            auto_push = st.checkbox(
                "Send selected photos to laptop automatically",
                value=True,
                key="auto_push_phone_photos",
            )
            manual_push = st.button("Send Selected to Laptop Now")
            if auto_push or manual_push:
                saved = push_uploads_to_inbox(uploaded_files, INBOX_DIR)
                if saved:
                    st.success(f"Sent {len(saved)} new photo(s) to laptop (`inbox_photos/phone_uploads`).")
                else:
                    st.caption("Selected photos are already synced to the laptop.")

    uses_inbox = source_mode.startswith("Synced") or source_mode.startswith("Both")
    if uses_inbox:
        _render_inbox_controls(
            watch_enabled=bool(st.session_state.get("inbox_autowatch", False)),
            disabled=is_busy,
        )

    inbox_files = list(st.session_state["inbox_uploads"]) if uses_inbox else []
    if uses_inbox:
        _render_inbox_gallery(inbox_files, disabled=is_busy)

    if source_mode.startswith("Direct"):
        combined = uploaded_files
    else:
        seen = {f"{f.name}:{f.size}" for f in uploaded_files}
        combined = [*uploaded_files, *[f for f in inbox_files if f"{f.name}:{f.size}" not in seen]]

    cache_uploaded_files(combined)
    should_watch_inbox = uses_inbox and bool(st.session_state.get("inbox_autowatch", False))
    return combined, should_watch_inbox


def render_group_preview(grouped: list[tuple[str, list[Any]]]) -> None:
    if not grouped:
        return
    with st.expander(f"Preview detected product groups ({len(grouped)} products)", expanded=False):
        for g_idx, (g_key, g_files) in enumerate(grouped, start=1):
            slots = ", ".join(f"`image{n}={f.name}`" for n, f in enumerate(g_files[:5], start=1))
            st.write(f"**PRD-{g_idx:04d}** ({g_key}): {slots}")


def render_controls(
    grouped: list[tuple[str, list[Any]]],
    batch_signature: str,
    worker_config: dict[str, Any],
) -> None:
    worker_alive = is_any_worker_alive(batch_signature)
    has_failed_items = bool(st.session_state["retry_queue"])
    run_state = st.session_state["run_state"]

    b1, b2, b3, b4, b5, b6 = st.columns(6)
    start_clicked = b1.button("Start Batch", type="primary", disabled=not grouped or worker_alive)
    pause_clicked = b2.button("Pause", disabled=not worker_alive)
    resume_clicked = b3.button("Resume", disabled=worker_alive or run_state not in ("paused", "stopped"))
    stop_clicked = b4.button("Stop Batch", disabled=not worker_alive and run_state != "paused")
    retry_failed_clicked = b5.button(
        f"Retry Failed ({len(st.session_state['error_rows'])})",
        disabled=not has_failed_items or worker_alive,
    )
    reset_clicked = b6.button("Reset", disabled=worker_alive)

    if start_clicked:
        st.session_state["batch_signature"] = batch_signature
        reset_run_outputs(signature=batch_signature, delete_disk=True)
        st.session_state["run_state"] = "running"
        persist_checkpoint(batch_signature)
        start_background_batch(batch_signature, grouped, worker_config, mode="running")
        st.rerun()
    if pause_clicked:
        request_background_pause(batch_signature)
        st.session_state["run_state"] = "paused"
        st.rerun()
    if resume_clicked:
        target = (
            "retrying"
            if st.session_state["retry_index"] < len(st.session_state["retry_queue"])
            else "running"
        )
        st.session_state["run_state"] = target
        persist_checkpoint(batch_signature)
        start_background_batch(batch_signature, grouped, worker_config, mode=target)
        st.rerun()
    if stop_clicked:
        request_background_stop(batch_signature)
        st.session_state["run_state"] = "stopped"
        st.rerun()
    if retry_failed_clicked:
        st.session_state["retry_index"] = 0
        st.session_state["sheet_url"] = ""
        st.session_state["sheet_title"] = ""
        st.session_state["run_state"] = "retrying"
        persist_checkpoint(batch_signature)
        start_background_batch(batch_signature, grouped, worker_config, mode="retrying")
        st.rerun()
    if reset_clicked:
        request_background_stop(batch_signature)
        st.session_state["run_state"] = "idle"
        reset_run_outputs(signature=batch_signature, delete_disk=True)
        st.rerun()


def render_status_banner(total_groups: int) -> None:
    state = st.session_state["run_state"]
    done_count = st.session_state["next_index"]
    current_task = st.session_state.get("worker_current_task", "")
    elapsed_s = float(st.session_state.get("worker_elapsed_s", 0.0))
    if state == "running":
        detail = f" — {current_task}" if current_task else ""
        st.info(f"Background worker running: {done_count}/{total_groups} products completed ({elapsed_s:.0f}s){detail}.")
    elif state == "retrying":
        detail = f" — {current_task}" if current_task else ""
        st.info(f"Background retry worker running ({len(st.session_state['retry_queue'])} failed remaining, {elapsed_s:.0f}s){detail}.")
    elif state == "paused":
        st.warning(
            f"Paused at {done_count}/{total_groups} products. Click **Resume** to continue or **Stop Batch** to finish with what you have."
        )
    elif state == "stopped":
        st.warning(f"Stopped at {done_count}/{total_groups} products. Partial results below are preserved.")
    elif state == "done":
        failed_count = len(st.session_state["error_rows"])
        suffix = f" ({failed_count} failed)." if failed_count else "."
        st.success(f"Completed {len(st.session_state['catalog_rows'])}/{total_groups} products{suffix}")


def _render_cloudinary_slot_editor(
    prod_id: str,
    urls: list[str],
    has_cached_images: bool,
    batch_signature: str,
    worker_config: dict[str, Any],
    disabled: bool,
) -> None:
    if not urls:
        st.caption("No Cloudinary URLs yet for this product.")
        return

    st.markdown("**Cloudinary URL Preview, Rotation & Slot Ordering (`image1`–`image5`)**")
    cols = st.columns(min(len(urls), 5))
    for idx, url in enumerate(urls[:5]):
        with cols[idx]:
            st.image(url, caption=f"image{idx + 1}", width=130)
            st.caption(url)
            r_ccw, r_cw = st.columns(2)
            if r_ccw.button("↺", key=f"rot_ccw_{prod_id}_{idx}", disabled=disabled or not has_cached_images):
                try:
                    rotate_product_image(prod_id, idx, 270, worker_config, batch_signature)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rotate failed: {exc}")
            if r_cw.button("↻", key=f"rot_cw_{prod_id}_{idx}", disabled=disabled or not has_cached_images):
                try:
                    rotate_product_image(prod_id, idx, 90, worker_config, batch_signature)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rotate failed: {exc}")

            c_left, c_right = st.columns(2)
            if c_left.button("◀", key=f"left_{prod_id}_{idx}", disabled=disabled or idx == 0):
                reordered = list(urls)
                reordered[idx - 1], reordered[idx] = reordered[idx], reordered[idx - 1]
                reorder_product_images(prod_id, reordered, batch_signature)
                st.rerun()
            if c_right.button("▶", key=f"right_{prod_id}_{idx}", disabled=disabled or idx >= len(urls) - 1):
                reordered = list(urls)
                reordered[idx + 1], reordered[idx] = reordered[idx], reordered[idx + 1]
                reorder_product_images(prod_id, reordered, batch_signature)
                st.rerun()

    if len(urls) >= 2:
        split_selected = st.multiselect(
            "Select photos that belong to a DIFFERENT product (to split out)",
            options=urls,
            format_func=lambda u: f"image{urls.index(u) + 1}: {u.split('/')[-1]}",
            key=f"split_select_{prod_id}",
            disabled=disabled,
        )
        act1, act2 = st.columns(2)
        if act1.button("Split Selected & Re-run Both", key=f"split_btn_{prod_id}", disabled=disabled or not split_selected):
            try:
                new_id = split_product_group(prod_id, split_selected, worker_config, batch_signature)
                st.success(f"Split into `{new_id}` and re-extracted both `{prod_id}` and `{new_id}`.")
                st.rerun()
            except Exception as exc:
                st.error(f"Split failed: {exc}")
        if act2.button("Re-run Only This Product", key=f"rerun_btn_{prod_id}", disabled=disabled):
            try:
                rerun_single_product(prod_id, worker_config, batch_signature, use_existing_urls_only=False)
                st.success(f"Re-processed `{prod_id}`.")
                st.rerun()
            except Exception as exc:
                st.error(f"Re-run failed: {exc}")


def render_items_and_exports(
    settings: Any,
    batch_signature: str,
    currency_symbol: str,
    do_export: bool,
    worker_config: dict[str, Any] | None = None,
) -> None:
    state = st.session_state["run_state"]
    is_active_loop = state in ("running", "retrying") or is_any_worker_alive(batch_signature)
    cfg = worker_config or {}

    for entry in sorted(st.session_state["rendered_items"], key=lambda x: x.get("prod_id", "")):
        prod_id = entry["prod_id"]
        row = entry.get("row", {})
        urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
        urls = [u for u in urls if u] or list(entry.get("urls") or [])
        has_cached_images = bool(entry.get("images"))

        with st.expander(entry["title"]):
            st.caption(f"Cloudinary folder: `{entry['folder']}`")
            _render_cloudinary_slot_editor(
                prod_id=prod_id,
                urls=urls,
                has_cached_images=has_cached_images,
                batch_signature=batch_signature,
                worker_config=cfg,
                disabled=is_active_loop,
            )
            if urls:
                st.code("\n".join(urls), language="text")
            st.markdown("**WhatsApp Caption**")
            st.code(format_whatsapp_caption(row, currency_symbol=currency_symbol), language="text")
            st.json(row)

    if st.session_state["rendered_items"]:
        zip_items = [
            (f"{entry['row'].get('id', entry['prod_id'])}_{entry['row'].get('name', '')}", entry["images"])
            for entry in st.session_state["rendered_items"]
            if entry.get("images")
        ]
        if zip_items:
            zip_bytes = build_images_zip(zip_items)
            st.download_button(
                "Download All Cleared Images (.zip)",
                data=zip_bytes,
                file_name=f"cleared_images_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                mime="application/zip",
            )

    catalog_rows = sorted(st.session_state["catalog_rows"], key=lambda r: r.get("id", ""))
    audit_rows = sorted(st.session_state["audit_rows"], key=lambda r: r.get("id", ""))
    error_rows = sorted(st.session_state["error_rows"], key=lambda r: r.get("id", ""))

    if catalog_rows:
        st.subheader("Editable Catalog Table (Before Export)")
        display_cols = list(dict.fromkeys(["sku", *SHEET_HEADERS]))
        base_df = pd.DataFrame(catalog_rows)
        for col in display_cols:
            if col not in base_df.columns:
                base_df[col] = ""
        edited_df = st.data_editor(
            base_df[display_cols],
            use_container_width=True,
            num_rows="dynamic",
            key="catalog_editor_df",
        )
        export_rows = edited_df.to_dict(orient="records")

        duplicate_skus = find_duplicate_skus(export_rows)
        if duplicate_skus:
            dupe_summary = ", ".join(f"`{k}` (x{v})" for k, v in duplicate_skus.items())
            st.warning(f"Duplicate SKUs detected: {dupe_summary}. Review variants/colors before exporting.")

        all_urls = [
            str(row.get(f"image{n}") or "").strip()
            for row in export_rows
            for n in range(1, 6)
            if str(row.get(f"image{n}") or "").strip()
        ]
        if all_urls:
            st.subheader("Cloudinary URLs")
            st.code("\n".join(all_urls), language="text")

        with st.expander("All WhatsApp Product Captions (Copy Ready)", expanded=False):
            st.code(format_all_whatsapp_captions(export_rows, currency_symbol=currency_symbol), language="text")

        export_name = st.session_state["sheet_title"] or f"Catalog_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "Download Excel (.xlsx)",
            data=build_excel_bytes(export_rows),
            file_name=f"{export_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        d2.download_button(
            "Download CSV (.csv)",
            data=edited_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{export_name}.csv",
            mime="text/csv",
        )
        d3.download_button(
            "Download JSON (.json)",
            data=json.dumps(export_rows, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"{export_name}.json",
            mime="application/json",
        )

        if do_export:
            block_on_dupe = st.checkbox("Block Google Sheet export if duplicate SKUs exist", value=False)
            export_clicked = st.button(
                "Export Edited Catalog to Google Sheet",
                type="primary",
                disabled=is_active_loop,
            )
            if (
                export_clicked or (state in ("done", "stopped") and not st.session_state["sheet_url"])
            ) and not is_active_loop:
                sheet_title = f"Catalog_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
                try:
                    sheet_url = create_new_google_sheet(
                        catalog_rows=export_rows,
                        sheet_title=sheet_title,
                        service_account_file=settings.google_service_account_file,
                        share_with_email=settings.share_with_email,
                        fail_on_duplicate_sku=block_on_dupe,
                    )
                    st.session_state["sheet_title"] = sheet_title
                    st.session_state["sheet_url"] = sheet_url
                    persist_checkpoint(batch_signature)
                except Exception as exc:
                    st.error(f"Could not create Google Sheet: {type(exc).__name__}: {exc}")

            if st.session_state["sheet_url"]:
                st.success(
                    f"Google Sheet ready: **[{st.session_state['sheet_title']}]({st.session_state['sheet_url']})**"
                )

        if audit_rows:
            st.subheader("Cross-Check Audit Log")
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True)

    if error_rows:
        st.subheader("Failed Items")
        st.dataframe(pd.DataFrame(error_rows), use_container_width=True)
