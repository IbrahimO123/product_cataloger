from __future__ import annotations

import copy
import json
import time
from typing import Any, Callable
import streamlit as st

from cataloger.core.export_check import check_rows
from cataloger.core.product_library import save_products
from cataloger.core.piec_template import (
    PIEC_COLUMNS,
    load_learning_memory,
    normalize_piec_rows,
    piec_rows_to_csv_bytes,
    piec_rows_to_excel_bytes,
    record_user_corrections,
    rows_without_price,
)
from cataloger.ui.captions_ui import render_whatsapp_captions
from cataloger.ui.reset_ui import render_clear_button
from cataloger.workers.worker_manager import (
    poll_background_batch,
    request_background_pause,
    request_background_stop,
    start_background_batch,
)


def render_results_table_and_exports(rows: list[Any], signature: str = "") -> list[dict[str, Any]]:
    if not rows:
        return []

    sig_tag = (signature or "default").strip() or "default"
    normalized = normalize_piec_rows(rows)
    baseline_key = f"catalog_baseline_{sig_tag}"
    if baseline_key not in st.session_state:
        st.session_state[baseline_key] = copy.deepcopy(normalized)

    ai_ok = sum(
        1
        for r in rows
        if isinstance(r, dict) and str(r.get("_ai_status") or "").startswith(("gemini:", "library"))
    )
    st.caption(f"Extraction summary: {ai_ok}/{len(rows)} product(s) read by Gemini or reused from your library.")

    st.subheader("PIEC Product Import Table (Editable)")
    edited = st.data_editor(
        normalized,
        column_order=PIEC_COLUMNS,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        key=f"catalog_editor_{sig_tag}",
    )
    raw_edited = edited.to_dict(orient="records") if hasattr(edited, "to_dict") else list(edited or normalized)
    edited_rows = normalize_piec_rows(raw_edited)
    st.session_state["catalog_rows"] = edited_rows

    memory = load_learning_memory()
    teach_col, mem_col = st.columns([2, 3])
    if teach_col.button("Save Edits & Teach Gemini", key=f"btn_teach_{sig_tag}"):
        before = st.session_state.get(baseline_key) or normalized
        learned = record_user_corrections(before, edited_rows)
        st.session_state[baseline_key] = copy.deepcopy(edited_rows)
        st.toast(f"Saved table & taught Gemini ({learned} new rule update(s)).")
        st.rerun()
    mem_col.caption(
        f"Memory: {len(memory.get('examples') or [])} example(s), "
        f"{len(memory.get('correction_notes') or [])} learned rule(s)"
    )

    if st.button("Save products to library", key=f"btn_library_{sig_tag}",
                 help="Keeps the approved details and price so a restock needs no new extraction."):
        count = save_products(edited_rows)
        st.success(f"Saved {count} priced product(s) to the library.")

    report = check_rows(edited_rows)
    if report:
        with st.expander(f"Check before export: {len(report)} of {len(edited_rows)} product(s)", expanded=True):
            for label, problems in report:
                st.warning(f"**{label}**\n\n" + "\n".join(f"- {p}" for p in problems))
    else:
        st.success("Export check passed.")

    excel_bytes, excel_name, excel_mime = piec_rows_to_excel_bytes(edited_rows)
    csv_bytes = piec_rows_to_csv_bytes(edited_rows)
    json_bytes = json.dumps(edited_rows, indent=2, default=str).encode("utf-8")

    unpriced = rows_without_price(edited_rows)
    if unpriced:
        st.error(f"Add a price in the table to export. Missing: {', '.join(unpriced)}")

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download Excel (.xlsx)",
        data=excel_bytes,
        file_name=excel_name,
        mime=excel_mime,
        key=f"dl_xlsx_{sig_tag}",
        disabled=bool(unpriced),
    )
    d2.download_button(
        "Download CSV (.csv)",
        data=csv_bytes,
        file_name="piec-product-import.csv",
        mime="text/csv",
        key=f"dl_csv_{sig_tag}",
        disabled=bool(unpriced),
    )
    d3.download_button(
        "Download JSON (.json)",
        data=json_bytes,
        file_name="piec-product-import.json",
        mime="application/json",
        key=f"dl_json_{sig_tag}",
        disabled=bool(unpriced),
    )
    if not unpriced:
        render_whatsapp_captions(edited_rows, sig_tag)
    render_clear_button(signature)
    return edited_rows


def render_group_preview(grouped: list[tuple[str, list[Any]]]) -> None:
    if not grouped:
        st.info("Upload or stage product photos to preview groups.")
        return
    with st.expander(f"Grouped Products Preview ({len(grouped)} groups)", expanded=False):
        for key, items in grouped:
            names = ", ".join(getattr(x, "name", str(x)) for x in items[:5])
            extra = f" (+{len(items) - 5} more)" if len(items) > 5 else ""
            st.write(f"- **{key}**: {len(items)} photo(s) — {names}{extra}")


def render_status_banner(total_groups: int, signature: str = "") -> dict[str, Any]:
    sig = (signature or st.session_state.get("batch_signature") or "").strip()
    state = poll_background_batch(sig or None)

    status = str(state.get("status") or "idle")
    processed = int(state.get("processed") or 0)
    total = int(state.get("total") or total_groups or 0)
    activity = str(state.get("current_activity") or "Idle")
    group = str(state.get("current_group") or "")
    running = bool(state.get("running") or state.get("alive"))
    err = str(state.get("error") or "")

    st.session_state["run_state"] = state
    st.session_state["job_running"] = running

    results = list(state.get("results") or [])
    existing = list(st.session_state.get("catalog_rows") or [])
    if results and (not existing or status in ("completed", "failed", "cancelled") or len(results) > len(existing)):
        st.session_state["catalog_rows"] = results
        st.session_state.pop(f"catalog_baseline_{sig or 'default'}", None)

    ratio = min(1.0, max(0.0, processed / total)) if total > 0 else 0.0
    label = f"{activity} — {processed}/{total}" if total > 0 else activity

    if running:
        st.progress(ratio, text=label)
        if group:
            st.caption(f"Active group: `{group}` | Status: `{status}`")
    elif status == "completed" and total > 0:
        st.progress(1.0, text=f"Completed {processed}/{total} group(s)")
    elif status == "failed" and err:
        st.error(f"Batch failed: {err}")
    elif status == "cancelled":
        st.warning(f"Batch cancelled at {processed}/{total} group(s).")
    else:
        st.caption(f"Worker status: `{status}` | Staged groups: `{total_groups}`")

    return state


def render_controls(
    grouped: list[tuple[str, list[Any]]],
    batch_signature: str,
    worker_config: dict[str, Any],
    *,
    processor: Callable[[str, list[Any], dict[str, Any]], dict[str, Any]] | None = None,
    on_complete: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    sig = (batch_signature or "").strip()
    state = render_status_banner(len(grouped), sig)
    running = bool(state.get("running") or state.get("alive"))
    paused = bool(state.get("paused"))

    c1, c2, c3 = st.columns(3)
    start_clicked = c1.button(
        "Start Batch",
        disabled=running or not grouped,
        key=f"btn_start_batch_{sig or 'default'}",
    )
    pause_clicked = c2.button(
        "Resume Batch" if paused else "Pause Batch",
        disabled=not running,
        key=f"btn_pause_batch_{sig or 'default'}",
    )
    stop_clicked = c3.button(
        "Stop Batch",
        disabled=not running,
        key=f"btn_stop_batch_{sig or 'default'}",
    )

    if start_clicked:
        run_cfg = {
            **(worker_config or {}),
            "upload_cache": st.session_state.get("upload_cache"),
            "upload_byte_map": dict(st.session_state.get("upload_byte_map") or {}),
        }
        start_background_batch(
            sig,
            grouped,
            run_cfg,
            mode="running",
            processor=processor,
            on_complete=on_complete,
        )
        st.session_state["job_running"] = True
        st.rerun()

    if pause_clicked:
        request_background_pause(sig or None)
        st.rerun()

    if stop_clicked:
        request_background_stop(sig or None)
        st.rerun()

    rows = list(st.session_state.get("catalog_rows") or state.get("results") or [])
    if rows and not running:
        render_results_table_and_exports(rows, sig)

    if running:
        time.sleep(0.8)
        st.rerun()
