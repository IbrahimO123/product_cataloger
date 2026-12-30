from __future__ import annotations

import inspect
import os
import threading
from typing import Any

import streamlit as st

from cataloger import ui_state
from cataloger.core import product_grouping
from cataloger.core.fast_cloudinary import UploadCache
from cataloger.core.group_overrides import apply_group_overrides
from cataloger.core.image_pipeline import group_uploads
from cataloger.core.piec_template import DEFAULT_GEMINI_MODEL, build_piec_row, normalize_piec_rows
from cataloger.core.product_grouping import group_product_views
from cataloger.core.product_library import load_library
from cataloger.ui.batch_controls_ui import render_controls
from cataloger.ui.export_ui import render_items_and_exports
from cataloger.ui.group_correction_ui import render_group_correction_panel
from cataloger.ui.library_ui import render_library_panel
from cataloger.ui.qc_ui import render_rendered_items
from cataloger.ui.robust_features_ui import (
    render_brand_template_panel,
    render_bulk_pricing_and_edits,
    render_zip_batch_panel,
)
from cataloger.ui.sidebar_ui import render_sidebar
from cataloger.ui.staging_ui import render_photo_sources


class _CompletionMailbox:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None

    def publish(self, snapshot: dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(snapshot)

    def consume(self) -> dict[str, Any] | None:
        with self._lock:
            snap = self._latest
            self._latest = None
            return snap


def _init_state() -> None:
    for fn_name in ("init_session_state", "ensure_session_state", "init_ui_state"):
        fn = getattr(ui_state, fn_name, None)
        if callable(fn):
            fn()
            break

    defaults: dict[str, Any] = {
        "run_state": {"status": "idle", "processed": 0, "total": 0, "error": "", "ai_errors": []},
        "catalog_rows": [],
        "rendered_items": [],
        "audit_log": [],
        "batch_signature": "",
        "batch_folder": "",
        "currency_symbol": "₦",
        "currency_code": "NGN",
        "default_price": 0.0,
        "markup_pct": 0.0,
        "max_retries": 2,
        "do_clear_images": True,
        "use_rembg": True,
        "rembg_model": "isnet-general-use",
        "bypass_upload_cache": False,
        "do_cloudinary": True,
        "do_export": False,
        "job_running": False,
        "worker_config": {},
        "gemini_client": None,
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "use_visual_clustering": True,
        "upload_byte_map": {},
        "upload_cache": UploadCache(),
        "group_overrides_by_sig": {},
        "completion_mailbox": _CompletionMailbox(),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _sync_upload_byte_map(uploads: list[Any]) -> dict[str, bytes]:
    byte_map = dict(st.session_state.get("upload_byte_map") or {})
    for upload in uploads:
        name = getattr(upload, "name", None) or str(upload)
        if name not in byte_map and hasattr(upload, "getvalue"):
            try:
                byte_map[name] = bytes(upload.getvalue())
            except Exception:
                pass
    st.session_state["upload_byte_map"] = byte_map
    return byte_map


def _resolve_gemini_model() -> str:
    model = ""
    try:
        model = str(st.secrets.get("GEMINI_MODEL", "") or "").strip()  # type: ignore[attr-defined]
    except Exception:
        model = ""
    model = model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    if model.startswith("gemini-2.5"):
        return DEFAULT_GEMINI_MODEL
    return model


def _gemini_client() -> Any:
    key = ""
    try:
        key = str(st.secrets.get("GEMINI_API_KEY", "") or "").strip()  # type: ignore[attr-defined]
    except Exception:
        key = ""
    key = key or os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from google import genai  # type: ignore

        return genai.Client(api_key=key)
    except Exception:
        return None


def _group_photos(uploads: list[Any], byte_map: dict[str, bytes]) -> list[tuple[str, list[Any]]]:
    if not uploads:
        return []
    if st.session_state.get("use_visual_clustering", True):
        model_id = str(st.session_state.get("gemini_model") or _resolve_gemini_model()).strip() or DEFAULT_GEMINI_MODEL
        client = st.session_state.get("gemini_client")
        kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(group_product_views).parameters
            if "client" in params:
                kwargs["client"] = client
            if "model_id" in params:
                kwargs["model_id"] = model_id
        except Exception:
            pass
        return group_product_views(uploads, byte_map, **kwargs)
    return list(group_uploads(uploads).items())


def _consume_completion_mailbox() -> None:
    mailbox: _CompletionMailbox | None = st.session_state.get("completion_mailbox")
    if mailbox is None:
        return
    snapshot = mailbox.consume()
    if not snapshot:
        return
    raw_results = list(snapshot.get("results") or [])
    results = normalize_piec_rows(raw_results)
    if results:
        st.session_state["catalog_rows"] = results
        rendered = snapshot.get("rendered_items")
        if isinstance(rendered, list) and rendered:
            st.session_state["rendered_items"] = list(rendered)
        log = list(st.session_state.get("audit_log") or [])
        log.append(
            {
                "job_id": snapshot.get("job_id", ""),
                "rows": len(results),
                "status": snapshot.get("status", ""),
                "ai_errors": len(snapshot.get("ai_errors") or []),
            }
        )
        st.session_state["audit_log"] = log[-50:]


def _batch_options(disabled: bool) -> None:
    with st.expander("Advanced Settings (Optional)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        st.session_state["do_clear_images"] = c1.checkbox(
            "Studio snap cleanup",
            value=bool(st.session_state["do_clear_images"]),
            disabled=disabled,
        )
        st.session_state["use_rembg"] = c2.checkbox(
            "Use rembg cutout",
            value=bool(st.session_state["use_rembg"]),
            disabled=disabled or not bool(st.session_state["do_clear_images"]),
        )
        st.session_state["use_visual_clustering"] = c3.checkbox(
            "Group front/back/side views",
            value=bool(st.session_state["use_visual_clustering"]),
            disabled=disabled,
        )
        st.session_state["bypass_upload_cache"] = c4.checkbox(
            "Force fresh Cloudinary upload",
            value=bool(st.session_state["bypass_upload_cache"]),
            disabled=disabled,
        )

        r1, r2, r3, r4 = st.columns(4)
        st.session_state["do_cloudinary"] = r1.checkbox(
            "Upload to Cloudinary",
            value=bool(st.session_state["do_cloudinary"]),
            disabled=disabled,
        )
        st.session_state["do_export"] = r2.checkbox(
            "Show extra export tools",
            value=bool(st.session_state["do_export"]),
            disabled=disabled,
        )
        st.session_state["rembg_model"] = (
            r3.text_input(
                "rembg model",
                value=str(st.session_state["rembg_model"]),
                disabled=disabled,
            ).strip()
            or "u2net"
        )
        st.session_state["gemini_model"] = (
            r4.text_input(
                "Gemini model",
                value=str(st.session_state["gemini_model"]),
                disabled=disabled,
            ).strip()
            or DEFAULT_GEMINI_MODEL
        )

        p1, p2, p3, p4 = st.columns(4)
        st.session_state["batch_folder"] = p1.text_input(
            "Cloudinary root folder (blank = auto timestamp)",
            value=str(st.session_state["batch_folder"]),
            disabled=disabled,
        ).strip()
        st.session_state["default_price"] = p2.number_input(
            "Base price",
            min_value=0.0,
            step=100.0,
            value=float(st.session_state["default_price"]),
            disabled=disabled,
        )
        st.session_state["markup_pct"] = p3.number_input(
            "Markup (%)",
            min_value=0.0,
            step=5.0,
            value=float(st.session_state["markup_pct"]),
            disabled=disabled,
        )
        st.session_state["max_retries"] = p4.number_input(
            "Max retries",
            min_value=0,
            max_value=10,
            step=1,
            value=int(st.session_state["max_retries"]),
            disabled=disabled,
        )


def main() -> None:
    st.set_page_config(page_title="Cataloger", layout="wide")
    _init_state()
    _consume_completion_mailbox()

    st.title("Cataloger")
    st.caption(
        "1. Upload product photos -> 2. Fix wrong groups -> 3. Start Batch (Gemini Vision + rembg studio snap + Cloudinary) -> "
        "4. Edit PIEC sheet & download Excel/CSV/JSON."
    )

    note = st.session_state.pop("cleared_note", "")
    if note:
        st.success(note)

    client = _gemini_client()
    st.session_state["gemini_client"] = client
    resolved_model = _resolve_gemini_model()
    if str(st.session_state.get("gemini_model") or "").startswith("gemini-2.5"):
        st.session_state["gemini_model"] = resolved_model
    if client is None:
        st.warning("GEMINI_API_KEY is not configured — Gemini Vision extraction cannot run until a key is set.")

    sig = str(render_sidebar() or st.session_state["batch_signature"]).strip()
    st.session_state["batch_signature"] = sig
    busy = bool(st.session_state["job_running"])

    with st.sidebar:
        st.divider()
        brand_template = render_brand_template_panel()
        st.session_state["brand_template"] = brand_template
        render_zip_batch_panel(disabled=busy)

    uploads, do_export = render_photo_sources()
    if do_export:
        st.session_state["do_export"] = True
    _batch_options(disabled=busy)
    st.checkbox(
        "AI studio retouch (needs a paid Gemini plan; leave off on the free tier)",
        value=False, key="ai_retouch", disabled=busy,
    )

    upload_list = list(uploads or [])
    byte_map = _sync_upload_byte_map(upload_list)
    grouped = _group_photos(upload_list, byte_map)
    if upload_list and client is not None and product_grouping.last_classification_failed:
        st.warning("Gemini could not read the photos, so grouping may be wrong. Rerun before starting the batch.")
    sig_key = sig or "default"
    ov = (st.session_state.get("group_overrides_by_sig") or {}).get(sig_key)
    grouped, warnings = apply_group_overrides(grouped, ov, byte_map=byte_map)
    for warning in warnings:
        st.warning(warning)
    render_group_correction_panel(grouped, sig)
    render_library_panel()
    ov = (st.session_state.get("group_overrides_by_sig") or {}).get(sig_key) or {}

    library = load_library()
    worker_config = {
        **(st.session_state.get("worker_config") or {}),
        "client": client,
        "gemini_model": str(st.session_state.get("gemini_model") or resolved_model).strip() or DEFAULT_GEMINI_MODEL,
        "clear_images": bool(st.session_state["do_clear_images"]),
        "do_clear_images": bool(st.session_state["do_clear_images"]),
        "use_rembg": bool(st.session_state["use_rembg"]),
        "rembg_model": str(st.session_state["rembg_model"]).strip() or "u2net",
        "bypass_upload_cache": bool(st.session_state["bypass_upload_cache"]),
        "do_cloudinary": bool(st.session_state["do_cloudinary"]),
        "batch_folder": str(st.session_state["batch_folder"]),
        "brand_template": st.session_state.get("brand_template"),
        "default_price": float(st.session_state["default_price"]),
        "markup_pct": float(st.session_state["markup_pct"]),
        "max_retries": int(st.session_state["max_retries"]),
        "currency_code": str(st.session_state["currency_code"]),
        "upload_cache": st.session_state["upload_cache"],
        "upload_byte_map": byte_map,
        "group_spec_notes": ov.get("spec_notes", {}),
        "price_by_file": ov.get("prices", {}),
        "stock_by_file": ov.get("stock", {}),
        "crop_by_file": ov.get("crops", {}),
        "library_by_file": {
            name: library[key] for name, key in (ov.get("library") or {}).items() if key in library
        },
        "ai_retouch": bool(st.session_state.get("ai_retouch", False)),
        # The photo order on the review screen is final.
        "keep_photo_order": bool(st.session_state.get("use_visual_clustering", True) or ov.get("layout")),
    }
    st.session_state["worker_config"] = worker_config

    mailbox: _CompletionMailbox = st.session_state["completion_mailbox"]
    render_controls(
        grouped,
        sig,
        worker_config,
        processor=build_piec_row,
        on_complete=mailbox.publish,
    )

    run_state = st.session_state.get("run_state") or {}
    ai_errors = list(run_state.get("ai_errors") or [])
    if ai_errors:
        with st.expander(f"Diagnostics ({len(ai_errors)})", expanded=True):
            for err in ai_errors:
                st.error(err)

    settings = {
        "client": client,
        "busy": busy,
        "clear_images": bool(st.session_state["do_clear_images"]),
        "do_cloudinary": bool(st.session_state["do_cloudinary"]),
        "batch_folder": str(st.session_state["batch_folder"]),
        "currency_symbol": str(st.session_state["currency_symbol"]),
        "audit_log_limit": 50,
    }
    currency = settings["currency_symbol"]

    rows = list(st.session_state.get("catalog_rows") or [])
    if rows:
        updated = render_bulk_pricing_and_edits(rows, disabled=busy)
        if updated is not None:
            st.session_state["catalog_rows"] = normalize_piec_rows(updated)

    render_rendered_items(currency, sig, settings, busy)
    render_items_and_exports(
        settings,
        sig,
        currency,
        bool(st.session_state["do_export"]),
        worker_config=worker_config,
    )


if __name__ == "__main__":
    main()
