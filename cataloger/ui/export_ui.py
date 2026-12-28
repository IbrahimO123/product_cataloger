from typing import Any
import pandas as pd
import streamlit as st

from cataloger.core.piec_template import rows_without_price
from cataloger.integrations.sync_audit_log import load_recent_sync_audit
from cataloger.ui.robust_features_ui import render_ocr_and_canvas_tools


def render_sync_audit_expander(limit: int = 50) -> None:
    """Render a read-only expander displaying recent JSONL storefront sync audit rows."""
    entries = load_recent_sync_audit(limit=limit)
    with st.expander(f"Storefront Sync Audit Log (last {limit})", expanded=False):
        if not entries:
            st.info("No storefront sync audit entries recorded yet.")
            return
        df = pd.DataFrame(entries)
        preferred = [c for c in ("timestamp", "provider", "sku", "action", "status", "detail") if c in df.columns]
        extra = [c for c in df.columns if c not in preferred]
        st.dataframe(df[preferred + extra], use_container_width=True, hide_index=True)


def render_items_and_exports(
    settings: dict[str, Any],
    batch_signature: str,
    currency_symbol: str,
    do_export: bool,
    worker_config: dict[str, Any] | None = None,
) -> None:
    cfg = dict(settings or {})
    if worker_config:
        cfg.update(worker_config)

    rows = list(st.session_state.get("catalog_rows") or [])
    if rows:
        st.subheader("Catalog Items")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    render_ocr_and_canvas_tools(
        cfg.get("client"),
        disabled=bool(cfg.get("busy", False)),
        signature=batch_signature,
        do_cloudinary=bool(cfg.get("do_cloudinary", True)),
        batch_folder=str(cfg.get("batch_folder", "catalog")),
    )

    render_sync_audit_expander(limit=int(cfg.get("audit_log_limit", 50)))

    if do_export and rows and not rows_without_price(rows):
        csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Catalog CSV",
            data=csv_bytes,
            file_name=f"catalog_{currency_symbol or 'export'}.csv",
            mime="text/csv",
        )
