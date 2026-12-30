"""WhatsApp captions for the products on screen."""
from __future__ import annotations

from typing import Any

import streamlit as st

from cataloger.captions import format_all_whatsapp_captions, format_whatsapp_caption


def render_whatsapp_captions(rows: list[dict[str, Any]], key: str) -> None:
    # Photo links are left out: on WhatsApp you attach the pictures themselves.
    plain = [{k: v for k, v in row.items() if not k.startswith("image")} for row in rows]
    symbol = str(st.session_state.get("currency_symbol") or "₦")
    with st.expander("WhatsApp captions", expanded=False):
        st.download_button(
            "Download all captions (.txt)",
            data=format_all_whatsapp_captions(plain, symbol).strip().encode("utf-8"),
            file_name="whatsapp-captions.txt", mime="text/plain", key=f"dl_captions_{key}",
        )
        st.caption("Use the copy icon on a box to paste one product.")
        for row in plain:
            st.code(format_whatsapp_caption(row, symbol), language=None)
