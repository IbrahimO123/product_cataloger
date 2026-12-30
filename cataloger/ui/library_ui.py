"""Restock saved products without new photos, and back up the library."""
from __future__ import annotations

import json

import streamlit as st

from cataloger.core import product_library
from cataloger.core.piec_template import piec_rows_to_csv_bytes, piec_rows_to_excel_bytes, rows_without_price


def render_library_panel() -> None:
    library = product_library.load_library()
    round_key = st.session_state.get("restock_round", 0)
    with st.expander(f"Product library and restock ({len(library)} saved)", expanded=False):
        picked = st.multiselect(
            "Restock these saved products (no new photos needed)",
            options=sorted(library, key=lambda k: str(library[k].get("name", "")).lower()),
            format_func=lambda k: f"{library[k].get('name')} ({library[k].get('variants') or 'Standard'})",
            key=f"restock_pick_{round_key}",
        )
        rows = []
        for key in picked:
            entry = library[key]
            a, b, c = st.columns([3, 1, 1])
            a.write(entry.get("name"))
            try:
                old_price = float(entry.get("price") or 0)
            except (TypeError, ValueError):
                old_price = 0.0
            price = b.number_input("Price", min_value=0.0, step=500.0, value=old_price, key=f"re_price_{key}")
            qty = c.number_input("Stock", min_value=1, step=1, value=1, key=f"re_qty_{key}")
            rows.append(product_library.restock_row(entry, price, qty))
        if rows:
            unpriced = rows_without_price(rows)
            if unpriced:
                st.error(f"Add a price. Missing: {', '.join(unpriced)}")
            excel, excel_name, mime = piec_rows_to_excel_bytes(rows)
            a, b = st.columns(2)
            a.download_button("Download restock Excel", data=excel, mime=mime, disabled=bool(unpriced),
                              file_name=excel_name.replace("Catalog", "Restock"))
            b.download_button("Download restock CSV", data=piec_rows_to_csv_bytes(rows), mime="text/csv",
                              file_name="piec-restock-import.csv", disabled=bool(unpriced))
            if st.button("Clear restock list"):
                st.session_state["restock_round"] = round_key + 1
                st.rerun()

        st.caption("The library lives on this computer. Download a backup now and then.")
        if library:
            st.download_button("Back up library", data=json.dumps(library, indent=2, default=str).encode("utf-8"),
                               file_name="piec_product_library.json", mime="application/json")
        backup = st.file_uploader("Restore a library backup", type=["json"], key="library_restore")
        if backup is not None and st.button("Restore"):
            try:
                st.success(f"Restored {product_library.import_library(backup.getvalue())} product(s).")
            except ValueError as exc:
                st.error(f"Could not restore: {exc}")
