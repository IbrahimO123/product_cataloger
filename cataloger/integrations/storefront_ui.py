from dataclasses import asdict
import os
import pandas as pd
import streamlit as st

from cataloger.integrations.storefront_sync import (
    StorefrontConfig,
    build_product_payload,
    run_storefront_sync,
)


def render_storefront_sync_panel(rows: list[dict], disabled: bool = False) -> None:
    if not rows:
        return

    with st.expander("Direct Storefront Sync (One-Click Publish)", expanded=False):
        c1, c2 = st.columns(2)
        provider = c1.selectbox(
            "Storefront target",
            options=["custom_rest", "woocommerce", "shopify"],
            format_func=lambda p: {
                "custom_rest": "Custom REST API (e.g. piecstore)",
                "woocommerce": "WooCommerce REST API",
                "shopify": "Shopify Admin API",
            }[p],
        )
        default_url = (
            os.getenv("STOREFRONT_BASE_URL")
            or os.getenv("WOOCOMMERCE_URL")
            or os.getenv("SHOPIFY_STORE_URL")
            or ""
        )
        base_url = c2.text_input("Storefront Base URL", value=default_url, placeholder="https://api.example.com")

        k1, k2, k3 = st.columns(3)
        api_key = k1.text_input("API Key / Token", type="password", value=os.getenv("STOREFRONT_API_KEY", ""))
        api_secret = k2.text_input("API Secret (if needed)", type="password", value=os.getenv("STOREFRONT_API_SECRET", ""))
        conflict_policy = k3.selectbox("SKU conflict policy", options=["skip", "update", "error"], index=0)

        publish_draft = st.checkbox("Publish as draft / inactive first", value=True)

        sku_options = [str(r.get("sku") or r.get("id") or f"row-{i}") for i, r in enumerate(rows)]
        selected_skus = st.multiselect("Products to sync", options=sku_options, default=sku_options)
        selected_rows = [
            r for i, r in enumerate(rows)
            if str(r.get("sku") or r.get("id") or f"row-{i}") in set(selected_skus)
        ]

        cfg = StorefrontConfig(
            provider=provider,
            base_url=base_url.strip(),
            api_key=api_key.strip(),
            api_secret=api_secret.strip(),
            publish_draft=publish_draft,
        )

        b_dry, b_pub = st.columns(2)
        if b_dry.button("Dry-Run Payload Check", disabled=disabled or not selected_rows):
            preview = [build_product_payload(r, publish_draft=publish_draft) for r in selected_rows]
            st.session_state["storefront_dry_run"] = preview
            st.session_state["storefront_results"] = []

        if b_pub.button("Publish Selected to Storefront", type="primary", disabled=disabled or not selected_rows or not cfg.base_url):
            outcomes = run_storefront_sync(
                rows=selected_rows,
                cfg=cfg,
                dry_run=False,
                conflict_policy=conflict_policy,
            )
            st.session_state["storefront_results"] = [asdict(o) for o in outcomes]

        if st.session_state.get("storefront_dry_run"):
            st.caption("Dry-Run Payload Preview")
            st.json(st.session_state["storefront_dry_run"][:5])

        if st.session_state.get("storefront_results"):
            st.caption("Publish Results")
            st.dataframe(pd.DataFrame(st.session_state["storefront_results"]), use_container_width=True)
