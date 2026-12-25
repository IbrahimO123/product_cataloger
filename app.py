from datetime import datetime
import time
import streamlit as st

from cataloger.config import init_clients, load_settings
from cataloger.ui_sections import (
    render_controls,
    render_group_preview,
    render_items_and_exports,
    render_photo_sources,
    render_sidebar,
    render_status_banner,
)
from cataloger.ui_state import (
    build_batch_signature,
    build_groups,
    init_session_state,
    poll_background_batch,
    restore_checkpoint_if_available,
)

st.set_page_config(page_title="Cataloger — Modular", layout="wide")
st.title("Product Photos → Cloudinary (`image1`–`image5`) → New Google Sheet")

settings = load_settings()
init_session_state()
currency_symbol = render_sidebar()

c1, c2, c3 = st.columns(3)
default_price = c1.number_input("Fallback Price", min_value=0.0, value=0.0, step=100.0)
default_qty = c2.number_input("Fallback Quantity", min_value=0, value=1, step=1)
default_sales = c3.number_input("Fallback sales_percent", min_value=0.0, max_value=100.0, value=0.0, step=1.0)

image_mode_label = st.radio(
    "Image background mode",
    ["Clear & upload (rembg + Cloudinary)", "Already clear (skip rembg, Cloudinary only)"],
    horizontal=True,
)
image_mode = "already_clear" if image_mode_label.startswith("Already clear") else "auto_clean"

o1, o2, o3 = st.columns(3)
run_gemini = o1.checkbox("Extract product details (Gemini)", value=True)
do_cloudinary = o2.checkbox("Upload & get Cloudinary URLs", value=True)
do_export = o3.checkbox("Save to Google Sheet & Excel", value=True)

client = None
if run_gemini:
    if not settings.gemini_api_key:
        st.error("GEMINI_API_KEY is missing in .env")
        st.stop()
    try:
        client = init_clients(settings)
    except Exception as exc:
        st.error(f"Failed to initialize API clients: {type(exc).__name__}: {exc}")
        st.stop()
elif do_cloudinary:
    try:
        client = init_clients(settings)
    except Exception as exc:
        st.warning(f"Client init note: {type(exc).__name__}: {exc}")

grouping_mode = st.radio(
    "Photo grouping mode (same product → image1..image5)",
    [
        "Smart AI grouping (Gemini — best for front/back/side & spec shots)",
        "Visual similarity (dHash — offline)",
        "Filename prefix",
    ],
    horizontal=True,
)
include_batch_prefix = st.checkbox("Nest Cloudinary category folders inside batch folder", value=True)
batch_folder = st.text_input("Cloudinary Folder", value=f"catalog_{datetime.now().strftime('%Y%m%d_%H%M')}")

active_files, should_watch_inbox = render_photo_sources()

grouped = build_groups(active_files, grouping_mode, client)
render_group_preview(grouped)

batch_signature = build_batch_signature(
    batch_folder=batch_folder,
    image_mode=image_mode,
    grouping_mode=grouping_mode,
    run_gemini=run_gemini,
    do_cloudinary=do_cloudinary,
    do_export=do_export,
    include_batch_prefix=include_batch_prefix,
    group_count=len(grouped),
    uploaded_files=active_files,
)

if restore_checkpoint_if_available(batch_signature, len(grouped)):
    st.info(
        f"Restored checkpoint from disk ({st.session_state['next_index']}/{len(grouped)} processed). "
        "Click **Resume** to continue or **Reset** to start fresh."
    )

worker_config = {
    "client": client,
    "batch_folder": batch_folder,
    "default_price": default_price,
    "default_qty": default_qty,
    "default_sales": default_sales,
    "image_mode": image_mode,
    "do_cloudinary": do_cloudinary,
    "run_gemini": run_gemini,
    "include_batch_prefix": include_batch_prefix,
}

render_controls(grouped, batch_signature, worker_config)

worker_alive = poll_background_batch(batch_signature)
render_status_banner(len(grouped))

if grouped and st.session_state["run_state"] in ("running", "retrying"):
    st.progress(min(st.session_state["next_index"] / len(grouped), 1.0))

if st.session_state["status_log"]:
    with st.expander("Worker Activity Log", expanded=worker_alive):
        for line in st.session_state["status_log"][-25:]:
            st.text(line)

render_items_and_exports(settings, batch_signature, currency_symbol, do_export)

if worker_alive:
    time.sleep(1.0)
    st.rerun()
elif should_watch_inbox:
    time.sleep(float(st.session_state.get("inbox_watch_interval", 5)))
    st.rerun()
