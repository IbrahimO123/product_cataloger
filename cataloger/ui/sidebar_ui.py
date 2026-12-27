import io
import streamlit as st

from cataloger.core.inbox_sync import get_local_network_url
from cataloger.video_compressor import compress_for_whatsapp, is_ffmpeg_available


def _make_qr_png(url: str) -> bytes | None:
    try:
        import qrcode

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
        st.code(phone_url, language="text")
        qr_bytes = _make_qr_png(phone_url)
        if qr_bytes:
            st.image(qr_bytes, caption="Scan on phone", width=160)
        st.divider()
        st.header("WhatsApp Video Compressor")
        if is_ffmpeg_available():
            wa_file = st.file_uploader(
                "Video to compress",
                type=["mp4", "mov", "mkv", "webm", "avi"],
                key="wa_video_uploader",
            )
            wa_target_mb = st.slider("Target size (MB)", 5, 64, 15)
            wa_max_res = st.selectbox("Max resolution", [720, 1080], index=1)
            if wa_file and st.button("Compress for WhatsApp", use_container_width=True):
                raw = wa_file.getvalue()
                out_bytes, out_name = compress_for_whatsapp(
                    raw,
                    filename=wa_file.name,
                    target_mb=float(wa_target_mb),
                    max_height=int(wa_max_res),
                )
                st.download_button(
                    "Download WhatsApp MP4",
                    data=out_bytes,
                    file_name=out_name,
                    mime="video/mp4",
                    use_container_width=True,
                )
        st.divider()
        return st.text_input("Caption Currency Symbol", value="₦")
