import hashlib
import json
from pathlib import Path
from typing import Any
import streamlit as st

CHECKPOINT_DIR = Path(".catalog_checkpoints")


def _checkpoint_path(signature: str) -> Path:
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    return CHECKPOINT_DIR / f"{digest}.json"


def save_checkpoint(signature: str, payload: dict[str, Any]) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = _checkpoint_path(signature)
    serializable = dict(payload)
    rendered = []
    for item in payload.get("rendered_items") or []:
        copy_item = dict(item)
        imgs = copy_item.get("images") or []
        copy_item["images_b64"] = [
            img.hex() if isinstance(img, (bytes, bytearray)) else ""
            for img in imgs
        ]
        copy_item.pop("images", None)
        rendered.append(copy_item)
    serializable["rendered_items"] = rendered
    path.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")


def load_checkpoint(signature: str) -> dict[str, Any] | None:
    path = _checkpoint_path(signature)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    rendered = []
    for item in data.get("rendered_items") or []:
        copy_item = dict(item)
        hex_list = copy_item.pop("images_b64", []) or []
        copy_item["images"] = [bytes.fromhex(h) for h in hex_list if h]
        rendered.append(copy_item)
    data["rendered_items"] = rendered
    return data


def clear_checkpoint(signature: str) -> None:
    path = _checkpoint_path(signature)
    if path.exists():
        path.unlink(missing_ok=True)


def persist_session_checkpoint(signature: str) -> None:
    """Single source of truth for persisting Streamlit session state to disk."""
    save_checkpoint(
        signature,
        {
            "next_index": st.session_state["next_index"],
            "catalog_rows": st.session_state["catalog_rows"],
            "audit_rows": st.session_state["audit_rows"],
            "error_rows": st.session_state["error_rows"],
            "retry_queue": st.session_state["retry_queue"],
            "retry_index": st.session_state["retry_index"],
            "sheet_url": st.session_state["sheet_url"],
            "sheet_title": st.session_state["sheet_title"],
            "run_state": st.session_state["run_state"],
            "rendered_items": st.session_state["rendered_items"],
        },
    )
