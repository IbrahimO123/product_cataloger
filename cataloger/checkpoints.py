import base64
import hashlib
import json
from pathlib import Path
from typing import Any

CHECKPOINT_ROOT = Path(".catalog_checkpoints")


def batch_dir_for_signature(signature: str) -> Path:
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    return CHECKPOINT_ROOT / digest


def save_checkpoint(signature: str, payload: dict[str, Any]) -> Path:
    target_dir = batch_dir_for_signature(signature)
    images_dir = target_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    serialized_items: list[dict[str, Any]] = []
    for entry in payload.get("rendered_items", []):
        prod_id = entry.get("prod_id", "PRD-0000")
        img_paths: list[str] = []
        for idx, raw_img in enumerate(entry.get("images", []), start=1):
            if isinstance(raw_img, (bytes, bytearray)):
                img_file = images_dir / f"{prod_id}_img{idx}.png"
                img_file.write_bytes(bytes(raw_img))
                img_paths.append(str(img_file))
            elif isinstance(raw_img, str) and Path(raw_img).exists():
                img_paths.append(raw_img)
        serialized_items.append({
            "prod_id": prod_id,
            "title": entry.get("title", prod_id),
            "folder": entry.get("folder", ""),
            "urls": entry.get("urls", []),
            "row": entry.get("row", {}),
            "image_paths": img_paths,
        })

    disk_payload = {
        "signature": signature,
        "next_index": payload.get("next_index", 0),
        "catalog_rows": payload.get("catalog_rows", []),
        "audit_rows": payload.get("audit_rows", []),
        "error_rows": payload.get("error_rows", []),
        "retry_queue": payload.get("retry_queue", []),
        "retry_index": payload.get("retry_index", 0),
        "sheet_url": payload.get("sheet_url", ""),
        "sheet_title": payload.get("sheet_title", ""),
        "run_state": payload.get("run_state", "idle"),
        "rendered_items": serialized_items,
    }

    state_file = target_dir / "checkpoint.json"
    tmp_file = target_dir / "checkpoint.json.tmp"
    tmp_file.write_text(json.dumps(disk_payload, indent=2), encoding="utf-8")
    tmp_file.replace(state_file)
    return state_file


def load_checkpoint(signature: str) -> dict[str, Any] | None:
    state_file = batch_dir_for_signature(signature) / "checkpoint.json"
    if not state_file.exists():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return None

    hydrated_items: list[dict[str, Any]] = []
    for entry in data.get("rendered_items", []):
        imgs: list[bytes] = []
        for p in entry.get("image_paths", []):
            path_obj = Path(p)
            if path_obj.exists():
                imgs.append(path_obj.read_bytes())
        hydrated_items.append({
            "prod_id": entry.get("prod_id", "PRD-0000"),
            "title": entry.get("title", ""),
            "folder": entry.get("folder", ""),
            "images": imgs,
            "urls": entry.get("urls", []),
            "row": entry.get("row", {}),
        })

    data["rendered_items"] = hydrated_items
    return data


def clear_checkpoint(signature: str) -> None:
    target_dir = batch_dir_for_signature(signature)
    if not target_dir.exists():
        return
    for path in sorted(target_dir.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    target_dir.rmdir()


def encode_image_b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("ascii")
