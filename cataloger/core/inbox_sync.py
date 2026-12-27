from dataclasses import dataclass
from pathlib import Path
import re
import socket
import time
from typing import Any
import streamlit as st

from cataloger.core.image_pipeline import rotate_image_bytes

INBOX_DIR = Path("inbox_photos")
PHONE_UPLOADS_SUBFOLDER = "phone_uploads"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class StagedUpload:
    """File-uploader-compatible wrapper with editable name & in-memory bytes."""

    source_key: str
    filename: str
    data: bytes
    path: Path | None = None

    @property
    def name(self) -> str:
        return self.filename

    @property
    def size(self) -> int:
        return len(self.data)

    def read(self) -> bytes:
        return self.data

    def getvalue(self) -> bytes:
        return self.data


class DiskImageUpload(StagedUpload):
    """File-uploader-compatible wrapper for images loaded from inbox_photos/."""

    def __init__(self, path: Path, data: bytes):
        super().__init__(
            source_key=f"disk:{path.resolve()}",
            filename=path.name,
            data=data,
            path=path,
        )


def file_key(upload: Any) -> str:
    return f"{upload.name}:{upload.size}"


def cache_uploaded_files(uploaded_files: list[Any] | None) -> None:
    if not uploaded_files:
        return
    raw_map = st.session_state["raw_uploads"]
    for upload in uploaded_files:
        key = file_key(upload)
        if key not in raw_map:
            raw_map[key] = upload.getvalue()


def get_file_bytes(upload: Any) -> bytes:
    key = file_key(upload)
    cached = st.session_state["raw_uploads"].get(key)
    if cached:
        return cached
    data = upload.getvalue()
    st.session_state["raw_uploads"][key] = data
    return data


def get_local_network_url(port: int = 8501) -> str:
    """Best-effort LAN IPv4 URL so your phone can open the app over Wi-Fi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
        return f"http://{ip}:{port}"
    except OSError:
        return f"http://localhost:{port}"


def inbox_fingerprint(inbox_dir: Path = INBOX_DIR) -> str:
    if not inbox_dir.exists():
        return ""
    entries: list[str] = []
    for path in sorted(inbox_dir.rglob("*")):
        if not path.is_file() or "_processed" in path.parts:
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        stat = path.stat()
        entries.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(entries)


def load_inbox_uploads(inbox_dir: Path = INBOX_DIR) -> list[DiskImageUpload]:
    inbox_dir.mkdir(parents=True, exist_ok=True)
    uploads: list[DiskImageUpload] = []
    for path in sorted(inbox_dir.rglob("*")):
        if not path.is_file() or "_processed" in path.parts:
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        uploads.append(DiskImageUpload(path=path, data=path.read_bytes()))
    return uploads


def archive_inbox_uploads(uploads: list[Any], inbox_dir: Path = INBOX_DIR) -> int:
    archive_dir = inbox_dir / "_processed"
    archive_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for item in uploads:
        src = getattr(item, "path", None)
        if isinstance(src, Path) and src.exists():
            dest = archive_dir / src.name
            if dest.exists():
                dest = archive_dir / f"{src.stem}_{moved + 1}{src.suffix}"
            src.replace(dest)
            moved += 1
    return moved


def clear_inbox_uploads(inbox_dir: Path = INBOX_DIR, include_processed: bool = False) -> int:
    if not inbox_dir.exists():
        return 0
    deleted = 0
    for path in sorted(inbox_dir.rglob("*")):
        if not path.is_file():
            continue
        if not include_processed and "_processed" in path.parts:
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        path.unlink(missing_ok=True)
        deleted += 1
    st.session_state["inbox_uploads"] = []
    st.session_state["inbox_last_fp"] = ""
    return deleted


def _normalize_filename(new_name: str, fallback_ext: str = ".jpg") -> str:
    raw = (new_name or "").strip()
    p = Path(raw)
    ext = p.suffix.lower() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS else fallback_ext
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem if p.suffix else raw).strip("_") or "photo"
    return f"{stem}{ext}"


def sync_direct_uploads(raw_uploads: list[Any]) -> list[StagedUpload]:
    staged_list: list[StagedUpload] = st.session_state.setdefault("direct_staged_uploads", [])
    by_source: dict[str, StagedUpload] = {item.source_key: item for item in staged_list}
    keys: list[str] = []
    for upload in raw_uploads:
        src_key = f"{upload.name}:{upload.size}"
        keys.append(src_key)
        if src_key not in by_source:
            ext = Path(upload.name).suffix.lower()
            ext = ext if ext in SUPPORTED_IMAGE_EXTS else ".jpg"
            by_source[src_key] = StagedUpload(
                source_key=src_key,
                filename=_normalize_filename(upload.name, fallback_ext=ext),
                data=upload.getvalue(),
            )
    ordered = [by_source[k] for k in keys if k in by_source]
    st.session_state["direct_staged_uploads"] = ordered
    cache_uploaded_files(ordered)
    return ordered


def rotate_staged_upload(upload: Any, degrees: int, is_inbox: bool = False) -> None:
    raw = get_file_bytes(upload)
    rotated = rotate_image_bytes(raw, degrees)
    old_key = file_key(upload)
    if isinstance(upload, StagedUpload):
        upload.data = rotated
    path = getattr(upload, "path", None)
    if is_inbox and isinstance(path, Path) and path.exists():
        path.write_bytes(rotated)
    st.session_state["raw_uploads"].pop(old_key, None)
    st.session_state["raw_uploads"][file_key(upload)] = rotated
    if is_inbox:
        st.session_state["inbox_last_fp"] = inbox_fingerprint(INBOX_DIR)
    st.session_state["ai_groups_key"] = ""


def rename_staged_upload(upload: Any, new_name: str, is_inbox: bool = False) -> str:
    old_key = file_key(upload)
    raw = get_file_bytes(upload)
    ext = Path(upload.name).suffix.lower() or ".jpg"
    clean_name = _normalize_filename(new_name, fallback_ext=ext)
    if clean_name == upload.name:
        return clean_name
    path = getattr(upload, "path", None)
    if is_inbox and isinstance(path, Path) and path.exists():
        dest = path.parent / clean_name
        if dest.exists() and dest != path:
            dest = path.parent / f"{dest.stem}_{int(time.time())}{dest.suffix}"
        path.replace(dest)
        upload.path = dest
        clean_name = dest.name
    if isinstance(upload, StagedUpload):
        upload.filename = clean_name
    st.session_state["raw_uploads"].pop(old_key, None)
    st.session_state["raw_uploads"][file_key(upload)] = raw
    if is_inbox:
        st.session_state["inbox_last_fp"] = inbox_fingerprint(INBOX_DIR)
    st.session_state["ai_groups_key"] = ""
    return clean_name


def sync_inbox_if_changed(inbox_dir: Path = INBOX_DIR) -> bool:
    fp = inbox_fingerprint(inbox_dir)
    if fp == st.session_state.get("inbox_last_fp", ""):
        return False
    st.session_state["inbox_last_fp"] = fp
    loaded = load_inbox_uploads(inbox_dir)
    st.session_state["inbox_uploads"] = loaded
    cache_uploaded_files(loaded)
    return True


def push_uploads_to_inbox(
    uploads: list[Any],
    inbox_dir: Path = INBOX_DIR,
    subfolder: str = PHONE_UPLOADS_SUBFOLDER,
) -> list[Path]:
    if not uploads:
        return []
    drop_dir = inbox_dir / subfolder
    drop_dir.mkdir(parents=True, exist_ok=True)
    pushed_keys: set[str] = st.session_state.setdefault("pushed_phone_keys", set())
    saved: list[Path] = []
    for upload in uploads:
        key = file_key(upload)
        if key in pushed_keys:
            continue
        raw = get_file_bytes(upload)
        dest = drop_dir / _normalize_filename(upload.name)
        if dest.exists() and dest.stat().st_size != len(raw):
            dest = drop_dir / f"{dest.stem}_{len(raw)}{dest.suffix}"
        dest.write_bytes(raw)
        pushed_keys.add(key)
        saved.append(dest)
    if saved:
        st.session_state["inbox_last_fp"] = ""
    return saved
