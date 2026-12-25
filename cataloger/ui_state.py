from dataclasses import dataclass, field
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any
import streamlit as st

from cataloger.checkpoints import clear_checkpoint, load_checkpoint, save_checkpoint
from cataloger.gemini_extractor import cross_check_draft, extract_catalog_draft, group_images_with_gemini
from cataloger.image_pipeline import (
    group_uploads,
    group_uploads_by_visual_hash,
    make_thumbnail_bytes,
    rotate_image_bytes,
    sanitize_id,
    upload_cleared_image,
)
from cataloger.pipeline import Defaults, process_product_group

INBOX_DIR = Path("inbox_photos")
PHONE_UPLOADS_SUBFOLDER = "phone_uploads"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class DiskImageUpload:
    """File-uploader-compatible wrapper for images loaded from inbox_photos/."""

    path: Path
    data: bytes

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def size(self) -> int:
        return len(self.data)

    def read(self) -> bytes:
        return self.data

    def getvalue(self) -> bytes:
        return self.data


@dataclass
class BackgroundWorkerHandle:
    signature: str
    mode: str
    thread: threading.Thread
    pause_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)
    events: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)
    last_heartbeat_at: float = field(default_factory=time.monotonic)
    current_task: str = "queued"
    done: bool = False
    fatal_error: str = ""
    final_state: str = "done"


_WORKER_LOCK = threading.Lock()
_WORKERS: dict[str, BackgroundWorkerHandle] = {}


def is_any_worker_alive(signature: str | None = None) -> bool:
    with _WORKER_LOCK:
        if signature and signature in _WORKERS and _WORKERS[signature].thread.is_alive():
            return True
        active_sig = st.session_state.get("active_worker_sig", "")
        if active_sig and active_sig in _WORKERS and _WORKERS[active_sig].thread.is_alive():
            return True
        return any(h.thread.is_alive() for h in _WORKERS.values())


def _resolve_worker_handle(signature: str) -> BackgroundWorkerHandle | None:
    if signature in _WORKERS:
        return _WORKERS[signature]
    active_sig = st.session_state.get("active_worker_sig", "")
    if active_sig and active_sig in _WORKERS:
        return _WORKERS[active_sig]
    alive = [h for h in _WORKERS.values() if h.thread.is_alive()]
    return alive[-1] if alive else None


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
    """Return a lightweight fingerprint of active files in inbox_photos/."""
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
    """Load supported product photos from inbox_photos/ (excluding _processed)."""
    inbox_dir.mkdir(parents=True, exist_ok=True)
    uploads: list[DiskImageUpload] = []
    for path in sorted(inbox_dir.rglob("*")):
        if not path.is_file():
            continue
        if "_processed" in path.parts:
            continue
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        uploads.append(DiskImageUpload(path=path, data=path.read_bytes()))
    return uploads


def archive_inbox_uploads(uploads: list[Any], inbox_dir: Path = INBOX_DIR) -> int:
    """Move loaded inbox files into inbox_photos/_processed/ so they aren't re-imported."""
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
    """Permanently delete active files in inbox_photos/ (and optionally _processed/)."""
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


def rotate_inbox_upload(upload: Any, degrees: int) -> None:
    """Rotate an inbox image on disk (before processing) and refresh session cache."""
    raw = get_file_bytes(upload)
    rotated = rotate_image_bytes(raw, degrees)

    path = getattr(upload, "path", None)
    if isinstance(path, Path) and path.exists():
        path.write_bytes(rotated)
        upload.data = rotated

    old_key = file_key(upload)
    st.session_state["raw_uploads"].pop(old_key, None)
    st.session_state["raw_uploads"][file_key(upload)] = rotated
    st.session_state["inbox_last_fp"] = inbox_fingerprint(INBOX_DIR)
    st.session_state["ai_groups_key"] = ""


def sync_inbox_if_changed(inbox_dir: Path = INBOX_DIR) -> bool:
    """Reload inbox_photos/ into session state when new/changed files appear."""
    fingerprint = inbox_fingerprint(inbox_dir)
    if fingerprint == st.session_state.get("inbox_last_fp", ""):
        return False
    st.session_state["inbox_last_fp"] = fingerprint
    loaded = load_inbox_uploads(inbox_dir)
    st.session_state["inbox_uploads"] = loaded
    cache_uploaded_files(loaded)
    return True


def _safe_upload_name(name: str) -> str:
    p = Path(name)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem).strip("_") or "photo"
    ext = p.suffix.lower() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS else ".jpg"
    return f"{stem}{ext}"


def push_uploads_to_inbox(
    uploads: list[Any],
    inbox_dir: Path = INBOX_DIR,
    subfolder: str = PHONE_UPLOADS_SUBFOLDER,
) -> list[Path]:
    """Persist direct browser uploads (e.g. from phone) to disk so the laptop sees them."""
    if not uploads:
        return []
    drop_dir = inbox_dir / subfolder
    drop_dir.mkdir(parents=True, exist_ok=True)

    pushed_keys: set[str] = st.session_state.setdefault("pushed_phone_keys", set())
    saved_paths: list[Path] = []

    for upload in uploads:
        key = file_key(upload)
        if key in pushed_keys:
            continue
        raw = get_file_bytes(upload)
        base_name = _safe_upload_name(upload.name)
        dest = drop_dir / base_name
        if dest.exists() and dest.stat().st_size != len(raw):
            dest = drop_dir / f"{dest.stem}_{len(raw)}{dest.suffix}"
        dest.write_bytes(raw)
        pushed_keys.add(key)
        saved_paths.append(dest)

    if saved_paths:
        st.session_state["inbox_last_fp"] = ""
    return saved_paths


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "run_state": "idle",  # idle | running | retrying | paused | stopped | done
        "batch_signature": "",
        "active_worker_sig": "",
        "next_index": 0,
        "raw_uploads": {},
        "inbox_uploads": [],
        "inbox_autowatch": False,
        "inbox_watch_interval": 5,
        "inbox_last_fp": "",
        "pushed_phone_keys": set(),
        "catalog_rows": [],
        "edited_rows": [],
        "audit_rows": [],
        "error_rows": [],
        "retry_queue": [],
        "retry_index": 0,
        "rendered_items": [],
        "sheet_url": "",
        "sheet_title": "",
        "ai_groups_key": "",
        "ai_groups_val": [],
        "checkpoint_loaded_sig": "",
        "status_log": [],
        "worker_current_task": "",
        "worker_elapsed_s": 0.0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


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


def build_batch_signature(
    batch_folder: str,
    image_mode: str,
    grouping_mode: str,
    run_gemini: bool,
    do_cloudinary: bool,
    do_export: bool,
    include_batch_prefix: bool,
    group_count: int,
    uploaded_files: list[Any] | None,
) -> str:
    names = ",".join(file_key(f) for f in (uploaded_files or []))
    return (
        f"{batch_folder}|{image_mode}|{grouping_mode}|{run_gemini}|{do_cloudinary}|{do_export}|"
        f"{include_batch_prefix}|{group_count}|{names}"
    )


def persist_checkpoint(signature: str) -> None:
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


def reset_run_outputs(signature: str | None = None, delete_disk: bool = False) -> None:
    st.session_state["next_index"] = 0
    st.session_state["active_worker_sig"] = ""
    st.session_state["catalog_rows"] = []
    st.session_state["edited_rows"] = []
    st.session_state["audit_rows"] = []
    st.session_state["error_rows"] = []
    st.session_state["retry_queue"] = []
    st.session_state["retry_index"] = 0
    st.session_state["rendered_items"] = []
    st.session_state["sheet_url"] = ""
    st.session_state["sheet_title"] = ""
    st.session_state["status_log"] = []
    st.session_state["worker_current_task"] = ""
    st.session_state["worker_elapsed_s"] = 0.0
    if delete_disk and signature:
        clear_checkpoint(signature)


def restore_checkpoint_if_available(batch_signature: str, total_groups: int) -> bool:
    if not total_groups or st.session_state["checkpoint_loaded_sig"] == batch_signature:
        return False
    ckpt = load_checkpoint(batch_signature)
    st.session_state["checkpoint_loaded_sig"] = batch_signature
    if not ckpt or not (ckpt.get("catalog_rows") or ckpt.get("next_index", 0) > 0):
        return False

    st.session_state["batch_signature"] = batch_signature
    st.session_state["next_index"] = ckpt.get("next_index", 0)
    st.session_state["catalog_rows"] = ckpt.get("catalog_rows", [])
    st.session_state["edited_rows"] = []
    st.session_state["audit_rows"] = ckpt.get("audit_rows", [])
    st.session_state["error_rows"] = ckpt.get("error_rows", [])
    st.session_state["retry_queue"] = ckpt.get("retry_queue", [])
    st.session_state["retry_index"] = ckpt.get("retry_index", 0)
    st.session_state["rendered_items"] = ckpt.get("rendered_items", [])
    st.session_state["sheet_url"] = ckpt.get("sheet_url", "")
    st.session_state["sheet_title"] = ckpt.get("sheet_title", "")
    saved_state = ckpt.get("run_state", "paused")
    st.session_state["run_state"] = "paused" if saved_state in ("running", "retrying") else saved_state
    return True


def upsert_item_results(prod_id: str, row: dict, audit: dict, rendered_entry: dict) -> None:
    st.session_state["catalog_rows"] = [
        r for r in st.session_state["catalog_rows"] if r.get("id") != prod_id
    ] + [row]
    st.session_state["audit_rows"] = [
        a for a in st.session_state["audit_rows"] if a.get("id") != prod_id
    ] + [audit]
    st.session_state["rendered_items"] = [
        e for e in st.session_state["rendered_items"] if e.get("prod_id") != prod_id
    ] + [rendered_entry]
    st.session_state["error_rows"] = [
        e for e in st.session_state["error_rows"] if e.get("id") != prod_id
    ]


def reorder_product_images(prod_id: str, new_urls: list[str], signature: str) -> None:
    """Apply user-ordered Cloudinary URLs into image1..image5 for a single product."""
    ordered_urls = [u.strip() for u in new_urls if str(u or "").strip()][:5]
    slots = {f"image{n}": (ordered_urls[n - 1] if n <= len(ordered_urls) else "") for n in range(1, 6)}

    for row in st.session_state["catalog_rows"]:
        if row.get("id") == prod_id:
            row.update(slots)

    for entry in st.session_state["rendered_items"]:
        if entry.get("prod_id") == prod_id:
            entry["urls"] = ordered_urls
            if isinstance(entry.get("row"), dict):
                entry["row"].update(slots)
            imgs = entry.get("images") or []
            if len(imgs) == len(ordered_urls) and entry.get("old_urls"):
                old_urls = entry["old_urls"]
                url_to_img = {u: imgs[i] for i, u in enumerate(old_urls) if i < len(imgs)}
                entry["images"] = [url_to_img[u] for u in ordered_urls if u in url_to_img]
            entry["old_urls"] = list(ordered_urls)

    persist_checkpoint(signature)


def rotate_product_image(
    prod_id: str,
    slot_idx: int,
    degrees: int,
    config: dict[str, Any],
    signature: str,
) -> None:
    """Rotate a processed product's image after processing and re-upload to Cloudinary if enabled."""
    entry = next((e for e in st.session_state["rendered_items"] if e.get("prod_id") == prod_id), None)
    row = next((r for r in st.session_state["catalog_rows"] if r.get("id") == prod_id), None)
    if not entry or not row:
        raise ValueError(f"Product {prod_id} not found.")

    imgs = list(entry.get("images") or [])
    if slot_idx < 0 or slot_idx >= len(imgs):
        raise ValueError(f"No cached image bytes for {prod_id} slot {slot_idx + 1}.")

    rotated_bytes = rotate_image_bytes(imgs[slot_idx], degrees)
    imgs[slot_idx] = rotated_bytes
    entry["images"] = imgs

    urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
    if config.get("do_cloudinary", True):
        safe_base = sanitize_id(f"{prod_id}_{row.get('name', prod_id)}")
        folder = entry.get("folder") or config.get("batch_folder", "catalog")
        new_url = upload_cleared_image(
            rotated_bytes,
            public_id=f"{safe_base}_img{slot_idx + 1}_rot{int(time.time())}",
            folder=folder,
        )
        if slot_idx < 5:
            row[f"image{slot_idx + 1}"] = new_url
            entry["row"] = dict(row)
        urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
        clean_urls = [u for u in urls if u]
        entry["urls"] = clean_urls
        entry["old_urls"] = list(clean_urls)

    persist_checkpoint(signature)


def _next_product_id() -> str:
    max_num = 0
    for row in st.session_state["catalog_rows"]:
        max_num = max(max_num, _parse_prod_num(str(row.get("id", ""))))
    for entry in st.session_state["rendered_items"]:
        max_num = max(max_num, _parse_prod_num(str(entry.get("prod_id", ""))))
    return f"PRD-{max_num + 1:04d}"


def split_product_group(
    prod_id: str,
    split_urls: list[str],
    config: dict[str, Any],
    signature: str,
) -> str:
    """Split selected Cloudinary URLs out of prod_id into a new PRD-XXXX and re-extract."""
    selected_set = {u.strip() for u in split_urls if str(u or "").strip()}
    if not selected_set:
        raise ValueError("Select at least one image URL to split into a new product.")

    source_entry = next((e for e in st.session_state["rendered_items"] if e.get("prod_id") == prod_id), None)
    source_row = next((r for r in st.session_state["catalog_rows"] if r.get("id") == prod_id), None)
    if not source_entry or not source_row:
        raise ValueError(f"Could not find product {prod_id}.")

    current_urls = [str(source_row.get(f"image{n}") or "").strip() for n in range(1, 6)]
    current_urls = [u for u in current_urls if u]
    remaining_urls = [u for u in current_urls if u not in selected_set]
    moved_urls = [u for u in current_urls if u in selected_set]

    if not remaining_urls:
        raise ValueError("Cannot split all images out of a product; use Re-run Only This Product instead.")

    rem_slots = {f"image{n}": (remaining_urls[n - 1] if n <= len(remaining_urls) else "") for n in range(1, 6)}
    source_row.update(rem_slots)
    source_entry["urls"] = remaining_urls
    source_entry["old_urls"] = list(remaining_urls)
    if isinstance(source_entry.get("row"), dict):
        source_entry["row"].update(rem_slots)

    new_prod_id = _next_product_id()
    moved_slots = {f"image{n}": (moved_urls[n - 1] if n <= len(moved_urls) else "") for n in range(1, 6)}
    new_row = {**source_row, "id": new_prod_id, "name": f"{new_prod_id} (Split)", **moved_slots}
    new_audit = {
        "id": new_prod_id,
        "sku": "",
        "name": new_row["name"],
        "cloudinary_folder": source_entry.get("folder", ""),
        "photos_used": len(moved_urls),
        "status": "NEEDS_REVIEW",
        "confidence_score": 0,
        "reason": f"Split from {prod_id}; pending re-extraction",
    }
    new_entry = {
        "prod_id": new_prod_id,
        "title": f"{new_prod_id} — {new_row['name']} [NEEDS_REVIEW | 0%]",
        "folder": source_entry.get("folder", ""),
        "images": [],
        "urls": moved_urls,
        "old_urls": list(moved_urls),
        "row": new_row,
    }
    upsert_item_results(new_prod_id, new_row, new_audit, new_entry)

    rerun_single_product(prod_id, config, signature, use_existing_urls_only=True)
    rerun_single_product(new_prod_id, config, signature, use_existing_urls_only=True)
    return new_prod_id


def rerun_single_product(
    prod_id: str,
    config: dict[str, Any],
    signature: str,
    use_existing_urls_only: bool = True,
) -> None:
    """Re-run Gemini extraction & cross-check for one product without re-running the batch."""
    entry = next((e for e in st.session_state["rendered_items"] if e.get("prod_id") == prod_id), None)
    row = next((r for r in st.session_state["catalog_rows"] if r.get("id") == prod_id), None)
    if not entry or not row:
        raise ValueError(f"Product {prod_id} not found.")

    urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
    urls = [u for u in urls if u]
    raw_images = entry.get("images") or []

    client = config.get("client")
    run_gemini = bool(config.get("run_gemini", True))
    do_cloudinary = bool(config.get("do_cloudinary", True)) and not use_existing_urls_only

    defaults = Defaults(
        price=config.get("default_price", 0.0),
        quantity=config.get("default_qty", 1),
        sales_percent=config.get("default_sales", 0.0),
    )

    if use_existing_urls_only and urls:
        if run_gemini and client is not None and raw_images:
            draft = extract_catalog_draft(client, raw_images[:5])
            check = cross_check_draft(client, raw_images[:5], draft)
        else:
            from cataloger.schemas import CatalogDraft, CrossCheckResult
            draft = CatalogDraft(name=row.get("name") or prod_id, category=row.get("category") or "Uncategorized")
            check = CrossCheckResult(is_match=True, confidence_score=85, reason="Regrouped manually")

        status = "VERIFIED" if (check.is_match and check.confidence_score >= 80) else "NEEDS_REVIEW"
        updated_row = {
            **row,
            "name": draft.name or row.get("name", prod_id),
            "category": draft.category or row.get("category", "Uncategorized"),
            "description": draft.description or row.get("description", ""),
            "specs": draft.specs or row.get("specs", ""),
            "colors": draft.colors or row.get("colors", ""),
            "variants": draft.variants or row.get("variants", ""),
        }
        updated_audit = {
            "id": prod_id,
            "sku": updated_row.get("sku", ""),
            "name": updated_row["name"],
            "cloudinary_folder": entry.get("folder", ""),
            "photos_used": len(urls),
            "status": status,
            "confidence_score": check.confidence_score,
            "reason": check.reason,
        }
        updated_entry = {
            **entry,
            "title": f"{prod_id} — {updated_row['name']} [{status} | {check.confidence_score}%]",
            "urls": urls,
            "old_urls": list(urls),
            "row": updated_row,
        }
        upsert_item_results(prod_id, updated_row, updated_audit, updated_entry)
        persist_checkpoint(signature)
        return

    if not raw_images:
        raise ValueError(f"No cached image bytes for {prod_id} to re-process.")

    item = process_product_group(
        client=client,
        prod_id=prod_id,
        raw_images=raw_images,
        folder=config["batch_folder"],
        defaults=defaults,
        extract_fn=extract_catalog_draft,
        audit_fn=cross_check_draft,
        image_mode=config["image_mode"],
        upload_to_cloudinary=do_cloudinary,
        run_gemini_extraction=run_gemini,
        include_batch_prefix=config["include_batch_prefix"],
    )
    new_urls = [item.row[f"image{n}"] for n in range(1, 6) if item.row.get(f"image{n}")] or urls
    updated_entry = {
        "prod_id": prod_id,
        "title": f"{prod_id} — {item.draft.name} [{item.audit['status']} | {item.audit['confidence_score']}%]",
        "folder": item.audit["cloudinary_folder"],
        "images": item.cleared_images,
        "urls": new_urls,
        "old_urls": list(new_urls),
        "row": item.row,
    }
    upsert_item_results(prod_id, item.row, item.audit, updated_entry)
    persist_checkpoint(signature)


def record_item_error(prod_id: str, group_key: str, file_keys: list[str], err_msg: str) -> None:
    st.session_state["error_rows"] = [
        e for e in st.session_state["error_rows"] if e.get("id") != prod_id
    ] + [{"id": prod_id, "group": group_key, "error": err_msg}]
    st.session_state["retry_queue"] = [
        q for q in st.session_state["retry_queue"] if q.get("prod_id") != prod_id
    ] + [{"prod_id": prod_id, "group_key": group_key, "file_keys": file_keys}]


def build_groups(files: list[Any] | None, grouping_mode: str, client: Any) -> list[tuple[str, list[Any]]]:
    if not files:
        return []
    raw_map = {file_key(f): get_file_bytes(f) for f in files}
    if grouping_mode.startswith("Filename"):
        return group_uploads(files, prefix_grouping=True)
    if grouping_mode.startswith("Visual"):
        return group_uploads_by_visual_hash(files, raw_map, max_distance=14)

    cache_key = "ai_groups|" + "|".join(f"{f.name}:{len(raw_map[file_key(f)])}" for f in files)
    if st.session_state["ai_groups_key"] != cache_key and client is not None:
        thumbs = [make_thumbnail_bytes(raw_map[file_key(f)]) for f in files]
        names = [f.name for f in files]
        try:
            clusters = group_images_with_gemini(client, thumbs, names)
            ai_grouped = [
                (f"ai_group_{idx + 1}", [files[i] for i in indices])
                for idx, indices in enumerate(clusters)
            ]
            st.session_state["ai_groups_key"] = cache_key
            st.session_state["ai_groups_val"] = ai_grouped
        except Exception as exc:
            st.warning(f"AI grouping fell back to visual hash: {exc}")
            return group_uploads_by_visual_hash(files, raw_map, max_distance=14)
    return st.session_state["ai_groups_val"] or group_uploads_by_visual_hash(files, raw_map, max_distance=14)


def _parse_prod_num(prod_id: str) -> int:
    match = re.search(r"(\d+)$", str(prod_id))
    return int(match.group(1)) if match else 0


def _worker_target(
    handle: BackgroundWorkerHandle,
    tasks: list[tuple[str, str, list[str], list[bytes]]],
    config: dict[str, Any],
) -> None:
    defaults = Defaults(
        price=config["default_price"],
        quantity=config["default_qty"],
        sales_percent=config["default_sales"],
    )
    client = config["client"]
    batch_folder = config["batch_folder"]
    image_mode = config["image_mode"]
    do_cloudinary = config["do_cloudinary"]
    run_gemini = config["run_gemini"]
    include_batch_prefix = config["include_batch_prefix"]

    try:
        if not tasks:
            with _WORKER_LOCK:
                handle.events.append({"type": "log", "msg": "Worker started with 0 pending tasks."})
            return

        for idx, (prod_id, group_key, file_keys, raw_images) in enumerate(tasks, start=1):
            if handle.stop_event.is_set():
                handle.final_state = "stopped"
                break
            if handle.pause_event.is_set():
                handle.final_state = "paused"
                break

            with _WORKER_LOCK:
                handle.current_task = f"{prod_id} ({group_key}) [{idx}/{len(tasks)}] — cleaning/extracting"
                handle.last_heartbeat_at = time.monotonic()
                handle.events.append({
                    "type": "log",
                    "msg": f"Started {prod_id} ({group_key}) with {len(raw_images)} image(s)...",
                })

            def on_retry(attempt: int, exc: BaseException, wait_s: float) -> None:
                with _WORKER_LOCK:
                    handle.last_heartbeat_at = time.monotonic()
                    handle.events.append({
                        "type": "log",
                        "msg": f"Retry {attempt} on {prod_id} ({type(exc).__name__}); waiting {wait_s:.1f}s...",
                    })

            try:
                if not raw_images:
                    raise RuntimeError("Cached image bytes missing; re-upload the files to retry.")
                item = process_product_group(
                    client=client,
                    prod_id=prod_id,
                    raw_images=raw_images,
                    folder=batch_folder,
                    defaults=defaults,
                    extract_fn=extract_catalog_draft,
                    audit_fn=cross_check_draft,
                    image_mode=image_mode,
                    upload_to_cloudinary=do_cloudinary,
                    run_gemini_extraction=run_gemini,
                    include_batch_prefix=include_batch_prefix,
                    on_retry=on_retry,
                )
                urls = [item.row[f"image{n}"] for n in range(1, 6) if item.row.get(f"image{n}")]
                entry = {
                    "prod_id": prod_id,
                    "title": f"{prod_id} — {item.draft.name} [{item.audit['status']} | {item.audit['confidence_score']}%]",
                    "folder": item.audit["cloudinary_folder"],
                    "images": item.cleared_images,
                    "urls": urls,
                    "old_urls": list(urls),
                    "row": item.row,
                }
                with _WORKER_LOCK:
                    handle.last_heartbeat_at = time.monotonic()
                    handle.events.append({
                        "type": "success",
                        "mode": handle.mode,
                        "prod_id": prod_id,
                        "group_key": group_key,
                        "row": item.row,
                        "audit": item.audit,
                        "entry": entry,
                        "msg": f"Done: {prod_id} ({item.draft.name}) -> {item.audit['cloudinary_folder']}",
                    })
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                with _WORKER_LOCK:
                    handle.last_heartbeat_at = time.monotonic()
                    handle.events.append({
                        "type": "error",
                        "mode": handle.mode,
                        "prod_id": prod_id,
                        "group_key": group_key,
                        "file_keys": file_keys,
                        "error": err_msg,
                        "msg": f"Error on {prod_id} ({group_key}): {err_msg}",
                    })
    except Exception as exc:
        with _WORKER_LOCK:
            handle.fatal_error = f"{type(exc).__name__}: {exc}"
            handle.final_state = "stopped"
            handle.events.append({"type": "log", "msg": f"Fatal worker crash: {handle.fatal_error}"})
    finally:
        with _WORKER_LOCK:
            handle.current_task = ""
            handle.done = True


def start_background_batch(
    signature: str,
    grouped: list[tuple[str, list[Any]]],
    config: dict[str, Any],
    mode: str = "running",
) -> None:
    raw_map = st.session_state["raw_uploads"]
    tasks: list[tuple[str, str, list[str], list[bytes]]] = []

    if mode == "retrying":
        for q in st.session_state["retry_queue"]:
            keys = q["file_keys"][:5]
            imgs = [raw_map[k] for k in keys if k in raw_map]
            tasks.append((q["prod_id"], q["group_key"], keys, imgs))
    else:
        start_idx = st.session_state["next_index"]
        for i in range(start_idx, len(grouped)):
            group_key, files = grouped[i]
            prod_id = f"PRD-{i + 1:04d}"
            keys = [file_key(f) for f in files[:5]]
            imgs = [raw_map[k] for k in keys if k in raw_map]
            tasks.append((prod_id, group_key, keys, imgs))

    with _WORKER_LOCK:
        existing = _WORKERS.get(signature)
        if existing and existing.thread.is_alive():
            existing.stop_event.set()
        handle = BackgroundWorkerHandle(
            signature=signature,
            mode=mode,
            thread=threading.Thread(target=lambda: None, daemon=True),
        )
        handle.thread = threading.Thread(
            target=_worker_target,
            args=(handle, tasks, config),
            name=f"cataloger-{mode}",
            daemon=True,
        )
        _WORKERS[signature] = handle
        handle.thread.start()

    st.session_state["active_worker_sig"] = signature
    st.session_state["status_log"].append(
        f"Queued {len(tasks)} task(s) in '{mode}' mode (folder={config['batch_folder']})."
    )


def request_background_pause(signature: str) -> None:
    with _WORKER_LOCK:
        handle = _resolve_worker_handle(signature)
        if handle:
            handle.pause_event.set()


def request_background_stop(signature: str) -> None:
    with _WORKER_LOCK:
        handle = _resolve_worker_handle(signature)
        if handle:
            handle.stop_event.set()


def poll_background_batch(signature: str) -> bool:
    """Drain worker events into st.session_state. Returns True if worker is still alive."""
    with _WORKER_LOCK:
        handle = _resolve_worker_handle(signature)
        if not handle:
            if st.session_state.get("run_state") in ("running", "retrying"):
                st.session_state["run_state"] = "paused"
                st.session_state["worker_current_task"] = ""
                st.session_state["status_log"].append(
                    "No active worker found for this batch signature (likely after a server restart); click Resume."
                )
            return False
        events = list(handle.events)
        handle.events.clear()
        is_alive = handle.thread.is_alive()
        is_done = handle.done
        final_state = handle.final_state
        fatal_error = handle.fatal_error
        mode = handle.mode
        current_task = handle.current_task
        elapsed_s = max(0.0, time.monotonic() - handle.started_at)

    st.session_state["worker_current_task"] = current_task
    st.session_state["worker_elapsed_s"] = elapsed_s

    changed = False
    for ev in events:
        changed = True
        st.session_state["status_log"].append(ev["msg"])
        ev_type = ev["type"]
        if ev_type == "success":
            upsert_item_results(ev["prod_id"], ev["row"], ev["audit"], ev["entry"])
            if ev["mode"] == "running":
                st.session_state["next_index"] = max(
                    st.session_state["next_index"],
                    _parse_prod_num(ev["prod_id"]),
                )
            else:
                st.session_state["retry_queue"] = [
                    q for q in st.session_state["retry_queue"] if q.get("prod_id") != ev["prod_id"]
                ]
        elif ev_type == "error":
            record_item_error(ev["prod_id"], ev["group_key"], ev["file_keys"], ev["error"])
            if ev["mode"] == "running":
                st.session_state["next_index"] = max(
                    st.session_state["next_index"],
                    _parse_prod_num(ev["prod_id"]),
                )

    if changed:
        persist_checkpoint(signature)

    if not is_alive and (is_done or st.session_state.get("run_state") in ("running", "retrying")):
        if fatal_error:
            st.session_state["error_rows"].append({"id": "WORKER", "group": mode, "error": fatal_error})
        if mode == "retrying":
            st.session_state["retry_index"] = 0
            st.session_state["run_state"] = "done" if not st.session_state["retry_queue"] else final_state
        else:
            st.session_state["run_state"] = final_state if is_done else "paused"
        st.session_state["worker_current_task"] = ""
        st.session_state["active_worker_sig"] = ""
        persist_checkpoint(signature)
        return False

    return is_alive
