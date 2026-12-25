from io import BytesIO
import os
import re
import time
from typing import Any, Callable
import zipfile

import cloudinary
import cloudinary.uploader
from PIL import Image
from rembg import remove

OnRetry = Callable[[int, BaseException, float], None] | None
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def sanitize_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip())
    return cleaned.strip("_") or "item"


def rotate_image_bytes(image_bytes: bytes, degrees: int) -> bytes:
    """Rotate image bytes clockwise by 90, 180, or 270 degrees while preserving format."""
    deg = degrees % 360
    if deg == 0:
        return image_bytes

    with Image.open(BytesIO(image_bytes)) as img:
        orig_format = (img.format or "PNG").upper()
        # PIL rotate is counter-clockwise, so clockwise 90/180/270 maps to -90/-180/-270.
        rotated = img.rotate(-deg, expand=True)

        out = BytesIO()
        if orig_format in ("JPG", "JPEG"):
            if rotated.mode in ("RGBA", "LA", "P"):
                rotated = rotated.convert("RGB")
            rotated.save(out, format="JPEG", quality=92, optimize=True)
        elif orig_format == "WEBP":
            rotated.save(out, format="WEBP", quality=92)
        else:
            rotated.save(out, format="PNG", optimize=True)
        return out.getvalue()


def make_thumbnail_bytes(image_bytes: bytes, max_size: int = 384) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        copy = img.copy()
        if copy.mode not in ("RGB", "RGBA"):
            copy = copy.convert("RGB")
        copy.thumbnail((max_size, max_size))
        out = BytesIO()
        copy.save(out, format="JPEG", quality=82)
        return out.getvalue()


def _flatten_rgba_to_white(rgba_bytes: bytes) -> bytes:
    with Image.open(BytesIO(rgba_bytes)) as img:
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        out = BytesIO()
        composited.save(out, format="PNG", optimize=True)
        return out.getvalue()


def clean_product_image(raw_bytes: bytes) -> bytes:
    """Remove background with rembg and composite onto a pure white PNG."""
    cutout = remove(raw_bytes)
    return _flatten_rgba_to_white(cutout)


def prepare_clear_image(raw_bytes: bytes) -> bytes:
    """Normalize an already-clear image into PNG bytes (preserving transparency or white BG)."""
    with Image.open(BytesIO(raw_bytes)) as img:
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            out = BytesIO()
            rgba.save(out, format="PNG", optimize=True)
            return out.getvalue()
        rgb = img.convert("RGB")
        out = BytesIO()
        rgb.save(out, format="PNG", optimize=True)
        return out.getvalue()


def build_category_folder(
    base_folder: str,
    category: str,
    include_batch_prefix: bool = True,
) -> str:
    cat_slug = sanitize_id(category or "Uncategorized").lower()
    base_clean = (base_folder or "").strip().strip("/")
    if include_batch_prefix and base_clean:
        return f"{base_clean}/{cat_slug}"
    return cat_slug


def _ensure_cloudinary_configured() -> None:
    cfg = cloudinary.config()
    if cfg.cloud_name and cfg.api_key and cfg.api_secret:
        return
    cloudinary.config(
        cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME", ""),
        api_key=os.getenv("CLOUDINARY_API_KEY", ""),
        api_secret=os.getenv("CLOUDINARY_API_SECRET", ""),
        secure=True,
    )


def upload_cleared_image(
    image_bytes: bytes,
    public_id: str,
    folder: str,
    on_retry: OnRetry = None,
    max_attempts: int = 3,
) -> str:
    """Upload PNG/image bytes to Cloudinary with simple retry/backoff and return secure_url."""
    _ensure_cloudinary_configured()
    safe_public_id = sanitize_id(public_id)
    clean_folder = (folder or "catalog").strip("/")

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = cloudinary.uploader.upload(
                BytesIO(image_bytes),
                public_id=safe_public_id,
                folder=clean_folder,
                resource_type="image",
                overwrite=True,
            )
            url = result.get("secure_url") or result.get("url") or ""
            if not url:
                raise RuntimeError("Cloudinary upload succeeded without returning a URL.")
            return str(url)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            wait_s = float(attempt * 1.5)
            if on_retry:
                on_retry(attempt, exc, wait_s)
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def _group_key_from_name(name: str, prefix_grouping: bool = True) -> str:
    stem = re.sub(r"\.[^.]+$", "", name).strip().lower()
    if not prefix_grouping:
        return stem or "group"
    cleaned = re.sub(
        r"[\s_-]*(img|image|photo|pic|shot|view|angle|front|back|side)?[\s_-]*\d+$",
        "",
        stem,
    )
    return cleaned or stem or "group"


def group_uploads(files: list[Any], prefix_grouping: bool = True) -> list[tuple[str, list[Any]]]:
    buckets: dict[str, list[Any]] = {}
    order: list[str] = []
    for f in files:
        key = _group_key_from_name(f.name, prefix_grouping=prefix_grouping)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(f)
    return [(k, buckets[k]) for k in order]


def _dhash(image_bytes: bytes, hash_size: int = 8) -> int:
    with Image.open(BytesIO(image_bytes)) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return bits


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def group_uploads_by_visual_hash(
    files: list[Any],
    raw_map: dict[str, bytes],
    max_distance: int = 14,
) -> list[tuple[str, list[Any]]]:
    groups: list[tuple[str, list[Any], list[int]]] = []
    for idx, f in enumerate(files):
        key = f"{f.name}:{f.size}"
        data = raw_map.get(key) or f.getvalue()
        h = _dhash(data)
        placed = False
        for g_idx, (g_key, g_files, g_hashes) in enumerate(groups):
            if any(_hamming(h, gh) <= max_distance for gh in g_hashes):
                g_files.append(f)
                g_hashes.append(h)
                placed = True
                break
        if not placed:
            groups.append((f"visual_group_{idx + 1}", [f], [h]))
    return [(g_key, g_files) for g_key, g_files, _ in groups]


def build_images_zip(items: list[tuple[str, list[bytes]]]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base_name, images in items:
            safe_base = sanitize_id(base_name)
            for idx, img_bytes in enumerate(images, start=1):
                zf.writestr(f"{safe_base}/image{idx}.png", img_bytes)
    return buf.getvalue()
