from io import BytesIO
import os
import re
from typing import Any
import zipfile

from PIL import Image, ImageOps


def sanitize_id(value: str) -> str:
    """Normalize a string into a safe ASCII identifier/SKU fragment."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (value or "").strip())
    return cleaned.strip("_") or "ITEM"


def build_cloudinary_folder(
    base_folder: str,
    category: str = "",
    include_batch_prefix: bool = True,
) -> str:
    """Build a normalized Cloudinary folder path."""
    parts: list[str] = []
    base = (base_folder or "catalog").strip("/")
    if include_batch_prefix and base:
        parts.append(base)
    cat = sanitize_id(category) if category else ""
    if cat and cat.lower() != "uncategorized":
        parts.append(cat)
    return "/".join(parts) or "catalog"


def _read_grayscale_pixels(image: Image.Image) -> list[int]:
    """Read grayscale pixels using Pillow 14+ get_flattened_data when available."""
    gray = ImageOps.exif_transpose(image).convert("L")
    get_flat = getattr(gray, "get_flattened_data", None)
    if callable(get_flat):
        return list(get_flat())
    return list(gray.getdata())


def compute_dhash(image_bytes: bytes, hash_size: int = 8) -> int:
    """Compute a difference hash (dHash) for near-duplicate image clustering."""
    with Image.open(BytesIO(image_bytes)) as img:
        resized = ImageOps.exif_transpose(img).convert("L").resize(
            (hash_size + 1, hash_size),
            Image.Resampling.BILINEAR,
        )
        pixels = _read_grayscale_pixels(resized)

    width = hash_size + 1
    bits = 0
    for row in range(hash_size):
        offset = row * width
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def compute_ahash(image_bytes: bytes, hash_size: int = 8) -> int:
    """Compute an average hash (aHash) from grayscale pixel values."""
    with Image.open(BytesIO(image_bytes)) as img:
        resized = ImageOps.exif_transpose(img).convert("L").resize(
            (hash_size, hash_size),
            Image.Resampling.BILINEAR,
        )
        pixels = _read_grayscale_pixels(resized)

    mean = sum(pixels) / max(1, len(pixels))
    bits = 0
    for px in pixels:
        bits = (bits << 1) | int(px >= mean)
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two integer hashes."""
    return (a ^ b).bit_count()


def clean_product_images(raw_images: list[bytes], max_size: int = 1600) -> list[bytes]:
    """Normalize EXIF orientation, convert to JPEG, and cap maximum dimension."""
    cleaned: list[bytes] = []
    for raw in raw_images:
        with Image.open(BytesIO(raw)) as img:
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", oriented.size, (255, 255, 255))
                alpha = oriented.convert("RGBA").split()[-1]
                bg.paste(oriented.convert("RGB"), mask=alpha)
                rgb = bg
            else:
                rgb = oriented.convert("RGB")
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            out = BytesIO()
            rgb.save(out, format="JPEG", quality=90, optimize=True)
            cleaned.append(out.getvalue())
    return cleaned


def rotate_image_bytes(image_bytes: bytes, angle_degrees: float) -> bytes:
    """Rotate an image by a clockwise angle in degrees and re-encode as JPEG."""
    angle = float(angle_degrees) % 360.0
    if angle == 0.0:
        return image_bytes
    with Image.open(BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", oriented.size, (255, 255, 255))
            alpha = oriented.convert("RGBA").split()[-1]
            bg.paste(oriented.convert("RGB"), mask=alpha)
            rgb = bg
        else:
            rgb = oriented.convert("RGB")
        rotated = rgb.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
        out = BytesIO()
        rotated.save(out, format="JPEG", quality=90, optimize=True)
        return out.getvalue()


def make_thumbnail_bytes(
    image_bytes: bytes,
    max_size: tuple[int, int] = (320, 320),
    quality: int = 85,
) -> bytes:
    """Create a JPEG thumbnail with EXIF orientation and alpha compositing."""
    with Image.open(BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", oriented.size, (255, 255, 255))
            alpha = oriented.convert("RGBA").split()[-1]
            bg.paste(oriented.convert("RGB"), mask=alpha)
            rgb = bg
        else:
            rgb = oriented.convert("RGB")
        rgb.thumbnail(max_size, Image.Resampling.LANCZOS)
        out = BytesIO()
        rgb.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue()


def _upload_key(upload: Any) -> str:
    name = getattr(upload, "name", "upload")
    size = getattr(upload, "size", 0)
    return f"{name}:{size}"


def group_uploads(uploads: list[Any]) -> dict[str, list[Any]]:
    """Group uploaded files by leading product/SKU prefix before '_' or '-'."""
    groups: dict[str, list[Any]] = {}
    for item in uploads:
        stem = os.path.splitext(getattr(item, "name", "item"))[0]
        prefix = re.split(r"[_-]", stem, maxsplit=1)[0].strip() or "ITEM"
        groups.setdefault(prefix, []).append(item)
    return groups


def group_uploads_by_visual_hash(
    uploads: list[Any],
    byte_map: dict[str, bytes],
    max_distance: int = 14,
) -> list[tuple[str, list[Any]]]:
    """Cluster uploads into visual groups using dHash Hamming distance."""
    clusters: list[tuple[str, int, list[Any]]] = []
    for item in uploads:
        raw = byte_map.get(_upload_key(item)) or getattr(item, "data", b"")
        if not raw:
            continue
        h = compute_dhash(raw)
        placed = False
        for idx, (label, anchor_hash, members) in enumerate(clusters):
            if hamming_distance(h, anchor_hash) <= max_distance:
                members.append(item)
                placed = True
                break
            _ = (label, idx)
        if not placed:
            label = f"visual_{len(clusters) + 1}"
            clusters.append((label, h, [item]))
    return [(label, members) for label, _, members in clusters]


def build_images_zip(items: list[tuple[str, list[bytes]]]) -> bytes:
    """Bundle per-product image byte lists into an in-memory ZIP archive."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for prefix, images in items:
            safe_prefix = sanitize_id(prefix)
            for idx, raw in enumerate(images, start=1):
                zf.writestr(f"{safe_prefix}/{safe_prefix}_{idx}.jpg", raw)
    return buf.getvalue()


def upload_cleared_image(image_bytes: bytes, public_id: str, folder: str) -> str:
    """Upload bytes to Cloudinary when configured; otherwise return a deterministic URI."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()
    if not (cloud_name and api_key and api_secret):
        return f"local://{folder.strip('/')}/{sanitize_id(public_id)}.jpg"

    import cloudinary
    import cloudinary.uploader

    cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret, secure=True)
    res = cloudinary.uploader.upload(
        BytesIO(image_bytes),
        folder=folder,
        public_id=sanitize_id(public_id),
        overwrite=True,
        resource_type="image",
    )
    return str(res.get("secure_url") or res.get("url") or "")
