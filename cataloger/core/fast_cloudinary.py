from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import threading
from typing import Callable

from PIL import Image, ImageOps


class UploadCache:
    """Thread-safe SHA-256 cache mapping normalized image bytes -> secure_url."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._urls: dict[str, str] = {}

    def get(self, digest: str) -> str | None:
        with self._lock:
            return self._urls.get(digest)

    def put(self, digest: str, url: str) -> None:
        with self._lock:
            self._urls[digest] = url


def normalize_image_bytes(
    raw_bytes: bytes,
    *,
    max_side: int = 1600,
    quality: int = 84,
) -> tuple[str, bytes]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        cleaned = buf.getvalue()
    return hashlib.sha256(cleaned).hexdigest(), cleaned


def upload_images_parallel(
    items: list[tuple[str, bytes]],
    upload_fn: Callable[[bytes, str], str],
    *,
    cache: UploadCache | None = None,
    clear_images: bool = True,
    max_workers: int = 4,
    max_side: int = 1600,
    quality: int = 84,
) -> list[dict[str, str]]:
    cache = cache or UploadCache()
    prepared: list[tuple[int, str, str, bytes]] = []
    for idx, (name, raw) in enumerate(items):
        if clear_images:
            digest, payload = normalize_image_bytes(raw, max_side=max_side, quality=quality)
        else:
            digest, payload = hashlib.sha256(raw).hexdigest(), raw
        prepared.append((idx, name, digest, payload))

    results: list[dict[str, str] | None] = [None] * len(prepared)
    pending: list[tuple[int, str, str, bytes]] = []
    for entry in prepared:
        idx, name, digest, _ = entry
        cached_url = cache.get(digest)
        if cached_url:
            results[idx] = {"name": name, "sha256": digest, "url": cached_url, "cached": "true"}
        else:
            pending.append(entry)

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(pending)))) as pool:
            futures = {
                pool.submit(upload_fn, payload, name): (idx, name, digest)
                for idx, name, digest, payload in pending
            }
            for fut in as_completed(futures):
                idx, name, digest = futures[fut]
                url = fut.result()
                cache.put(digest, url)
                results[idx] = {"name": name, "sha256": digest, "url": url, "cached": "false"}

    return [r for r in results if r is not None]
