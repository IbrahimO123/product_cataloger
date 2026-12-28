from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import os
from typing import Any, Callable

from cataloger.core.fast_cloudinary import UploadCache
from cataloger.core.piec_template import (
    format_product_id,
    prepare_studio_snap_bytes,
    slugify_folder,
    slugify_segment,
)
from cataloger.workers.worker_config import coerce_int

_CLD_KEYS = ("cloudinary_url", "cloudinary_cloud_name", "cloudinary_api_key", "cloudinary_api_secret")


def extract_raw_bytes(item: Any, byte_map: dict[str, bytes]) -> tuple[str, bytes | None]:
    name = getattr(item, "name", None) or str(item)
    if isinstance(item, (bytes, bytearray)):
        return name, bytes(item)
    if name in byte_map:
        return name, byte_map[name]
    if hasattr(item, "getvalue"):
        try:
            data = bytes(item.getvalue())
            byte_map.setdefault(name, data)
            return name, data
        except Exception:
            return name, None
    return name, None


def ensure_cloudinary_configured(cfg: dict[str, Any]) -> None:
    import cloudinary  # type: ignore

    current = cloudinary.config()
    if getattr(current, "cloud_name", None) and getattr(current, "api_key", None):
        return

    cloudinary_url = str(cfg.get("cloudinary_url") or os.getenv("CLOUDINARY_URL") or "").strip()
    if cloudinary_url:
        cloudinary.config(cloudinary_url=cloudinary_url, secure=True)
        return

    cloud_name = str(cfg.get("cloudinary_cloud_name") or os.getenv("CLOUDINARY_CLOUD_NAME") or "").strip()
    api_key = str(cfg.get("cloudinary_api_key") or os.getenv("CLOUDINARY_API_KEY") or "").strip()
    api_secret = str(cfg.get("cloudinary_api_secret") or os.getenv("CLOUDINARY_API_SECRET") or "").strip()
    if cloud_name and api_key and api_secret:
        cloudinary.config(
            cloud_name=cloud_name,
            api_key=api_key,
            api_secret=api_secret,
            secure=True,
        )


def _apply_cloudinary_studio_url(url: str, cfg: dict[str, Any]) -> str:
    """Optional Cloudinary delivery cleanup when cloudinary_bg_removal is enabled."""
    if not bool(cfg.get("cloudinary_bg_removal", False)):
        return url
    marker = "/image/upload/"
    if marker not in url:
        return url
    transform = str(cfg.get("cloudinary_bg_transform") or "e_background_removal,c_pad,w_1200,h_1200,b_white").strip()
    if not transform:
        return url
    return url.replace(marker, f"{marker}{transform}/", 1)


def build_cloudinary_upload_fn(
    cfg: dict[str, Any],
    *,
    product_id: str,
    product_name: str,
    category: str,
) -> Callable[[bytes, str, int], str]:
    custom_fn = cfg.get("cloudinary_upload_fn")
    if callable(custom_fn):
        def _custom(payload: bytes, filename: str, index: int) -> str:
            try:
                return custom_fn(payload, filename, index)  # type: ignore[misc]
            except TypeError:
                return custom_fn(payload, filename)  # type: ignore[misc]
        return _custom

    ensure_cloudinary_configured(cfg)
    base_folder = str(cfg.get("batch_folder") or "").strip()
    if not base_folder:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        base_folder = f"catalog_{stamp}"
    cat_folder = slugify_folder(category, "general")
    target_folder = f"{base_folder}/{cat_folder}"
    name_slug = slugify_segment(product_name, "product", max_len=64)

    upload_kwargs: dict[str, Any] = {
        "folder": target_folder,
        "resource_type": "image",
        "overwrite": True,
        "unique_filename": False,
        "invalidate": True,
    }
    if bool(cfg.get("cloudinary_bg_removal", False)):
        upload_kwargs["background_removal"] = str(cfg.get("cloudinary_bg_addon") or "cloudinary_ai")

    def _upload(payload: bytes, filename: str, index: int) -> str:
        import cloudinary.uploader  # type: ignore

        public_id = f"{product_id}_{name_slug}_img{index}"
        kwargs = {**upload_kwargs, "public_id": public_id}
        try:
            resp = cloudinary.uploader.upload(io.BytesIO(payload), **kwargs)
        except Exception:
            # Retry without add-on parameter if the account plan does not enable server-side bg removal
            kwargs.pop("background_removal", None)
            resp = cloudinary.uploader.upload(io.BytesIO(payload), **kwargs)
        url = resp.get("secure_url") or resp.get("url")
        if not url:
            raise RuntimeError(f"Cloudinary upload returned no URL for {filename}")
        return _apply_cloudinary_studio_url(str(url), cfg)

    return _upload


def upload_group_assets(items: list[Any], cfg: dict[str, Any]) -> list[dict[str, str]]:
    if not cfg.get("do_cloudinary"):
        return []

    byte_map = dict(cfg.get("upload_byte_map") or {})
    pairs = [(name, raw) for item in items[:5] for name, raw in [extract_raw_bytes(item, byte_map)] if raw]
    if not pairs:
        return []

    row_index = int(cfg.get("row_index") or 1)
    product_id = str(cfg.get("product_id") or format_product_id(row_index)).strip()
    ai = dict(cfg.get("ai_extraction") or {})
    product_name = str(ai.get("name") or cfg.get("group_key") or product_id).strip()
    category = str(ai.get("category") or "General").strip()

    clear_images = bool(cfg.get("clear_images", True))
    use_rembg = bool(cfg.get("use_rembg", True))
    bypass_cache = bool(cfg.get("bypass_upload_cache", False))
    rembg_model = str(cfg.get("rembg_model") or os.getenv("REMBG_MODEL") or "u2net").strip()
    max_side = coerce_int(cfg.get("max_image_side", 1600), 1600)
    quality = coerce_int(cfg.get("jpeg_quality", 92), 92)

    cache = cfg.get("upload_cache")
    cache_map = cache._entries if isinstance(cache, UploadCache) and hasattr(cache, "_entries") else {}

    upload_fn = build_cloudinary_upload_fn(
        cfg,
        product_id=product_id,
        product_name=product_name,
        category=category,
    )

    rembg_errors: list[str] = list(cfg.get("_rembg_errors") or [])
    uploads: list[dict[str, str]] = []

    for idx, (filename, raw) in enumerate(pairs, start=1):
        raw_hash = hashlib.sha256(raw).hexdigest()[:16]
        box_problems: list[str] = []
        retouch_problems: list[str] = []
        if clear_images:
            payload, snap_mode = prepare_studio_snap_bytes(
                raw,
                max_side=max_side,
                quality=quality,
                use_rembg=use_rembg,
                rembg_model=rembg_model,
                white_bg=True,
                client=cfg.get("client"),
                model_id=str(cfg.get("gemini_model") or "gemini-3.5-flash-lite"),
                problems=box_problems,
                retouch=bool(cfg.get("ai_retouch", False)),
                retouch_problems=retouch_problems,
                crop=(cfg.get("crop_by_file") or {}).get(filename),
            )
            if retouch_problems and snap_mode != "ai_retouch":
                rembg_errors.append(f"{product_id} img{idx}: kept {snap_mode}. {retouch_problems[-1]}")
            if use_rembg and not snap_mode.startswith(("ai_retouch", "rembg:", "package_crop", "manual_crop", "whole_photo")):
                rembg_errors.append(f"{product_id} img{idx} ({filename}): fell back to {snap_mode}")
            if cfg.get("client") is not None and snap_mode not in ("ai_retouch", "package_crop", "manual_crop"):
                rembg_errors.append(
                    f"{product_id} img{idx} ({filename}): box not detected, used {snap_mode}. Use 'Set crop' on the review screen. "
                    f"Reason: {'; '.join(box_problems[-3:]) or 'unknown'}"
                )
        else:
            payload, snap_mode = raw, "raw"

        digest = hashlib.sha256(payload).hexdigest()[:16]
        cache_key = f"{product_id}:{idx}:{clear_images}:{use_rembg}:{rembg_model}:{raw_hash}:{digest}"
        url = None if bypass_cache else cache_map.get(cache_key)
        if not url:
            url = upload_fn(payload, filename, idx)
            if isinstance(cache, UploadCache) and hasattr(cache, "set"):
                try:
                    cache.set(cache_key, url)
                except Exception:
                    pass
        uploads.append({"name": filename, "url": url, "snap_mode": snap_mode})

    if rembg_errors and isinstance(cfg.get("ai_errors_sink"), list):
        for err in rembg_errors:
            if err not in cfg["ai_errors_sink"]:
                cfg["ai_errors_sink"].append(err)

    return uploads
