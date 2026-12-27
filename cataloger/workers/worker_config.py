from __future__ import annotations

import re
from typing import Any

_PROD_NUM_RE = re.compile(r"(?i)(?:prod[-_ ]?|item[-_ ]?|sku[-_ ]?)?0*(\d+)$")


def coerce_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return float(default)
    try:
        return float(text)
    except ValueError:
        return float(default)


def coerce_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().replace(",", "")
    if not text:
        return int(default)
    try:
        return int(float(text))
    except ValueError:
        return int(default)


def build_worker_config(
    seed: dict[str, Any] | None = None,
    *,
    default_price: float | None = None,
    markup_pct: float | None = None,
    max_retries: int | None = None,
    clear_images: bool | None = None,
    do_cloudinary: bool | None = None,
    batch_folder: str | None = None,
    currency_code: str | None = None,
    mode: str | None = None,
    client: Any = None,
    brand_template: Any = None,
) -> dict[str, Any]:
    cfg = dict(seed or {})
    clear = (
        bool(clear_images)
        if clear_images is not None
        else bool(cfg.get("clear_images", cfg.get("do_clear_images", True)))
    )
    cfg["client"] = client if client is not None else cfg.get("client")
    cfg["brand_template"] = (
        brand_template if brand_template is not None else cfg.get("brand_template")
    )
    cfg["mode"] = (str(mode).strip() if mode is not None else str(cfg.get("mode", "running")).strip()) or "running"
    cfg["clear_images"] = clear
    cfg["do_clear_images"] = clear
    cfg["do_cloudinary"] = (
        bool(do_cloudinary) if do_cloudinary is not None else bool(cfg.get("do_cloudinary", True))
    )
    cfg["batch_folder"] = (
        str(batch_folder).strip() if batch_folder is not None else str(cfg.get("batch_folder", "catalog")).strip()
    ) or "catalog"
    cfg["currency_code"] = (
        str(currency_code).strip().upper()
        if currency_code is not None
        else str(cfg.get("currency_code", "NGN")).strip().upper()
    ) or "NGN"
    cfg["default_price"] = coerce_float(
        default_price if default_price is not None else cfg.get("default_price", 0.0), 0.0
    )
    cfg["markup_pct"] = coerce_float(
        markup_pct if markup_pct is not None else cfg.get("markup_pct", 25.0), 25.0
    )
    cfg["max_retries"] = max(
        0, coerce_int(max_retries if max_retries is not None else cfg.get("max_retries", 2), 2)
    )
    return cfg


def compute_sale_price(cost_price: Any, config: dict[str, Any] | None = None) -> float:
    cfg = build_worker_config(config)
    cost = coerce_float(cost_price, 0.0)
    if cost <= 0.0:
        return cfg["default_price"]
    return round(cost * (1.0 + cfg["markup_pct"] / 100.0), 2)


def parse_prod_num(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text:
        return default
    match = _PROD_NUM_RE.search(text)
    if match:
        return int(match.group(1))
    digits = re.findall(r"\d+", text)
    return int(digits[-1]) if digits else default


def upsert_item(
    rows: list[dict[str, Any]] | None,
    item: dict[str, Any],
    *,
    key_fields: tuple[str, ...] = ("sku", "prod_num", "id", "product_id"),
) -> list[dict[str, Any]]:
    target = rows if rows is not None else []
    payload = dict(item or {})
    if payload.get("prod_num") in (None, ""):
        derived = parse_prod_num(payload.get("sku") or payload.get("id") or payload.get("name"))
        if derived is not None:
            payload["prod_num"] = derived

    for idx, existing in enumerate(target):
        if any(
            payload.get(f) not in (None, "") and existing.get(f) == payload.get(f)
            for f in key_fields
        ):
            target[idx] = {**existing, **payload}
            return target
    target.append(payload)
    return target


def upsert_item_results(
    results: list[dict[str, Any]] | dict[str, dict[str, Any]] | None,
    items: list[dict[str, Any]] | dict[str, Any] | None,
    *,
    key_fields: tuple[str, ...] = ("sku", "prod_num", "id", "product_id"),
) -> list[dict[str, Any]]:
    if isinstance(results, dict):
        rows = [
            dict(v, sku=v.get("sku", k)) if isinstance(v, dict) else {"sku": k, "value": v}
            for k, v in results.items()
        ]
    else:
        rows = list(results) if results is not None else []

    incoming = (
        [] if items is None else [items] if isinstance(items, dict) else [r for r in items if isinstance(r, dict)]
    )
    for entry in incoming:
        upsert_item(rows, entry, key_fields=key_fields)

    if isinstance(results, list):
        results[:] = rows
    elif isinstance(results, dict):
        results.clear()
        for i, row in enumerate(rows):
            results[str(row.get("sku") or row.get("prod_num") or row.get("id") or i)] = row
    return rows
