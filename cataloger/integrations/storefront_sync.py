import base64
from dataclasses import dataclass
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from cataloger.integrations.shopify_lookup import find_shopify_product_by_sku
from cataloger.integrations.sync_audit_log import append_sync_audit_entry


@dataclass
class StorefrontConfig:
    provider: str
    base_url: str
    api_key: str = ""
    api_secret: str = ""
    publish_draft: bool = True
    timeout_s: float = 20.0


@dataclass
class SyncOutcome:
    sku: str
    action: str
    status: str
    detail: str = ""


def build_product_payload(row: dict[str, Any], publish_draft: bool = True) -> dict[str, Any]:
    images = [
        str(row.get(f"image{n}") or "").strip()
        for n in range(1, 6)
        if str(row.get(f"image{n}") or "").strip()
    ]
    return {
        "sku": str(row.get("sku") or row.get("id") or "").strip(),
        "name": str(row.get("name") or "").strip(),
        "category": str(row.get("category") or "Uncategorized").strip(),
        "description": str(row.get("description") or "").strip(),
        "specs": str(row.get("specs") or "").strip(),
        "colors": str(row.get("colors") or "").strip(),
        "variants": str(row.get("variants") or "").strip(),
        "price": float(row.get("price") or 0.0),
        "quantity": int(float(row.get("quantity") or 0)),
        "sales_percent": float(row.get("sales_percent") or 0.0),
        "status": "draft" if publish_draft else "publish",
        "images": images,
    }


def _build_headers(cfg: StorefrontConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if cfg.provider == "woocommerce" and cfg.api_key and cfg.api_secret:
        token = base64.b64encode(f"{cfg.api_key}:{cfg.api_secret}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {token}"
    elif cfg.provider == "shopify":
        headers["X-Shopify-Access-Token"] = cfg.api_key
    elif cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


def _request_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    method: str = "GET",
    timeout_s: float = 20.0,
) -> tuple[Any, dict[str, str]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(url=url, data=body, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw else {}
            return parsed, dict(resp.headers.items())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc


def _sync_single_row(
    payload: dict[str, Any],
    cfg: StorefrontConfig,
    headers: dict[str, str],
    conflict_policy: str,
) -> SyncOutcome:
    sku = payload["sku"]
    base = cfg.base_url.rstrip("/")

    if cfg.provider == "shopify":
        existing = find_shopify_product_by_sku(
            base_url=base,
            headers=headers,
            sku=sku,
            get_json=lambda u, h, _: _request_json(u, h, None, "GET", cfg.timeout_s),
        )
        shopify_body = {
            "product": {
                "title": payload["name"],
                "body_html": payload["description"],
                "product_type": payload["category"],
                "status": "draft" if cfg.publish_draft else "active",
                "variants": [{"sku": sku, "price": str(payload["price"]), "inventory_quantity": payload["quantity"]}],
                "images": [{"src": u} for u in payload["images"]],
            }
        }
        if existing:
            if conflict_policy == "error":
                return SyncOutcome(sku, "conflict", "error", "SKU already exists in Shopify")
            if conflict_policy == "skip":
                return SyncOutcome(sku, "skip", "skipped", "SKU already exists in Shopify")
            pid = existing["id"]
            _request_json(f"{base}/admin/api/2025-01/products/{pid}.json", headers, shopify_body, "PUT", cfg.timeout_s)
            return SyncOutcome(sku, "update", "ok", f"Updated Shopify product {pid}")
        created, _ = _request_json(f"{base}/admin/api/2025-01/products.json", headers, shopify_body, "POST", cfg.timeout_s)
        return SyncOutcome(sku, "create", "ok", f"Created id={created.get('product', {}).get('id', '')}")

    endpoint = f"{base}/wp-json/wc/v3/products" if cfg.provider == "woocommerce" else f"{base}/products"
    resp, _ = _request_json(endpoint, headers, payload, "POST", cfg.timeout_s)
    return SyncOutcome(sku, "create", "ok", f"Synced id={resp.get('id', '')}")


def run_storefront_sync(
    rows: list[dict[str, Any]],
    cfg: StorefrontConfig,
    dry_run: bool = False,
    conflict_policy: str = "skip",
) -> list[SyncOutcome]:
    headers = _build_headers(cfg)
    outcomes: list[SyncOutcome] = []
    seen_skus: set[str] = set()

    for row in rows:
        payload = build_product_payload(row, publish_draft=cfg.publish_draft)
        sku = payload["sku"]
        if not sku:
            out = SyncOutcome("", "validate", "error", "Missing SKU")
        elif sku in seen_skus and conflict_policy == "error":
            out = SyncOutcome(sku, "validate", "error", "Duplicate SKU in batch")
        elif sku in seen_skus and conflict_policy == "skip":
            out = SyncOutcome(sku, "skip", "skipped", "Duplicate SKU in batch")
        elif dry_run:
            out = SyncOutcome(sku, "dry_run", "ok", "Payload validated")
        else:
            try:
                out = _sync_single_row(payload, cfg, headers, conflict_policy)
            except Exception as exc:
                out = SyncOutcome(sku, "sync", "error", str(exc))

        seen_skus.add(sku)
        outcomes.append(out)
        if not dry_run:
            append_sync_audit_entry(cfg.provider, out.sku, out.action, out.status, out.detail)
    return outcomes
