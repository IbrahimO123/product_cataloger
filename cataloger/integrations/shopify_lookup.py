import re
from typing import Any, Callable


def _next_page_url(link_header: str) -> str:
    if not link_header:
        return ""
    match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return match.group(1).strip() if match else ""


def find_shopify_product_by_sku(
    base_url: str,
    headers: dict[str, str],
    sku: str,
    get_json: Callable[[str, dict[str, str], Any], tuple[Any, dict[str, str]]],
    max_pages: int = 25,
) -> dict[str, Any] | None:
    """Paginate Shopify Admin products API to locate a product matching SKU."""
    target = (sku or "").strip().lower()
    if not target:
        return None

    url = f"{base_url.rstrip('/')}/admin/api/2025-01/products.json?limit=250"
    for _ in range(max_pages):
        payload, resp_headers = get_json(url, headers, None)
        products = payload.get("products") if isinstance(payload, dict) else []
        for product in products or []:
            variants = product.get("variants") or []
            if any(str(v.get("sku") or "").strip().lower() == target for v in variants):
                return product
        link = resp_headers.get("Link") or resp_headers.get("link") or ""
        url = _next_page_url(link)
        if not url:
            break
    return None
