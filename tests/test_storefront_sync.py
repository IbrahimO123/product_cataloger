import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cataloger.integrations.shopify_lookup import find_shopify_product_by_sku
from cataloger.integrations.storefront_sync import (
    StorefrontConfig,
    _build_headers,
    run_storefront_sync,
)
from cataloger.integrations.sync_audit_log import (
    append_sync_audit_entry,
    load_recent_sync_audit,
)


class TestShopifyPagination(unittest.TestCase):
    def test_finds_sku_across_link_headers(self) -> None:
        pages = {
            "https://shop.myshopify.com/admin/api/2025-01/products.json?limit=250": (
                {"products": [{"id": 101, "variants": [{"sku": "OTHER-1"}]}]},
                {
                    "Link": (
                        '<https://shop.myshopify.com/admin/api/2025-01/products.json?limit=250&page_info=abc>; '
                        'rel="next"'
                    )
                },
            ),
            "https://shop.myshopify.com/admin/api/2025-01/products.json?limit=250&page_info=abc": (
                {"products": [{"id": 202, "variants": [{"sku": "sku-target"}]}]},
                {},
            ),
        }
        visited: list[str] = []

        def fake_get_json(url: str, headers: dict[str, str], payload: object):
            visited.append(url)
            return pages[url]

        found = find_shopify_product_by_sku(
            base_url="https://shop.myshopify.com",
            headers={"X-Shopify-Access-Token": "shpat_test"},
            sku="SKU-TARGET",
            get_json=fake_get_json,
        )

        self.assertIsNotNone(found)
        self.assertEqual(found["id"], 202)
        self.assertEqual(len(visited), 2)

    def test_respects_max_pages_and_returns_none(self) -> None:
        calls = 0

        def always_next(url: str, headers: dict[str, str], payload: object):
            nonlocal calls
            calls += 1
            return (
                {"products": []},
                {"Link": f'<https://shop.myshopify.com/page_{calls}>; rel="next"'},
            )

        found = find_shopify_product_by_sku(
            base_url="https://shop.myshopify.com",
            headers={},
            sku="MISSING-SKU",
            get_json=always_next,
            max_pages=3,
        )

        self.assertIsNone(found)
        self.assertEqual(calls, 3)


class TestStorefrontAuthHeaders(unittest.TestCase):
    def test_woocommerce_basic_auth_header(self) -> None:
        cfg = StorefrontConfig(
            provider="woocommerce",
            base_url="https://example.com",
            api_key="ck_test_key",
            api_secret="cs_test_secret",
        )
        headers = _build_headers(cfg)
        expected_token = base64.b64encode(b"ck_test_key:cs_test_secret").decode("ascii")
        self.assertEqual(headers["Authorization"], f"Basic {expected_token}")
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_shopify_and_custom_bearer_headers(self) -> None:
        shopify_headers = _build_headers(
            StorefrontConfig(provider="shopify", base_url="https://shop.myshopify.com", api_key="tok_123")
        )
        self.assertEqual(shopify_headers["X-Shopify-Access-Token"], "tok_123")
        self.assertNotIn("Authorization", shopify_headers)

        custom_headers = _build_headers(
            StorefrontConfig(provider="custom", base_url="https://api.example.com", api_key="jwt_456")
        )
        self.assertEqual(custom_headers["Authorization"], "Bearer jwt_456")


class TestSyncAuditLogPersistence(unittest.TestCase):
    def test_append_and_load_recent_skips_corrupt_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "storefront_sync_log.jsonl"
            append_sync_audit_entry("woocommerce", "SKU-1", "create", "ok", "id=10", log_path=log_path)
            log_path.open("a", encoding="utf-8").write("{not-valid-json\n")
            append_sync_audit_entry("shopify", "SKU-2", "update", "ok", "id=20", log_path=log_path)
            append_sync_audit_entry("custom", "SKU-3", "sync", "error", "timeout", log_path=log_path)

            recent = load_recent_sync_audit(limit=2, log_path=log_path)
            self.assertEqual([r["sku"] for r in recent], ["SKU-2", "SKU-3"])
            for entry in recent:
                self.assertIn("timestamp", entry)

    def test_run_storefront_sync_writes_audit_log_on_dry_run_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "storefront_sync_log.jsonl"
            cfg = StorefrontConfig(
                provider="woocommerce",
                base_url="https://example.com",
                api_key="ck_1",
                api_secret="cs_1",
            )
            rows = [{"sku": "PHONE-01", "name": "Test Phone", "price": 1000, "quantity": 2}]

            def fake_append(provider: str, sku: str, action: str, status: str, detail: str = ""):
                return append_sync_audit_entry(provider, sku, action, status, detail, log_path=log_path)

            with (
                patch("cataloger.integrations.storefront_sync._request_json", return_value=({"id": 99}, {})),
                patch("cataloger.integrations.storefront_sync.append_sync_audit_entry", side_effect=fake_append),
            ):
                outcomes = run_storefront_sync(rows, cfg, dry_run=False, conflict_policy="skip")

            self.assertEqual(len(outcomes), 1)
            self.assertEqual(outcomes[0].status, "ok")
            lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines[0]["provider"], "woocommerce")
            self.assertEqual(lines[0]["sku"], "PHONE-01")


if __name__ == "__main__":
    unittest.main()
