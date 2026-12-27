from typing import Any


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or str(val).strip() == "":
            return default
        return float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return default


def round_price(amount: float, step: float = 500.0) -> float:
    if step <= 0:
        return round(amount, 2)
    return float(round(amount / step) * step)


def compute_margin_pct(cost: float, price: float) -> float:
    if price <= 0:
        return 0.0
    return round(((price - cost) / price) * 100.0, 2)


def apply_pricing_rules(
    rows: list[dict[str, Any]],
    markup_pct: float = 25.0,
    round_step: float = 500.0,
    sale_discount_pct: float = 0.0,
    overwrite_existing_price: bool = False,
) -> list[dict[str, Any]]:
    """Populate cost_price, price, sales_percent, and margin_pct across catalog rows."""
    updated: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        cost = _to_float(item.get("cost_price"), default=_to_float(item.get("price"), 0.0))
        current_price = _to_float(item.get("price"), 0.0)

        if overwrite_existing_price or current_price <= 0:
            raw_price = cost * (1.0 + markup_pct / 100.0)
            new_price = round_price(raw_price, step=round_step)
        else:
            new_price = current_price

        item["cost_price"] = round(cost, 2)
        item["price"] = new_price
        if sale_discount_pct > 0:
            item["sales_percent"] = round(sale_discount_pct, 2)
        item["margin_pct"] = compute_margin_pct(cost, new_price)
        updated.append(item)
    return updated
