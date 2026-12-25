def format_whatsapp_caption(row: dict, currency_symbol: str = "₦") -> str:
    """Build a clean, copy-pasteable WhatsApp product caption from a catalog row."""
    name = str(row.get("name") or "Product").strip()
    category = str(row.get("category") or "").strip()
    price = row.get("price", 0)
    sales_percent = row.get("sales_percent", 0)
    description = str(row.get("description") or "").strip()
    specs = str(row.get("specs") or "").strip()
    colors = str(row.get("colors") or "").strip()
    variants = str(row.get("variants") or "").strip()
    urls = [str(row.get(f"image{n}") or "").strip() for n in range(1, 6)]
    urls = [u for u in urls if u]

    lines = [f"*{name}*"]
    if category:
        lines.append(f"Category: {category}")

    try:
        price_val = float(price)
        if price_val > 0:
            price_line = f"Price: {currency_symbol}{price_val:,.0f}"
            try:
                disc = float(sales_percent)
                if disc > 0:
                    discounted = price_val * (1.0 - disc / 100.0)
                    price_line += f"  *(Promo: {currency_symbol}{discounted:,.0f} — {disc:g}% off)*"
            except (TypeError, ValueError):
                pass
            lines.append(price_line)
    except (TypeError, ValueError):
        pass

    if colors:
        lines.append(f"Colors: {colors}")
    if variants:
        lines.append(f"Variants: {variants}")
    if specs:
        lines.append(f"Specs: {specs}")
    if description:
        lines.append(f"\n{description}")
    if urls:
        lines.append("\nPhotos:")
        for idx, u in enumerate(urls, start=1):
            lines.append(f"• Image {idx}: {u}")

    return "\n".join(lines).strip()


def format_all_whatsapp_captions(rows: list[dict], currency_symbol: str = "₦") -> str:
    blocks = [format_whatsapp_caption(row, currency_symbol=currency_symbol) for row in rows]
    return "\n\n" + ("\n\n" + ("─" * 24) + "\n\n").join(blocks) if blocks else ""
