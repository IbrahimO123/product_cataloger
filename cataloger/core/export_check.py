"""Check finished rows for gaps before they go to the store. Advice only; price is the one hard block."""
from __future__ import annotations

import re
from typing import Any

from cataloger.core.piec_template import normalize_piec_rows, rows_without_price


def check_rows(rows: list[Any]) -> list[tuple[str, list[str]]]:
    """[(product label, [problems])] for every row that needs a second look."""
    rows = normalize_piec_rows(rows)
    seen: dict[str, int] = {}
    any_uploaded = any(str(r["image1"]).startswith("http") for r in rows)
    report = []
    for number, row in enumerate(rows, start=1):
        name = str(row["name"] or "").strip()
        label = f"{number}. {name or '(unnamed)'}"
        problems = []
        if rows_without_price([row]):
            problems.append("No price.")
        if len(name.split()) < 3 or not re.search(r"\d", name):
            problems.append("Name looks incomplete: add the model, capacity or wattage.")
        specs = str(row["specs"] or "")
        if len([s for s in specs.split("|") if ":" in s]) < 3:
            problems.append("Specs are thin (fewer than 3 'Key: value' pairs).")
        is_power_bank = "power bank" in f"{name} {row['category']}".lower()
        if is_power_bank and not re.search(r"\d\s*mah", f"{name} {specs}", re.IGNORECASE):
            problems.append("Power bank with no capacity (mAh).")
        description = str(row["description"] or "").strip()
        if not description or description.endswith("product listing."):
            problems.append("No real description; the photos may not have been read.")
        images = [str(row[f"image{n}"] or "").strip() for n in range(1, 6)]
        images = [i for i in images if i]
        if len(images) < 2:
            problems.append("Only one photo: no back view." if images else "No photo.")
        if any_uploaded and any(not i.startswith("http") for i in images):
            problems.append("A photo did not upload (no web link).")
        key = re.sub(r"[^a-z0-9]", "", f"{name}{row['variants']}".lower())
        if name and key in seen:
            problems.append(f"Same name and variant as row {seen[key]}: possible duplicate.")
        seen.setdefault(key, number)
        if problems:
            report.append((label, problems))
    return report
