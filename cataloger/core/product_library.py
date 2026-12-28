"""Approved product details kept on this computer, so restocks need no new Gemini extraction."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from cataloger.core.piec_template import normalize_piec_rows, rows_without_price

LIBRARY_PATH = Path("data/piec_product_library.json")


def product_key(row: dict[str, Any]) -> str:
    text = f"{row.get('name', '')} {row.get('variants', '')}".lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def load_library(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    path = Path(path or LIBRARY_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        # Keep the damaged file for recovery instead of overwriting it on the next save.
        path.replace(path.with_suffix(".damaged.json"))
        return {}
    return data if isinstance(data, dict) else {}


def _write(library: dict[str, Any], path: Path | str | None) -> None:
    path = Path(path or LIBRARY_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(library, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temp, path)


def save_products(rows: list[Any], path: Path | str | None = None) -> int:
    """Add or update every priced, named row. Returns how many were saved."""
    library = load_library(path)
    saved = 0
    for row in normalize_piec_rows(rows):
        if not str(row["name"]).strip() or rows_without_price([row]):
            continue
        key = product_key(row)
        old = library.get(key) or {}
        entry = {k: v for k, v in row.items() if k != "id"}
        for n in range(1, 6):  # keep the old web links if this run did not upload
            slot = f"image{n}"
            if not str(entry[slot]).startswith("http") and str(old.get(slot, "")).startswith("http"):
                entry[slot] = old[slot]
        library[key] = entry
        saved += 1
    if saved:
        _write(library, path)
    return saved


def import_library(raw: bytes, path: Path | str | None = None) -> int:
    """Merge a downloaded backup back in. Raises ValueError if the file is not a library."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, dict) and v.get("name") for v in data.values()):
        raise ValueError("This is not a product library file.")
    _write({**load_library(path), **data}, path)
    return len(data)


def restock_row(entry: dict[str, Any], price: float, quantity: int) -> dict[str, Any]:
    return {**entry, "id": "", "price": price, "quantity": int(quantity)}
