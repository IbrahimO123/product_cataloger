from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

_SPEC_TOKEN_RE = re.compile(
    r"(?i)\b(\d{2,6}\s*m?ah|\d+(?:\.\d+)?\s*(?:w|wh|gb|tb|mah|inch|\")|pro|max|ultra|mini)\b"
)


def upload_id(upload: Any, index: int) -> str:
    """Stable identifier for an uploaded file or inbox path."""
    name = getattr(upload, "name", None) or str(upload)
    size = getattr(upload, "size", None)
    if size is None and isinstance(upload, (bytes, bytearray)):
        size = len(upload)
    return f"{index}:{name}:{size if size is not None else 'na'}"


def extract_spec_hints(label: str) -> set[str]:
    """Extract normalized capacity/variant tokens from text."""
    return {m.group(1).lower().replace(" ", "") for m in _SPEC_TOKEN_RE.finditer(label or "")}


@dataclass
class GroupOverrideState:
    """User corrections applied on top of automatic pre-grouping."""

    splits: dict[str, list[list[str]]] = field(default_factory=dict)
    moves: dict[str, str] = field(default_factory=dict)
    spec_notes: dict[str, str] = field(default_factory=dict)
    merge_targets: dict[str, str] = field(default_factory=dict)


def collect_capacity_warnings(
    final_groups: list[tuple[str, list[Any]]],
    spec_notes: dict[str, str],
) -> list[str]:
    """Flag groups containing conflicting battery/power capacity hints."""
    warnings: list[str] = []
    for display_key, items in final_groups:
        base_key = display_key.split(" [", 1)[0]
        note = str(spec_notes.get(base_key, "")).strip()
        names = " ".join(getattr(item, "name", str(item)) for item in items)
        hints = extract_spec_hints(f"{names} {note}")
        capacities = {h for h in hints if "mah" in h or h.endswith("wh")}
        if len(capacities) > 1:
            joined = ", ".join(sorted(capacities))
            warnings.append(
                f"Group '{display_key}' has conflicting capacity hints ({joined}) — split before running."
            )
    return warnings
