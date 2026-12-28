from __future__ import annotations

import re
from typing import Any


def _item_name(item: Any) -> str:
    return str(getattr(item, "name", None) or item or "").strip()


def base_group_key(group_key: str) -> str:
    """Strip leading grp_XX_ prefix and any _split_YY_ suffix for stable lookup."""
    key = re.sub(r"^grp_\d+_", "", str(group_key or "").strip()).strip()
    key = re.sub(r"_split_\d+_.*$", "", key).strip()
    return key


def resolve_spec_note(
    spec_notes: dict[str, Any] | None,
    group_key: str,
    items: list[Any] | None = None,
) -> str:
    """Resolve an operator spec note, prioritizing item filenames/stems over split base keys."""
    if not isinstance(spec_notes, dict) or not spec_notes:
        return ""

    candidates: list[str] = []
    gk = str(group_key or "").strip()
    if gk:
        candidates.append(gk)

    for item in items or []:
        name = _item_name(item)
        if name:
            candidates.append(name)
            stem = re.sub(r"\.[^.]+$", "", name).strip()
            if stem:
                candidates.append(stem)

    if gk:
        stripped_prefix = re.sub(r"^grp_\d+_", "", gk).strip()
        if stripped_prefix:
            candidates.append(stripped_prefix)
        base = base_group_key(gk)
        if base:
            candidates.append(base)

    for cand in candidates:
        val = str(spec_notes.get(cand) or "").strip()
        if val:
            return val

    lowered = {
        str(k).strip().lower(): str(v).strip()
        for k, v in spec_notes.items()
        if str(v or "").strip()
    }
    for cand in candidates:
        val = lowered.get(cand.lower())
        if val:
            return val
    return ""


def _expand_split_groups(
    grouped: list[tuple[str, list[Any]]],
    split_groups: dict[str, Any],
    warnings: list[str],
) -> list[tuple[str, list[Any]]]:
    if not split_groups:
        return grouped

    normalized_rules: dict[str, list[list[str]]] = {}
    for raw_key, buckets in split_groups.items():
        if not isinstance(buckets, list):
            continue
        cleaned_buckets: list[list[str]] = []
        for bucket in buckets:
            if isinstance(bucket, (list, tuple)):
                names = [_item_name(x) for x in bucket if _item_name(x)]
                if names:
                    cleaned_buckets.append(names)
            elif _item_name(bucket):
                cleaned_buckets.append([_item_name(bucket)])
        if cleaned_buckets:
            k = str(raw_key or "").strip()
            normalized_rules[k] = cleaned_buckets
            normalized_rules.setdefault(base_group_key(k), cleaned_buckets)

    expanded: list[tuple[str, list[Any]]] = []
    matched_keys: set[str] = set()

    for group_key, items in grouped:
        rule = normalized_rules.get(group_key) or normalized_rules.get(base_group_key(group_key))
        if not rule or len(items) <= 1:
            expanded.append((group_key, list(items)))
            continue

        matched_keys.add(group_key)
        matched_keys.add(base_group_key(group_key))

        by_name: dict[str, list[Any]] = {}
        for item in items:
            by_name.setdefault(_item_name(item), []).append(item)

        used_ids: set[int] = set()
        base = base_group_key(group_key) or group_key
        split_idx = 0

        for bucket in rule:
            bucket_items: list[Any] = []
            for fname in bucket:
                for candidate in by_name.get(fname, []):
                    if id(candidate) not in used_ids:
                        bucket_items.append(candidate)
                        used_ids.add(id(candidate))
                        break
            if bucket_items:
                split_idx += 1
                stem = re.sub(r"\.[^.]+$", "", _item_name(bucket_items[0])) or f"photo_{split_idx}"
                expanded.append((f"{base}_split_{split_idx:02d}_{stem}", bucket_items))

        leftovers = [item for item in items if id(item) not in used_ids]
        for item in leftovers:
            split_idx += 1
            stem = re.sub(r"\.[^.]+$", "", _item_name(item)) or f"photo_{split_idx}"
            expanded.append((f"{base}_split_{split_idx:02d}_{stem}", [item]))

    unused = [
        k
        for k in split_groups.keys()
        if k not in matched_keys and base_group_key(k) not in matched_keys
    ]
    if unused:
        warnings.append(f"Skipped stale group split rules for: {', '.join(str(x) for x in unused)}")

    return expanded


def _apply_reassignments(
    grouped: list[tuple[str, list[Any]]],
    reassignments: dict[str, str],
    warnings: list[str],
) -> list[tuple[str, list[Any]]]:
    if not reassignments:
        return grouped

    buckets: dict[str, list[Any]] = {k: list(items) for k, items in grouped}
    order: list[str] = [k for k, _ in grouped]
    moved_count = 0

    for filename, target_group in reassignments.items():
        fname = str(filename or "").strip()
        target = str(target_group or "").strip()
        if not fname or not target:
            continue

        found_item: Any = None
        for gk in list(order):
            items = buckets.get(gk) or []
            for idx, item in enumerate(items):
                if _item_name(item) == fname:
                    found_item = items.pop(idx)
                    break
            if found_item is not None:
                break

        if found_item is None:
            warnings.append(f"Could not reassign '{fname}' -> '{target}' (file not in current batch).")
            continue

        if target not in buckets:
            buckets[target] = []
            order.append(target)
        buckets[target].append(found_item)
        moved_count += 1

    if moved_count:
        warnings.append(f"Applied {moved_count} manual photo reassignment(s).")

    return [(gk, buckets[gk]) for gk in order if buckets.get(gk)]


def move_photo(layout: list[list[str]], name: str, target: int | None) -> list[list[str]]:
    """Move a photo to product number `target` (0-based), or to a new product when None."""
    moved = [[n for n in group if n != name] for group in layout]
    if target is None:
        moved.append([name])
    else:
        moved[target].append(name)
    return [group for group in moved if group]


def make_front(layout: list[list[str]], name: str) -> list[list[str]]:
    return [sorted(group, key=lambda n: n != name) for group in layout]


def _apply_layout(grouped: list[tuple[str, list[Any]]], layout: list[list[str]]) -> list[tuple[str, list[Any]]]:
    """Rebuild products as arranged on the review screen; photos added since keep their auto group."""
    by_name = {_item_name(item): item for _key, items in grouped for item in items}
    out: list[tuple[str, list[Any]]] = []
    used: set[str] = set()
    for names in layout:
        items = [by_name[n] for n in names if n in by_name and n not in used]
        used.update(_item_name(i) for i in items)
        if items:
            out.append((re.sub(r"\.[^.]+$", "", _item_name(items[0])), items))
    for key, items in grouped:
        rest = [i for i in items if _item_name(i) not in used]
        if rest:
            out.append((key, rest))
    return out


def apply_group_overrides(
    grouped: list[tuple[str, list[Any]]],
    overrides: dict[str, Any] | None,
    *,
    byte_map: dict[str, bytes] | None = None,
) -> tuple[list[tuple[str, list[Any]]], list[str]]:
    """Apply manual group splits and reassignments cleanly, returning (grouped, warnings)."""
    _ = byte_map
    warnings: list[str] = []
    current = [(str(k), list(v or [])) for k, v in (grouped or [])]
    if not current or not isinstance(overrides, dict):
        return current, warnings

    split_groups = dict(overrides.get("split_groups") or {})
    reassignments = dict(overrides.get("reassignments") or {})

    current = _expand_split_groups(current, split_groups, warnings)
    current = _apply_reassignments(current, reassignments, warnings)
    if overrides.get("layout"):
        current = _apply_layout(current, overrides["layout"])

    reindexed: list[tuple[str, list[Any]]] = []
    for idx, (gk, items) in enumerate(current, start=1):
        if not items:
            continue
        clean_suffix = re.sub(r"^grp_\d+_", "", gk).strip() or f"product_{idx}"
        reindexed.append((f"grp_{idx:02d}_{clean_suffix}", items))

    return reindexed, warnings
