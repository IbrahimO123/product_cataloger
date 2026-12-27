from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

DEFAULT_MEMORY = Path("data/piec_learning_memory.json")
BACKUP_DIR = Path("data/backups")


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"{path.stem}_{stamp}{path.suffix}"
    shutil.copy2(path, dest)
    return dest


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"categories": [], "color_names": [], "examples": [], "correction_notes": []}
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_view(path: Path) -> None:
    data = _load(path)
    examples = data.get("examples") or []
    notes = data.get("correction_notes") or []
    cats = data.get("categories") or []
    print(f"File: {path} (exists={path.exists()})")
    print(f"Categories ({len(cats)}): {', '.join(str(c) for c in cats)}")
    print(f"Examples ({len(examples)}):")
    for i, ex in enumerate(examples, start=1):
        name = (ex.get("final") or {}).get("name") or ex.get("group_hint") or "?"
        cat = (ex.get("final") or {}).get("category") or "?"
        print(f"  {i}. {name} [{cat}]")
    print(f"Correction notes ({len(notes)}):")
    for i, note in enumerate(notes, start=1):
        print(f"  {i}. {note}")


def cmd_prune(path: Path, keep_examples: int, keep_notes: int, remove_name: str | None) -> None:
    data = _load(path)
    backup_path = _backup(path)
    examples = list(data.get("examples") or [])
    notes = list(data.get("correction_notes") or [])

    if remove_name:
        needle = remove_name.strip().lower()
        examples = [
            e for e in examples
            if needle not in str((e.get("final") or {}).get("name") or "").lower()
        ]
        notes = [n for n in notes if needle not in str(n).lower()]

    data["examples"] = examples[-max(0, keep_examples):]
    data["correction_notes"] = notes[-max(0, keep_notes):]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Pruned {path}. Backup: {backup_path}")


def cmd_reset(path: Path) -> None:
    backup_path = _backup(path)
    fresh = {
        "categories": ["Power Banks", "Audio", "Chargers & Cables", "Phones", "Accessories"],
        "color_names": ["Black", "White", "Blue", "Red", "Green", "Gold", "Silver", "Grey"],
        "examples": [],
        "correction_notes": [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fresh, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reset {path}. Backup: {backup_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="View, prune, or reset PIEC learning memory.")
    parser.add_argument("--file", type=Path, default=DEFAULT_MEMORY)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("view")

    p_prune = sub.add_parser("prune")
    p_prune.add_argument("--keep-examples", type=int, default=15)
    p_prune.add_argument("--keep-notes", type=int, default=12)
    p_prune.add_argument("--remove-name", type=str, default=None)

    sub.add_parser("reset")

    args = parser.parse_args()
    if args.cmd == "view":
        cmd_view(args.file)
    elif args.cmd == "prune":
        cmd_prune(args.file, args.keep_examples, args.keep_notes, args.remove_name)
    elif args.cmd == "reset":
        cmd_reset(args.file)


if __name__ == "__main__":
    main()
