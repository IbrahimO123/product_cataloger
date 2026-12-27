from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LINE_LIMIT = 300

TARGETS = [
    ROOT / "app.py",
    ROOT / "cataloger" / "workers",
    ROOT / "cataloger" / "core",
    ROOT / "cataloger" / "ui",
]

MODULES_TO_IMPORT = [
    "app",
    "cataloger.ui_state",
    "cataloger.core.group_overrides",
    "cataloger.core.fast_cloudinary",
    "cataloger.ui.group_correction_ui",
    "cataloger.workers.worker_config",
    "cataloger.workers.cloudinary_worker",
    "cataloger.workers.worker_runtime",
    "cataloger.workers.worker_manager",
]


def iter_py_files() -> list[Path]:
    files: list[Path] = []
    for target in TARGETS:
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(sorted(target.rglob("*.py")))
    # Deduplicate while preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def check_files() -> bool:
    ok = True
    print(f"{'FILE':<52} {'LINES':>6}  {'STATUS'}")
    print("-" * 76)

    for path in iter_py_files():
        rel = str(path.relative_to(ROOT))
        source = path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())

        status = "OK"
        try:
            ast.parse(source, filename=rel)
        except SyntaxError as exc:
            ok = False
            status = f"SYNTAX ERROR ({exc.lineno}: {exc.msg})"

        if line_count > LINE_LIMIT:
            ok = False
            flag = f"OVER {LINE_LIMIT}"
            status = flag if status == "OK" else f"{status}, {flag}"

        print(f"{rel:<52} {line_count:>6}  {status}")

    print("\nImport checks:")
    for mod_name in MODULES_TO_IMPORT:
        try:
            importlib.import_module(mod_name)
            print(f"  [OK]   {mod_name}")
        except Exception as exc:
            ok = False
            print(f"  [FAIL] {mod_name} -> {type(exc).__name__}: {exc}")

    return ok


if __name__ == "__main__":
    raise SystemExit(0 if check_files() else 1)
