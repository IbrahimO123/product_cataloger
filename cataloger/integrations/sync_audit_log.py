from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_LOG = Path(".catalog_checkpoints/storefront_sync_log.jsonl")


def append_sync_audit_entry(
    provider: str,
    sku: str,
    action: str,
    status: str,
    detail: str = "",
    log_path: Path = DEFAULT_AUDIT_LOG,
) -> dict[str, Any]:
    """Append a single storefront publish event to a JSONL audit log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "sku": sku,
        "action": action,
        "status": status,
        "detail": detail,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load_recent_sync_audit(limit: int = 100, log_path: Path = DEFAULT_AUDIT_LOG) -> list[dict[str, Any]]:
    """Read the most recent storefront sync audit rows."""
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    for raw in lines[-max(1, limit) :]:
        try:
            entries.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return entries
