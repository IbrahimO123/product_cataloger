from __future__ import annotations

from typing import Any, Callable

from cataloger.workers.worker_config import (
    build_worker_config,
    coerce_float,
    coerce_int,
    compute_sale_price,
    parse_prod_num,
    upsert_item,
    upsert_item_results,
)
from cataloger.workers.worker_runtime import WorkerHandle, WorkerManager

default_worker_manager = WorkerManager()


def is_any_worker_alive(signature: str | None = None) -> bool:
    state = default_worker_manager.snapshot_state(signature)
    if not state.get("alive"):
        return False
    active_sig = str(state.get("signature") or "")
    return not (signature and active_sig and active_sig != str(signature))


def poll_background_batch(signature: str | None = None) -> dict[str, Any]:
    return default_worker_manager.snapshot_state(signature)


def request_background_pause(signature: str | None = None) -> bool:
    return default_worker_manager.request_pause(signature)


def request_background_stop(signature: str | None = None) -> bool:
    return default_worker_manager.request_stop(signature)


def start_background_batch(
    groups: list[tuple[str, list[Any]]] | str | None = None,
    batch_signature: str | list[tuple[str, list[Any]]] = "",
    config: dict[str, Any] | None = None,
    *,
    mode: str = "running",
    processor: Callable[[str, list[Any], dict[str, Any]], dict[str, Any]] | None = None,
    on_complete: Callable[[dict[str, Any]], None] | None = None,
) -> WorkerHandle:
    return default_worker_manager.start_batch(
        [] if groups is None else groups,
        batch_signature,
        config,
        mode=mode,
        processor=processor,
        on_complete=on_complete,
    )


__all__ = [
    "WorkerHandle",
    "WorkerManager",
    "build_worker_config",
    "coerce_float",
    "coerce_int",
    "compute_sale_price",
    "default_worker_manager",
    "is_any_worker_alive",
    "parse_prod_num",
    "poll_background_batch",
    "request_background_pause",
    "request_background_stop",
    "start_background_batch",
    "upsert_item",
    "upsert_item_results",
]
