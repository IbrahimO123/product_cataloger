from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import traceback
from typing import Any, Callable

from cataloger.core.fast_cloudinary import UploadCache
from cataloger.core.piec_template import DEFAULT_GEMINI_MODEL, extract_product_with_gemini, format_product_id
from cataloger.workers.cloudinary_worker import upload_group_assets
from cataloger.workers.worker_config import build_worker_config, coerce_float, coerce_int

_CLD_KEYS = ("cloudinary_url", "cloudinary_cloud_name", "cloudinary_api_key", "cloudinary_api_secret")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WorkerHandle:
    job_id: str
    signature: str
    thread: threading.Thread
    pause_event: threading.Event
    stop_event: threading.Event
    config: dict[str, Any]
    started_at: str

    @property
    def is_alive(self) -> bool:
        return self.thread.is_alive()


class WorkerManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: WorkerHandle | None = None
        self._state = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "mode": "running",
            "signature": "",
            "job_id": "",
            "processed": 0,
            "total": 0,
            "current_group": "",
            "current_activity": "Idle",
            "phase": "idle",
            "paused": False,
            "error": "",
            "ai_errors": [],
            "results": [],
            "updated_at": utc_now_iso(),
        }

    def snapshot_state(self, signature: str | None = None) -> dict[str, Any]:
        with self._lock:
            state = dict(self._state)
            state["results"] = list(self._state.get("results") or [])
            state["ai_errors"] = list(self._state.get("ai_errors") or [])
            alive = bool(self._active and self._active.is_alive)
            state["running"] = alive
            state["alive"] = alive
            if signature:
                state.setdefault("signature", signature)
            return state

    def reset_state(self) -> dict[str, Any]:
        with self._lock:
            if not (self._active and self._active.is_alive):
                self._state = self._idle_state()
            return self.snapshot_state()

    def request_pause(self, signature: str | None = None) -> bool:
        with self._lock:
            h = self._active
            if not (h and h.is_alive) or (signature and h.signature and h.signature != signature):
                return False
            paused = not h.pause_event.is_set()
            h.pause_event.set() if paused else h.pause_event.clear()
            self._state.update(
                paused=paused,
                status="paused" if paused else "running",
                current_activity="Paused" if paused else "Resuming batch",
                phase="paused" if paused else "running",
                updated_at=utc_now_iso(),
            )
            return True

    def request_stop(self, signature: str | None = None) -> bool:
        with self._lock:
            h = self._active
            if not (h and h.is_alive) or (signature and h.signature and h.signature != signature):
                return False
            h.stop_event.set()
            h.pause_event.clear()
            self._state.update(
                paused=False,
                status="stopping",
                current_activity="Stopping after current item",
                phase="stopping",
                updated_at=utc_now_iso(),
            )
            return True

    def _set_activity(self, group_key: str, phase: str, activity: str) -> None:
        with self._lock:
            self._state.update(
                current_group=group_key,
                phase=phase,
                current_activity=activity,
                updated_at=utc_now_iso(),
            )

    def _record_diagnostic(self, message: str) -> None:
        if not message:
            return
        with self._lock:
            errs = list(self._state.get("ai_errors") or [])
            if message not in errs:
                errs.append(message)
                self._state["ai_errors"] = errs[-25:]

    def start_batch(
        self,
        groups: list[tuple[str, list[Any]]] | str,
        batch_signature: str | list[tuple[str, list[Any]]] = "",
        config: dict[str, Any] | None = None,
        *,
        mode: str = "running",
        processor: Callable[[str, list[Any], dict[str, Any]], dict[str, Any]] | None = None,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> WorkerHandle:
        sig_raw, group_items = (
            (groups, batch_signature)
            if isinstance(groups, str) and isinstance(batch_signature, list)
            else (batch_signature, groups)
        )
        cfg = build_worker_config(config, mode=mode)
        if not isinstance(cfg.get("upload_cache"), UploadCache):
            cfg["upload_cache"] = UploadCache()
        sig = str(sig_raw or "").strip()
        job_id = f"{sig or 'batch'}-{int(datetime.now(timezone.utc).timestamp())}"
        started_at = utc_now_iso()
        pause_event, stop_event = threading.Event(), threading.Event()

        with self._lock:
            if self._active and self._active.is_alive:
                raise RuntimeError("A catalog batch worker is already running.")
            self._state = {
                **self._idle_state(),
                "status": "running",
                "mode": cfg["mode"],
                "signature": sig,
                "job_id": job_id,
                "total": len(group_items),
                "current_activity": f"Queued {len(group_items)} group(s)",
                "phase": "queued",
                "started_at": started_at,
            }
            thread = threading.Thread(
                target=self._worker_target,
                name=f"cataloger-worker-{job_id}",
                kwargs={
                    "job_id": job_id,
                    "signature": sig,
                    "groups": list(group_items),
                    "batch_signature": sig,
                    "config": cfg,
                    "pause_event": pause_event,
                    "stop_event": stop_event,
                    "processor": processor,
                    "on_complete": on_complete,
                },
                daemon=True,
            )
            handle = WorkerHandle(job_id, sig, thread, pause_event, stop_event, cfg, started_at)
            self._active = handle
            thread.start()
            return handle

    def _run_group(
        self,
        group_key: str,
        items: list[Any],
        batch_signature: str,
        cfg: dict[str, Any],
        default_price: float,
        max_retries: int,
        processor: Callable[[str, list[Any], dict[str, Any]], dict[str, Any]] | None,
        *,
        row_index: int = 1,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        skip_upload = bool(cfg.get("skip_worker_upload", False))
        product_id = format_product_id(row_index)

        for attempt in range(max_retries + 1):
            try:
                self._set_activity(
                    group_key,
                    "extracting",
                    f"Analyzing {len(items)} photo(s) with Gemini Vision for {product_id}"
                    + (f" (retry {attempt})" if attempt else ""),
                )
                ai_fields, ai_status, ai_error = extract_product_with_gemini(group_key, items, cfg)
                if ai_error:
                    self._record_diagnostic(f"{product_id} ({group_key}): {ai_error}")

                rembg_errors: list[str] = []
                if skip_upload and processor is not None:
                    uploads: list[dict[str, str]] = []
                else:
                    self._set_activity(
                        group_key,
                        "uploading",
                        f"Studio cleaning & uploading {len(items)} photo(s) for {ai_fields.get('name') or group_key}",
                    )
                    upload_cfg = {
                        **cfg,
                        "row_index": row_index,
                        "product_id": product_id,
                        "group_key": group_key,
                        "ai_extraction": ai_fields,
                        "ai_errors_sink": rembg_errors,
                    }
                    uploads = upload_group_assets(items, upload_cfg)
                    for r_err in rembg_errors:
                        self._record_diagnostic(r_err)

                self._set_activity(
                    group_key,
                    "processing",
                    f"Building catalog row for {ai_fields.get('name') or group_key}",
                )
                group_cfg = {
                    **cfg,
                    "uploaded_assets": uploads,
                    "row_index": row_index,
                    "product_id": product_id,
                    "ai_extraction": ai_fields,
                    "ai_status": ai_status,
                    "ai_error": ai_error,
                }
                payload = (
                    processor(group_key, items, group_cfg)
                    if processor is not None
                    else {
                        "id": product_id,
                        "name": ai_fields.get("name") or group_key,
                        "batch_signature": batch_signature,
                        "uploads": uploads,
                        "price": default_price,
                    }
                )
                if payload.get("price") not in ("", None):
                    payload["price"] = coerce_float(payload.get("price"), default_price)
                return payload
            except Exception as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]

    def _hydrate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        cfg = build_worker_config(config)
        cache = config.get("upload_cache")
        cfg["upload_cache"] = cache if isinstance(cache, UploadCache) else UploadCache()
        cfg["upload_byte_map"] = dict(config.get("upload_byte_map") or {})
        cfg["cloudinary_upload_fn"] = config.get("cloudinary_upload_fn")
        cfg["skip_worker_upload"] = bool(config.get("skip_worker_upload", False))
        cfg["use_rembg"] = bool(config.get("use_rembg", True))
        cfg["rembg_model"] = str(config.get("rembg_model") or "u2net").strip() or "u2net"
        cfg["bypass_upload_cache"] = bool(config.get("bypass_upload_cache", False))
        model = str(config.get("gemini_model") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        cfg["gemini_model"] = DEFAULT_GEMINI_MODEL if model.startswith("gemini-2.5") else model
        for key in _CLD_KEYS:
            if config.get(key) is not None:
                cfg[key] = config.get(key)
        return cfg

    def _worker_target(
        self,
        *,
        job_id: str,
        signature: str,
        groups: list[tuple[str, list[Any]]],
        batch_signature: str,
        config: dict[str, Any],
        pause_event: threading.Event,
        stop_event: threading.Event,
        processor: Callable[[str, list[Any], dict[str, Any]], dict[str, Any]] | None,
        on_complete: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        cfg = self._hydrate_config(config)
        default_price = coerce_float(cfg.get("default_price", 0.0), 0.0)
        max_retries = max(0, coerce_int(cfg.get("max_retries", 2), 2))
        results: list[dict[str, Any]] = []
        try:
            for idx, (group_key, items) in enumerate(groups, start=1):
                while pause_event.is_set() and not stop_event.is_set():
                    self._set_activity(group_key, "paused", f"Paused on {group_key}")
                    stop_event.wait(timeout=0.25)
                if stop_event.is_set():
                    with self._lock:
                        self._state.update(
                            status="cancelled",
                            paused=False,
                            current_activity="Batch cancelled",
                            phase="cancelled",
                            updated_at=utc_now_iso(),
                        )
                    break
                results.append(
                    self._run_group(
                        group_key,
                        items,
                        batch_signature,
                        cfg,
                        default_price,
                        max_retries,
                        processor,
                        row_index=idx,
                    )
                )
                with self._lock:
                    self._state.update(
                        processed=idx,
                        results=list(results),
                        current_group=group_key,
                        current_activity=f"Completed {group_key} ({idx}/{len(groups)})",
                        phase="completed_item",
                        updated_at=utc_now_iso(),
                    )
            with self._lock:
                if self._state.get("status") in ("running", "paused"):
                    self._state.update(
                        status="completed",
                        current_activity="Batch completed",
                        phase="completed",
                    )
                self._state.update(paused=False, results=list(results), updated_at=utc_now_iso())
        except Exception as exc:
            with self._lock:
                self._state.update(
                    status="failed",
                    paused=False,
                    error=f"{type(exc).__name__}: {exc}",
                    current_activity=f"Failed on {self._state.get('current_group') or 'batch'}",
                    phase="failed",
                    traceback=traceback.format_exc(),
                    updated_at=utc_now_iso(),
                )
        finally:
            snapshot = self.snapshot_state(signature)
            with self._lock:
                if self._active and self._active.job_id == job_id:
                    self._active = None
            if on_complete is not None:
                try:
                    on_complete(snapshot)
                except Exception:
                    pass
