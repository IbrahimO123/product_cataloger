from cataloger.core import inbox_sync
from cataloger.ui import reset_ui
from cataloger.workers import worker_manager


def test_clear_batch_resets_screen_and_keeps_other_photos(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "done.jpg").write_bytes(b"finished photo")
    (inbox / "next.jpg").write_bytes(b"not processed yet")
    state = {
        "catalog_rows": [{"name": "x"}], "rendered_items": [{}], "upload_byte_map": {"done.jpg": b"finished photo"},
        "group_overrides_by_sig": {"s": {}}, "catalog_editor_s": 1, "price_abc": 5.0, "default_price": 9.0,
    }
    monkeypatch.setattr(reset_ui.st, "session_state", state)
    monkeypatch.setattr(inbox_sync, "INBOX_DIR", inbox)
    monkeypatch.setattr(reset_ui, "clear_checkpoint", lambda signature: None)
    manager = worker_manager.default_worker_manager
    manager._state["results"] = [{"name": "x"}]

    assert reset_ui.clear_batch("s") == 1
    assert state["catalog_rows"] == [] and state["rendered_items"] == [] and state["upload_byte_map"] == {}
    assert "catalog_editor_s" not in state and "price_abc" not in state
    assert state["default_price"] == 9.0 and state["uploader_round"] == 1
    assert manager.snapshot_state()["results"] == []
    assert (inbox / "_processed" / "done.jpg").exists() and (inbox / "next.jpg").exists()
