from dataclasses import dataclass
import io
import json
from PIL import Image
import pytest

from cataloger.checkpoints import clear_checkpoint, load_checkpoint, save_checkpoint
from cataloger.image_pipeline import group_uploads, group_uploads_by_visual_hash
import cataloger.checkpoints as checkpoints_mod
import cataloger.ui_state as ui_state_mod


@dataclass
class DummyUpload:
    name: str
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)

    def read(self) -> bytes:
        return self.data

    def getvalue(self) -> bytes:
        return self.data


def _make_solid_png(color: tuple[int, int, int], size: tuple[int, int] = (120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_group_uploads_by_prefix_and_angles():
    files = [
        DummyUpload("phone_front.png", b"1"),
        DummyUpload("phone_back.png", b"2"),
        DummyUpload("charger_1.png", b"3"),
        DummyUpload("charger_2.png", b"4"),
    ]
    grouped = group_uploads(files, prefix_grouping=True)
    as_dict = {key: [f.name for f in members] for key, members in grouped}

    assert as_dict["phone"] == ["phone_front.png", "phone_back.png"]
    assert as_dict["charger"] == ["charger_1.png", "charger_2.png"]


def test_group_uploads_by_visual_hash_clusters_similar_images():
    red_a = _make_solid_png((220, 20, 20))
    red_b = _make_solid_png((222, 22, 22))
    blue = _make_solid_png((20, 40, 220))

    files = [
        DummyUpload("a.png", red_a),
        DummyUpload("b.png", red_b),
        DummyUpload("c.png", blue),
    ]
    byte_map = {f"{f.name}:{f.size}": f.data for f in files}

    clusters = group_uploads_by_visual_hash(files, byte_map, max_distance=14)
    assert len(clusters) == 2
    assert [f.name for f in clusters[0][1]] == ["a.png", "b.png"]
    assert [f.name for f in clusters[1][1]] == ["c.png"]


def test_checkpoint_save_load_and_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints_mod, "CHECKPOINT_ROOT", tmp_path)
    sig = "test-batch-signature"
    img_bytes = _make_solid_png((10, 200, 100))

    saved_path = save_checkpoint(
        sig,
        {
            "next_index": 1,
            "run_state": "paused",
            "catalog_rows": [{"id": "PRD-0001", "name": "Test Item"}],
            "audit_rows": [{"id": "PRD-0001", "status": "VERIFIED"}],
            "error_rows": [],
            "retry_queue": [],
            "retry_index": 0,
            "sheet_url": "",
            "sheet_title": "",
            "rendered_items": [
                {
                    "prod_id": "PRD-0001",
                    "title": "PRD-0001 — Test Item",
                    "folder": "batch/test",
                    "urls": ["https://example.com/1.png"],
                    "images": [img_bytes],
                    "row": {"id": "PRD-0001", "name": "Test Item"},
                }
            ],
        },
    )
    assert saved_path.exists()

    loaded = load_checkpoint(sig)
    assert loaded is not None
    assert loaded["next_index"] == 1
    assert loaded["catalog_rows"][0]["name"] == "Test Item"
    assert loaded["rendered_items"][0]["images"] == [img_bytes]

    clear_checkpoint(sig)
    assert load_checkpoint(sig) is None


def test_ui_state_restore_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints_mod, "CHECKPOINT_ROOT", tmp_path)
    fake_state: dict = {}
    monkeypatch.setattr(ui_state_mod.st, "session_state", fake_state)

    ui_state_mod.init_session_state()
    sig = "sig-restore-1"
    save_checkpoint(
        sig,
        {
            "next_index": 2,
            "run_state": "running",
            "catalog_rows": [{"id": "PRD-0001", "name": "A"}, {"id": "PRD-0002", "name": "B"}],
            "audit_rows": [],
            "error_rows": [],
            "retry_queue": [],
            "retry_index": 0,
            "sheet_url": "",
            "sheet_title": "",
            "rendered_items": [],
        },
    )

    restored = ui_state_mod.restore_checkpoint_if_available(sig, total_groups=3)
    assert restored is True
    assert fake_state["next_index"] == 2
    assert fake_state["run_state"] == "paused"
    assert json.loads(json.dumps(fake_state["catalog_rows"]))[1]["id"] == "PRD-0002"
