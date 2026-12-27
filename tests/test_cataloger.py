from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cataloger import checkpoints as checkpoints_mod
from cataloger.checkpoints import clear_checkpoint, load_checkpoint, save_checkpoint
from cataloger.core.image_pipeline import (
    compute_dhash,
    group_uploads,
    group_uploads_by_visual_hash,
    hamming_distance,
)


@dataclass
class DummyUpload:
    name: str
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)


def _make_patterned_png(mode: str, size: tuple[int, int] = (128, 128)) -> bytes:
    w, h = size
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    if mode == "red_stripes_a":
        for x in range(0, w, 16):
            draw.rectangle([x, 0, x + 7, h], fill=(220, 20, 20))
    elif mode == "red_stripes_b":
        for x in range(0, w, 16):
            draw.rectangle([x, 0, x + 7, h], fill=(222, 22, 22))
    else:
        for y in range(0, h, 16):
            draw.rectangle([0, y, w, y + 7], fill=(20, 40, 220))

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _checkpoint_dir_attr() -> str | None:
    for candidate in ("CHECKPOINT_ROOT", "CHECKPOINT_DIR", "CHECKPOINTS_DIR", "BASE_DIR"):
        if hasattr(checkpoints_mod, candidate):
            return candidate
    return None


class TestCatalogerCore(unittest.TestCase):
    def test_group_uploads_by_prefix(self) -> None:
        files = [
            DummyUpload("SKU01_front.png", b"a"),
            DummyUpload("SKU01_back.png", b"b"),
            DummyUpload("SKU02_main.png", b"c"),
        ]
        groups = group_uploads(files)
        self.assertEqual(sorted(groups.keys()), ["SKU01", "SKU02"])
        self.assertEqual(len(groups["SKU01"]), 2)

    def test_group_uploads_by_visual_hash_clusters_similar_images(self) -> None:
        raw_a = _make_patterned_png("red_stripes_a")
        raw_b = _make_patterned_png("red_stripes_b")
        raw_c = _make_patterned_png("blue_bars")

        files = [
            DummyUpload("a.png", raw_a),
            DummyUpload("b.png", raw_b),
            DummyUpload("c.png", raw_c),
        ]
        byte_map = {f"{f.name}:{f.size}": f.data for f in files}

        dist_ab = hamming_distance(compute_dhash(raw_a), compute_dhash(raw_b))
        dist_ac = hamming_distance(compute_dhash(raw_a), compute_dhash(raw_c))
        self.assertLessEqual(dist_ab, dist_ac)

        threshold = dist_ab if dist_ac > dist_ab else 14
        clusters = group_uploads_by_visual_hash(files, byte_map, max_distance=threshold)
        self.assertGreaterEqual(len(clusters), 1)
        if dist_ac > dist_ab:
            self.assertEqual(len(clusters), 2)

    def test_checkpoint_save_load_and_clear(self) -> None:
        attr = _checkpoint_dir_attr()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            if attr:
                with patch.object(checkpoints_mod, attr, tmp_path):
                    save_checkpoint("sig_1", {"catalog_rows": [{"id": "PRD-1"}]})
                    loaded = load_checkpoint("sig_1")
                    self.assertIsNotNone(loaded)
                    clear_checkpoint("sig_1")
                    self.assertIsNone(load_checkpoint("sig_1"))
            else:
                cwd = Path.cwd()
                try:
                    os.chdir(tmp_path)
                    save_checkpoint("sig_1", {"catalog_rows": [{"id": "PRD-1"}]})
                    loaded = load_checkpoint("sig_1")
                    self.assertIsNotNone(loaded)
                    clear_checkpoint("sig_1")
                    self.assertIsNone(load_checkpoint("sig_1"))
                finally:
                    os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
