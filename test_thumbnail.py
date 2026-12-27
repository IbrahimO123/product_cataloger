from io import BytesIO
from pathlib import Path
import sys
import unittest

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cataloger.core.image_pipeline import make_thumbnail_bytes


def _make_exif_rotated_png(size: tuple[int, int] = (1200, 600)) -> bytes:
    """Create a wide PNG tagged with EXIF orientation 6 (90° CW -> tall after transpose)."""
    img = Image.new("RGB", size, (30, 120, 220))
    exif = img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = BytesIO()
    img.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


def _make_rgba_png(size: tuple[int, int] = (400, 400)) -> bytes:
    """Create an RGBA PNG with a transparent left half and opaque red right half."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(size[0] // 2, size[0]):
        for y in range(size[1]):
            img.putpixel((x, y), (220, 20, 20, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestMakeThumbnailBytes(unittest.TestCase):
    def test_preserves_exif_orientation_and_respects_max_size(self) -> None:
        raw = _make_exif_rotated_png((1200, 600))
        thumb_bytes = make_thumbnail_bytes(raw, max_size=(240, 240), quality=85)

        with Image.open(BytesIO(thumb_bytes)) as thumb:
            self.assertEqual(thumb.format, "JPEG")
            self.assertEqual(thumb.mode, "RGB")
            w, h = thumb.size
            self.assertLessEqual(w, 240)
            self.assertLessEqual(h, 240)
            # After EXIF transpose of 1200x600 with orientation 6, height > width.
            self.assertGreater(h, w)
            # Confirm no lingering EXIF rotation tag forces another transpose.
            transposed = ImageOps.exif_transpose(thumb.copy())
            self.assertEqual(transposed.size, (w, h))

    def test_composites_rgba_to_rgb_with_white_background(self) -> None:
        raw = _make_rgba_png((400, 400))
        thumb_bytes = make_thumbnail_bytes(raw, max_size=(160, 160), quality=90)

        with Image.open(BytesIO(thumb_bytes)) as thumb:
            self.assertEqual(thumb.format, "JPEG")
            self.assertEqual(thumb.mode, "RGB")
            self.assertLessEqual(thumb.width, 160)
            self.assertLessEqual(thumb.height, 160)
            # Transparent left half should composite onto white (~255, 255, 255).
            left_px = thumb.getpixel((10, thumb.height // 2))
            self.assertGreater(left_px[0], 235)
            self.assertGreater(left_px[1], 235)
            self.assertGreater(left_px[2], 235)


if __name__ == "__main__":
    unittest.main()
