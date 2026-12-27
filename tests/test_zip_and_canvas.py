from io import BytesIO
import zipfile
from PIL import Image

from cataloger.core.canvas_normalizer import normalize_product_canvas
from cataloger.core.zip_batch import extract_zip_to_staged_uploads


def _png_bytes(w: int = 400, h: int = 200) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (220, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


def test_zip_extraction_blocks_traversal_and_groups_folders():
    raw_png = _png_bytes()
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.png", raw_png)
        zf.writestr("PhoneCase/front.png", raw_png)
        zf.writestr("PhoneCase/notes.txt", b"ignore")

    staged = extract_zip_to_staged_uploads(buf.getvalue())
    assert len(staged) == 1
    assert staged[0].filename.startswith("PhoneCase_")


def test_normalize_product_canvas_aspect_ratio():
    out = normalize_product_canvas(_png_bytes(600, 300), aspect_ratio="1:1", target_size=800, padding_ratio=0.1)
    with Image.open(BytesIO(out)) as img:
        assert img.size == (800, 800)
