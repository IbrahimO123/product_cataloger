from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest


@pytest.fixture(autouse=True)
def _clear_photo_caches():
    """Photo classifications are cached by image content; tests reuse the same images."""
    from cataloger.core import product_grouping as pg

    pg._PHOTO_VIEWS.clear()
    pg._CLASSIFY_CACHE.clear()
