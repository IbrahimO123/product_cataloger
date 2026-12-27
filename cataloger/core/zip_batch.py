from io import BytesIO
from pathlib import Path
import posixpath
import zipfile

from cataloger.core.inbox_sync import SUPPORTED_IMAGE_EXTS, StagedUpload, _normalize_filename


def extract_zip_to_staged_uploads(zip_bytes: bytes, max_files: int = 500) -> list[StagedUpload]:
    """Extract a ZIP archive into StagedUpload items, using parent folders as group prefixes."""
    staged: list[StagedUpload] = []
    with zipfile.ZipFile(BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = posixpath.normpath(info.filename.replace("\\", "/"))
            if norm.startswith("../") or norm.startswith("/") or "__MACOSX" in norm:
                continue
            path_obj = Path(norm)
            ext = path_obj.suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTS:
                continue

            parts = [p for p in path_obj.parts if p not in (".", "")]
            if len(parts) >= 2:
                folder_prefix = _normalize_filename(parts[-2], fallback_ext="").rstrip(".")
                clean_name = _normalize_filename(f"{folder_prefix}_{path_obj.stem}", fallback_ext=ext)
            else:
                clean_name = _normalize_filename(path_obj.name, fallback_ext=ext)

            data = zf.read(info)
            src_key = f"zip:{norm}:{len(data)}"
            staged.append(StagedUpload(source_key=src_key, filename=clean_name, data=data))
            if len(staged) >= max_files:
                break
    return staged
