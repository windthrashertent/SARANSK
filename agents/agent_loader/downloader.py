import os
import re
import hashlib
from pathlib import Path
from urllib.parse import urlparse, unquote

import requests

from shared.config import get_config

_ALLOWED_EXTENSIONS = {
    ".docx", ".pdf", ".pptx", ".html", ".htm", ".txt",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".svg",
    ".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm",
}
_MAX_FILE_SIZE = 50 * 1024 * 1024


def download_file(url: str, save_dir: Path | None = None) -> Path:
    if save_dir is None:
        save_dir = get_config().data.abs_raw_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    parsed = urlparse(url)
    filename = _extract_filename(parsed, url)
    ext = Path(filename).suffix.lower()

    if ext not in _ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Allowed: {_ALLOWED_EXTENSIONS}")

    resp = requests.get(url, timeout=30, stream=True)
    resp.raise_for_status()

    content_length = resp.headers.get("Content-Length")
    if content_length and int(content_length) > _MAX_FILE_SIZE:
        raise ValueError(f"File too large: {content_length} bytes (max {_MAX_FILE_SIZE})")

    chunks = []
    total = 0
    for chunk in resp.iter_content(chunk_size=8192):
        total += len(chunk)
        if total > _MAX_FILE_SIZE:
            raise ValueError(f"File too large during download (max {_MAX_FILE_SIZE})")
        chunks.append(chunk)

    content = b"".join(chunks)
    file_hash = hashlib.md5(content).hexdigest()[:8]
    safe_name = _sanitize_filename(filename, file_hash)
    dest = save_dir / safe_name

    dest.write_bytes(content)
    return dest


def download_files(urls: list[str], save_dir: Path | None = None) -> list[dict]:
    results = []
    for url in urls:
        try:
            path = download_file(url, save_dir)
            results.append({"url": url, "path": path, "status": "ok", "error": None})
        except Exception as e:
            results.append({"url": url, "path": None, "status": "error", "error": str(e)})
    return results


def _extract_filename(parsed, url: str) -> str:
    path_part = unquote(parsed.path)
    basename = os.path.basename(path_part)
    if basename and "." in basename:
        return basename
    content_ext = ".html"
    return f"page_{hashlib.md5(url.encode()).hexdigest()[:8]}{content_ext}"


def _sanitize_filename(filename: str, hash_prefix: str) -> str:
    stem = Path(filename).stem
    ext = Path(filename).suffix.lower()
    safe = re.sub(r'[^\w\-а-яёА-ЯЁ]', '_', stem)
    safe = re.sub(r'_+', '_', safe).strip('_')
    if not safe or len(safe) < 2:
        safe = "file"
    return f"{hash_prefix}_{safe}{ext}"
