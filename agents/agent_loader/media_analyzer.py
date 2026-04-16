import io
import struct
from pathlib import Path

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".svg"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}


def is_image(path: Path | str) -> bool:
    return Path(path).suffix.lower() in _IMAGE_EXTENSIONS


def is_video(path: Path | str) -> bool:
    return Path(path).suffix.lower() in _VIDEO_EXTENSIONS


def analyze_image_file(path: Path | str) -> str:
    path = Path(path)
    if not path.exists():
        return f"Изображение: {path.name} (файл не найден)"
    size_kb = path.stat().st_size / 1024
    width, height = _get_image_dimensions(path)
    dim_part = f", {width}x{height} px" if width and height else ""
    ocr_text = _try_ocr(path)
    ocr_part = f", содержит текст: «{ocr_text[:200]}»" if ocr_text else ""
    dominant = _get_dominant_info(path)
    color_part = f", {dominant}" if dominant else ""
    return (
        f"Изображение: {path.name} ({path.suffix.upper().lstrip('.')}, "
        f"{size_kb:.1f} КБ{dim_part}{color_part}{ocr_part})"
    )


def analyze_image_bytes(data: bytes, name: str = "image") -> str:
    size_kb = len(data) / 1024
    width, height = _dimensions_from_bytes(data)
    dim_part = f", {width}x{height} px" if width and height else ""
    ocr_text = _try_ocr_bytes(data)
    ocr_part = f", содержит текст: «{ocr_text[:200]}»" if ocr_text else ""
    return f"Изображение: {name} ({size_kb:.1f} КБ{dim_part}{ocr_part})"


def analyze_video_file(path: Path | str) -> str:
    path = Path(path)
    if not path.exists():
        return f"Видео: {path.name} (файл не найден)"
    size_mb = path.stat().st_size / (1024 * 1024)
    meta = _get_video_meta(path)
    duration_part = f", длительность {meta['duration']:.1f} сек" if meta.get("duration") else ""
    res_part = f", {meta['width']}x{meta['height']}" if meta.get("width") else ""
    fps_part = f", {meta['fps']:.1f} FPS" if meta.get("fps") else ""
    frames_desc = _extract_keyframe_descriptions(path)
    frames_part = f", кадры: {frames_desc}" if frames_desc else ""
    return (
        f"Видео: {path.name} ({path.suffix.upper().lstrip('.')}, "
        f"{size_mb:.1f} МБ{duration_part}{res_part}{fps_part}{frames_part})"
    )


def describe_embedded_media(
    media_entries: list[str], source_path: Path | None = None,
) -> list[str]:
    described = []
    for entry in media_entries:
        if entry.startswith("image:"):
            ref = entry[len("image:"):].strip()
            if source_path:
                img_data = _try_extract_embedded(source_path, ref)
                if img_data:
                    described.append(analyze_image_bytes(img_data, ref))
                    continue
            described.append(f"Изображение (встроенное): {ref}")
        else:
            described.append(entry)
    return described


def _get_image_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        from PIL import Image
        with Image.open(str(path)) as img:
            return img.width, img.height
    except Exception:
        return _dimensions_from_bytes(path.read_bytes())


def _dimensions_from_bytes(data: bytes) -> tuple[int | None, int | None]:
    if data[:8] == b'\x89PNG\r\n\x1a\n' and len(data) >= 24:
        w = struct.unpack('>I', data[16:20])[0]
        h = struct.unpack('>I', data[20:24])[0]
        return w, h
    if data[:2] == b'\xff\xd8':
        return _jpeg_dimensions(data)
    if data[:6] in (b'GIF87a', b'GIF89a') and len(data) >= 10:
        w = struct.unpack('<H', data[6:8])[0]
        h = struct.unpack('<H', data[8:10])[0]
        return w, h
    return None, None


def _jpeg_dimensions(data: bytes) -> tuple[int | None, int | None]:
    idx = 2
    while idx < len(data) - 1:
        if data[idx] != 0xFF:
            break
        marker = data[idx + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            if idx + 9 < len(data):
                h = struct.unpack('>H', data[idx + 5:idx + 7])[0]
                w = struct.unpack('>H', data[idx + 7:idx + 9])[0]
                return w, h
        if marker == 0xD9 or marker == 0xDA:
            break
        if idx + 3 < len(data):
            length = struct.unpack('>H', data[idx + 2:idx + 4])[0]
            idx += 2 + length
        else:
            break
    return None, None


def _get_dominant_info(path: Path) -> str:
    try:
        from PIL import Image
        with Image.open(str(path)) as img:
            img_small = img.convert("RGB").resize((50, 50))
            pixels = list(img_small.getdata())
            avg_r = sum(p[0] for p in pixels) // len(pixels)
            avg_g = sum(p[1] for p in pixels) // len(pixels)
            avg_b = sum(p[2] for p in pixels) // len(pixels)
            brightness = (avg_r + avg_g + avg_b) / 3
            if brightness > 200:
                tone = "светлый фон"
            elif brightness < 60:
                tone = "тёмный фон"
            else:
                tone = "средняя яркость"
            return f"RGB({avg_r},{avg_g},{avg_b}), {tone}"
    except Exception:
        return ""


def _try_ocr(path: Path) -> str:
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(str(path))
        text = pytesseract.image_to_string(img, lang="rus+eng")
        clean = " ".join(text.split())
        return clean if len(clean) > 5 else ""
    except Exception:
        return ""


def _try_ocr_bytes(data: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        text = pytesseract.image_to_string(img, lang="rus+eng")
        clean = " ".join(text.split())
        return clean if len(clean) > 5 else ""
    except Exception:
        return ""


def _try_extract_embedded(source_path: Path, ref: str) -> bytes | None:
    ext = source_path.suffix.lower()
    try:
        if ext == ".pdf":
            return _extract_pdf_image(source_path, ref)
        if ext == ".docx":
            return _extract_docx_image(source_path, ref)
    except Exception:
        pass
    return None


def _extract_pdf_image(path: Path, ref: str) -> bytes | None:
    import fitz
    doc = fitz.open(str(path))
    for token in ref.replace(",", " ").split():
        if token.isdigit():
            xref = int(token)
            try:
                img = doc.extract_image(xref)
                doc.close()
                return img["image"]
            except Exception:
                pass
    doc.close()
    return None


def _extract_docx_image(path: Path, ref: str) -> bytes | None:
    import docx
    doc = docx.Document(str(path))
    for rel in doc.part.rels.values():
        if "image" in rel.reltype and rel.target_ref in ref:
            return rel.target_part.blob
    return None


def _get_video_meta(path: Path) -> dict:
    meta: dict = {}
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            meta["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            meta["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            meta["fps"] = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if meta["fps"] > 0:
                meta["duration"] = frames / meta["fps"]
        cap.release()
    except Exception:
        pass
    return meta


def _extract_keyframe_descriptions(path: Path) -> str:
    parts = []
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return ""
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = [0, total // 4, total // 2, 3 * total // 4, max(total - 1, 0)]
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            brightness = frame.mean()
            if brightness > 200:
                desc = "светлый кадр"
            elif brightness < 60:
                desc = "тёмный кадр"
            else:
                desc = "кадр средней яркости"
            parts.append(f"кадр #{idx} ({w}x{h}, {desc})")
        cap.release()
    except Exception:
        pass
    return "; ".join(parts)
