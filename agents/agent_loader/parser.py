from pathlib import Path

import docx
import fitz
from pptx import Presentation
from bs4 import BeautifulSoup

from agents.agent_loader.media_analyzer import (
    is_image,
    is_video,
    analyze_image_file,
    analyze_image_bytes,
    analyze_video_file,
    describe_embedded_media,
)


def parse_file(file_path: Path | str) -> dict:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()

    if is_image(file_path):
        desc = analyze_image_file(file_path)
        return {
            "text": desc,
            "media_descriptions": [desc],
            "file_type": ext.lstrip("."),
            "file_name": file_path.name,
        }

    if is_video(file_path):
        desc = analyze_video_file(file_path)
        return {
            "text": desc,
            "media_descriptions": [desc],
            "file_type": ext.lstrip("."),
            "file_name": file_path.name,
        }

    parsers = {
        ".docx": _parse_docx,
        ".pdf": _parse_pdf,
        ".pptx": _parse_pptx,
        ".html": _parse_html,
        ".htm": _parse_html,
        ".txt": _parse_txt,
    }

    parser = parsers.get(ext)
    if parser is None:
        raise ValueError(f"Unsupported file type: {ext}")

    text, media = parser(file_path)
    enriched_media = describe_embedded_media(media, file_path)
    return {
        "text": text.strip(),
        "media_descriptions": enriched_media,
        "file_type": ext.lstrip("."),
        "file_name": file_path.name,
    }


def _parse_docx(path: Path) -> tuple[str, list[str]]:
    doc = docx.Document(str(path))
    paragraphs = []
    media = []
    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                blob = rel.target_part.blob
                desc = analyze_image_bytes(blob, rel.target_ref)
                media.append(desc)
            except Exception:
                media.append(f"image: {rel.target_ref}")

    return "\n".join(paragraphs), media


def _parse_pdf(path: Path) -> tuple[str, list[str]]:
    doc = fitz.open(str(path))
    pages = []
    media = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append(text.strip())
        images = page.get_images(full=True)
        for img in images:
            try:
                xref = img[0]
                img_data = doc.extract_image(xref)
                desc = analyze_image_bytes(
                    img_data["image"],
                    f"page_{page_num + 1}_xref_{xref}.{img_data.get('ext', 'png')}",
                )
                media.append(desc)
            except Exception:
                media.append(f"image: page {page_num + 1}, xref {img[0]}")
    doc.close()
    return "\n".join(pages), media


def _parse_pptx(path: Path) -> tuple[str, list[str]]:
    prs = Presentation(str(path))
    slides_text = []
    media = []
    for slide_num, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if shape.shape_type == 13:
                media.append(f"image: slide {slide_num}, {shape.name}")
        if parts:
            slides_text.append("\n".join(parts))
    return "\n\n".join(slides_text), media


def _parse_html(path: Path) -> tuple[str, list[str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    media = []
    for img in soup.find_all("img"):
        src = img.get("src", "")
        alt = img.get("alt", "")
        media.append(f"image: {alt or src}")
    text = soup.get_text(separator="\n", strip=True)
    return text, media


def _parse_txt(path: Path) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text, []
