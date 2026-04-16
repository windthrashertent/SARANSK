from pathlib import Path

from shared import database as db
from shared.config import get_config
from agents.agent_loader.downloader import download_file
from agents.agent_loader.parser import parse_file
from agents.agent_loader.record_builder import build_record
from agents.agent_loader.moderator import moderate_material, init_default_requirements


def process_url(url: str, subject_hint: str = "", topic_hint: str = "") -> dict:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    file_path = download_file(url, cfg.data.abs_raw_dir)
    parsed = parse_file(file_path)

    record = build_record(
        text=parsed["text"],
        file_name=parsed["file_name"],
        source_url=url,
        file_type=parsed["file_type"],
        media_descriptions=parsed["media_descriptions"],
        subject_hint=subject_hint,
        topic_hint=topic_hint,
    )

    src = record.pop("source_url")
    material_id = db.upsert_material(source_url=src, **record)
    moderation = moderate_material(material_id)

    return {
        "material_id": material_id,
        "file_path": str(file_path),
        "subject": record["subject"],
        "topic": record["topic"],
        "moderation_verdict": moderation.overall_verdict,
        "compliant": moderation.compliant_count,
        "total": moderation.total_count,
    }


def process_urls(urls: list[str], subject_hint: str = "", topic_hint: str = "") -> list[dict]:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    results = []
    for url in urls:
        try:
            result = process_url(url, subject_hint, topic_hint)
            result["status"] = "ok"
            results.append(result)
        except Exception as e:
            results.append({"url": url, "status": "error", "error": str(e)})
    return results


def process_local_file(
    file_path: Path | str,
    subject_hint: str = "",
    topic_hint: str = "",
    source_url: str = "",
) -> dict:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    file_path = Path(file_path)
    parsed = parse_file(file_path)

    record = build_record(
        text=parsed["text"],
        file_name=parsed["file_name"],
        source_url=source_url or f"file://{file_path}",
        file_type=parsed["file_type"],
        media_descriptions=parsed["media_descriptions"],
        subject_hint=subject_hint,
        topic_hint=topic_hint,
    )

    src = record.pop("source_url")
    material_id = db.upsert_material(source_url=src, **record)
    moderation = moderate_material(material_id)

    return {
        "material_id": material_id,
        "file_path": str(file_path),
        "subject": record["subject"],
        "topic": record["topic"],
        "moderation_verdict": moderation.overall_verdict,
        "compliant": moderation.compliant_count,
        "total": moderation.total_count,
    }


def process_local_dir(
    dir_path: Path | str,
    subject_hint: str = "",
    extensions: set[str] | None = None,
) -> list[dict]:
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"{dir_path} is not a directory")

    allowed = extensions or {
        ".docx", ".pdf", ".pptx", ".html", ".htm", ".txt",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif", ".webp", ".svg",
        ".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm",
    }
    results = []
    for f in sorted(dir_path.iterdir()):
        if f.is_file() and f.suffix.lower() in allowed:
            try:
                result = process_local_file(f, subject_hint=subject_hint)
                result["status"] = "ok"
                results.append(result)
            except Exception as e:
                results.append({"file": str(f), "status": "error", "error": str(e)})
    return results
