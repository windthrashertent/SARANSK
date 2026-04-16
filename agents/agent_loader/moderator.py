from pathlib import Path

from shared.llm_provider import create_provider
from shared.models import ComplianceResult, ModerationResult
from shared import database as db


DEFAULT_REQUIREMENTS = [
    ("structure", "Наличие чёткой структуры материала"),
    ("structure", "Наличие введения или вступительной части"),
    ("structure", "Наличие заключения или выводов"),
    ("content", "Соответствие содержания заявленной теме"),
    ("content", "Достаточный объём текстового содержания"),
    ("content", "Наличие примеров или иллюстраций"),
    ("content", "Корректность терминологии"),
    ("academic", "Научный или учебный стиль изложения"),
    ("academic", "Отсутствие грубых орфографических ошибок"),
    ("academic", "Наличие списка литературы или источников"),
]

_CUSTOM_REQUIREMENTS_PATH: Path | None = None


def set_requirements_file(path: Path | str | None) -> None:
    global _CUSTOM_REQUIREMENTS_PATH
    _CUSTOM_REQUIREMENTS_PATH = Path(path) if path is not None else None


def load_requirements_from_file(path: Path | str) -> list[tuple[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    reqs: list[tuple[str, str]] = []
    current_cat = "custom"
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_cat = line[1:-1].strip()
            continue
        if "|" in line:
            parts = line.split("|", 1)
            cat = parts[0].strip()
            req_text = parts[1].strip()
            if cat and req_text:
                reqs.append((cat, req_text))
                continue
        reqs.append((current_cat, line))
    return reqs


def init_default_requirements() -> list[int]:
    reqs = DEFAULT_REQUIREMENTS
    if _CUSTOM_REQUIREMENTS_PATH and _CUSTOM_REQUIREMENTS_PATH.exists():
        custom = load_requirements_from_file(_CUSTOM_REQUIREMENTS_PATH)
        if custom:
            reqs = custom
    ids = []
    for cat, text in reqs:
        rid = db.insert_requirement(cat, text)
        ids.append(rid)
    return ids


def moderate_material(material_id: int) -> ModerationResult:
    material = db.get_material(material_id)
    if material is None:
        raise ValueError(f"Material {material_id} not found")

    requirements = db.get_all_requirements()
    if not requirements:
        init_default_requirements()
        requirements = db.get_all_requirements()

    provider = create_provider()
    req_texts = [r["requirement_text"] for r in requirements]
    verdicts = provider.moderate(material["text_content"], req_texts)

    results = []
    compliant_count = 0
    for req in requirements:
        is_ok = verdicts.get(req["requirement_text"], False)
        if is_ok:
            compliant_count += 1
        detail = "Соответствует" if is_ok else "Не соответствует"
        db.set_compliance(material_id, req["id"], is_ok, detail)
        results.append(ComplianceResult(
            material_id=material_id,
            requirement_id=req["id"],
            is_compliant=is_ok,
            details=detail,
        ))

    total = len(requirements)
    ratio = compliant_count / total if total > 0 else 0
    if ratio >= 0.7:
        verdict = "approved"
    elif ratio >= 0.4:
        verdict = "needs_review"
    else:
        verdict = "rejected"

    db.update_material(material_id, moderation_verdict=verdict)

    return ModerationResult(
        material_id=material_id,
        overall_verdict=verdict,
        compliant_count=compliant_count,
        total_count=total,
        results=results,
    )
