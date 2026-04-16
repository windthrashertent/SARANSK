import re

from shared.llm_provider import create_provider


def build_record(
    text: str,
    file_name: str,
    source_url: str = "",
    file_type: str = "",
    media_descriptions: list[str] | None = None,
    subject_hint: str = "",
    topic_hint: str = "",
) -> dict:
    subject = subject_hint or _extract_subject(text, file_name)
    topic = topic_hint or _extract_topic(text, file_name)
    provider = create_provider()
    annotation = provider.summarize(text, max_sentences=3)

    return {
        "subject": subject,
        "topic": topic,
        "text_content": text,
        "annotation": annotation,
        "source_url": source_url,
        "file_type": file_type,
        "media_descriptions": media_descriptions or [],
    }


def _extract_subject(text: str, file_name: str) -> str:
    patterns = [
        r'[Дд]исциплин[аеыу]\s*[:\-«"]\s*(.+?)[\s»"\n]',
        r'[Пп]редмет\s*[:\-«"]\s*(.+?)[\s»"\n]',
        r'[Кк]урс\s*[:\-«"]\s*(.+?)[\s»"\n]',
    ]
    for pattern in patterns:
        match = re.search(pattern, text[:2000])
        if match:
            return match.group(1).strip().rstrip('.,;:')

    lines = text.strip().split('\n')
    for line in lines[:10]:
        line = line.strip()
        if 10 < len(line) < 100 and not line.endswith('.'):
            return line
    return _clean_filename(file_name)


def _extract_topic(text: str, file_name: str) -> str:
    patterns = [
        r'[Тт]ема\s*[:\-«"№]\s*(.+?)[\s»"\n]',
        r'[Нн]азвание\s*[:\-«"]\s*(.+?)[\s»"\n]',
        r'[Зз]аголовок\s*[:\-«"]\s*(.+?)[\s»"\n]',
    ]
    for pattern in patterns:
        match = re.search(pattern, text[:2000])
        if match:
            return match.group(1).strip().rstrip('.,;:')

    lines = text.strip().split('\n')
    for line in lines[:5]:
        line = line.strip()
        if 5 < len(line) < 150:
            return line
    return _clean_filename(file_name)


def _clean_filename(name: str) -> str:
    stem = re.sub(r'\.[^.]+$', '', name)
    stem = re.sub(r'[_\-]+', ' ', stem)
    stem = re.sub(r'[^\w\sа-яёА-ЯЁ]', '', stem)
    return stem.strip() or "Без названия"
