from shared import database as db
from shared.llm_provider import create_provider
from agents.agent_loader.moderator import moderate_material


def generate_materials(gaps: list[dict], max_per_gap: int = 1) -> list[dict]:
    if not gaps:
        return []

    provider = create_provider()
    results = []

    subjects_seen = set()
    for gap in gaps:
        subject = gap["subject"]
        if subject in subjects_seen:
            continue
        subjects_seen.add(subject)

        topic = f"Дополнение: {gap['requirement_text']}"
        styles = ["academic", "practical"]

        for i in range(min(max_per_gap, len(styles))):
            text = provider.generate(subject, topic, style=styles[i])

            material_id = db.insert_material(
                subject=subject,
                topic=topic,
                text_content=text,
                annotation=provider.summarize(text, max_sentences=2),
                is_generated=True,
                class_type=styles[i],
            )

            moderation = moderate_material(material_id)

            results.append({
                "material_id": material_id,
                "subject": subject,
                "topic": topic,
                "style": styles[i],
                "verdict": moderation.overall_verdict,
                "compliant": moderation.compliant_count,
                "total": moderation.total_count,
            })

    return results
