from shared import database as db


def link_sequential_materials(subject: str | None = None) -> int:
    materials = db.get_all_materials()
    if subject:
        materials = [m for m in materials if m["subject"] == subject]

    materials.sort(key=lambda m: (m["subject"], m["topic"], m["id"]))

    linked_count = 0
    by_subject = {}
    for m in materials:
        by_subject.setdefault(m["subject"], []).append(m)

    for subj, mats in by_subject.items():
        for i in range(len(mats)):
            has_prev = i > 0
            has_next = i < len(mats) - 1
            prev_id = mats[i - 1]["id"] if has_prev else None
            next_id = mats[i + 1]["id"] if has_next else None

            db.update_material(
                mats[i]["id"],
                has_previous=has_prev,
                has_next=has_next,
                previous_material_id=prev_id,
                next_material_id=next_id,
            )
            if has_prev or has_next:
                linked_count += 1

    return linked_count


def get_chain(material_id: int) -> list[dict]:
    chain = []
    current = db.get_material(material_id)
    if current is None:
        return chain

    while current and current.get("previous_material_id"):
        current = db.get_material(current["previous_material_id"])

    while current:
        chain.append(current)
        next_id = current.get("next_material_id")
        if next_id:
            current = db.get_material(next_id)
        else:
            break

    return chain
