from shared import database as db


def gap_analysis() -> list[dict]:
    materials = db.get_all_materials()
    requirements = db.get_all_requirements()

    if not materials or not requirements:
        return []

    subjects = {}
    for m in materials:
        subjects.setdefault(m["subject"], []).append(m)

    gaps = []
    for subject, mats in subjects.items():
        for req in requirements:
            compliant_count = 0
            total_count = len(mats)
            for m in mats:
                comps = db.get_compliance_for_material(m["id"])
                for c in comps:
                    if c["requirement_id"] == req["id"] and c["is_compliant"]:
                        compliant_count += 1
                        break

            ratio = compliant_count / total_count if total_count > 0 else 0
            if ratio < 0.5:
                gaps.append({
                    "subject": subject,
                    "requirement_id": req["id"],
                    "requirement_category": req["category"],
                    "requirement_text": req["requirement_text"],
                    "coverage_ratio": round(ratio, 2),
                    "missing_count": total_count - compliant_count,
                })

    gaps.sort(key=lambda g: g["coverage_ratio"])
    return gaps
