import argparse
import json

from shared.config import get_config
from shared import database as db
from agents.agent_loader.moderator import init_default_requirements
from agents.agent_generator.gap_analysis import gap_analysis
from agents.agent_generator.generator import generate_materials


def run_full_pipeline() -> dict:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    gaps = gap_analysis()
    if not gaps:
        return {"status": "no_gaps", "message": "Пробелов не обнаружено", "generated": 0}

    results = generate_materials(gaps)

    return {
        "status": "ok",
        "gaps_found": len(gaps),
        "generated": len(results),
        "materials": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Agent Generator — генерация недостающих материалов"
    )
    parser.add_argument("--gaps-only", action="store_true", help="Только показать пробелы")
    args = parser.parse_args()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    if args.gaps_only:
        gaps = gap_analysis()
        print(json.dumps(gaps, ensure_ascii=False, indent=2))
        return

    result = run_full_pipeline()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
