import argparse
import json
from pathlib import Path

from shared.config import get_config
from shared import database as db
from agents.agent_dataset.dataset_builder import build_dataset, save_dataset
from agents.agent_dataset.feature_analysis import analyze_features, describe_dataset
from agents.agent_dataset.linker import link_sequential_materials
from agents.agent_dataset.visualizations import (
    plot_moderation_distribution,
    plot_subjects_distribution,
    plot_text_length_histogram,
    plot_feature_importance,
)


def run_full_pipeline() -> dict:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    linked = link_sequential_materials()

    df = build_dataset()
    if df.empty:
        return {"status": "empty", "message": "Нет материалов в БД"}

    csv_path = save_dataset(df, str(cfg.data.abs_dataset_path))

    analysis = analyze_features(df)
    description = describe_dataset(df)

    reports_dir = Path(cfg.database.abs_path).parent.parent / "reports"
    plot_moderation_distribution(df, str(reports_dir / "moderation_dist.png"))
    plot_subjects_distribution(df, str(reports_dir / "subjects_dist.png"))
    plot_text_length_histogram(df, str(reports_dir / "text_length_hist.png"))
    plot_feature_importance(analysis["importance"], str(reports_dir / "feature_importance.png"))

    return {
        "status": "ok",
        "csv_path": csv_path,
        "records": len(df),
        "features": len(analysis["features"]),
        "linked_materials": linked,
        "description": description,
        "top_features": list(analysis["importance"].keys())[:5],
    }


def main():
    parser = argparse.ArgumentParser(description="Agent Dataset — формирование датасета")
    parser.add_argument("--link-only", action="store_true", help="Только связать материалы")
    parser.add_argument("--describe", action="store_true", help="Описать текущий датасет")
    args = parser.parse_args()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    if args.link_only:
        n = link_sequential_materials()
        print(f"Связано материалов: {n}")
        return

    if args.describe:
        df = build_dataset()
        print(describe_dataset(df))
        return

    result = run_full_pipeline()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
