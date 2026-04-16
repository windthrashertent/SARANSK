import argparse
from pathlib import Path

from shared.config import get_config
from shared import database as db
from agents.agent_dataset.dataset_builder import build_dataset
from agents.agent_clusterer.clustering import (
    cluster_parallel,
    cluster_sequential,
    cluster_complexity,
    visualize_clusters,
    evaluate_quality,
    run_all_clustering,
)


def main():
    parser = argparse.ArgumentParser(description="Агент кластеризации материалов")
    parser.add_argument("--strategy", choices=["parallel", "sequential", "complexity", "all"],
                        default="all", help="Стратегия кластеризации")
    parser.add_argument("--n-clusters", type=int, default=3, help="Количество кластеров")
    args = parser.parse_args()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    if args.strategy == "all":
        result = run_all_clustering()
        if result["status"] != "ok":
            print(result["message"])
            return
        print(result["parallel"]["verdict"])
        print(result["sequential"]["verdict"])
        print(result["complexity"]["verdict"])
        return

    df = build_dataset()
    if df.empty or len(df) < 3:
        print("Нужно минимум 3 материала для кластеризации")
        return

    reports_dir = Path(cfg.database.abs_path).parent.parent / "reports"

    if args.strategy == "parallel":
        r = cluster_parallel(df, args.n_clusters)
    elif args.strategy == "sequential":
        r = cluster_sequential(df, args.n_clusters)
    else:
        r = cluster_complexity(df, args.n_clusters)

    print(evaluate_quality(r))
    img = visualize_clusters(
        df, r.labels,
        f"Кластеризация: {r.strategy}",
        str(reports_dir / f"cluster_{r.strategy}.png"),
    )
    if img:
        print(f"Визуализация: {img}")


if __name__ == "__main__":
    main()
