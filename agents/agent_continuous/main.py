import argparse

from shared.config import get_config
from shared import database as db
from agents.agent_continuous.continuous import (
    check_and_retrain,
    retrain_all_if_needed,
    retrain_from_scratch,
    get_model_history,
)


def main():
    parser = argparse.ArgumentParser(description="Агент непрерывного обучения")
    parser.add_argument("--action", choices=["check", "retrain", "scratch", "history"],
                        default="check", help="Действие")
    parser.add_argument("--model", default="parallel_model", help="Имя модели")
    args = parser.parse_args()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    if args.action == "check":
        result = check_and_retrain()
        print(result)
    elif args.action == "retrain":
        result = retrain_all_if_needed()
        for name, r in result.items():
            print(f"{name}: {r}")
    elif args.action == "scratch":
        targets = {
            "parallel_model": "cluster_parallel",
            "sequential_model": "cluster_sequential",
            "complexity_model": "complexity_level",
        }
        target = targets.get(args.model, "cluster_parallel")
        result = retrain_from_scratch(args.model, target)
        print(result)
    elif args.action == "history":
        history = get_model_history(args.model)
        for h in history:
            print(f"v{h['version']}: {h['metrics']}")


if __name__ == "__main__":
    main()
