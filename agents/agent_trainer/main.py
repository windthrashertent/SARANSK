import argparse

from shared.config import get_config
from shared import database as db
from agents.agent_trainer.trainer import (
    train_parallel_model,
    train_sequential_model,
    train_complexity_model,
    train_all,
)


def main():
    parser = argparse.ArgumentParser(description="Агент обучения моделей")
    parser.add_argument("--model", choices=["parallel", "sequential", "complexity", "all"],
                        default="all", help="Какую модель обучить")
    args = parser.parse_args()

    cfg = get_config()
    db.init_db(cfg.database.abs_path)

    if args.model == "all":
        result = train_all()
        print(result["justification"])
        for name, m in result["models"].items():
            print(f"  {name}: {m}")
        return

    trainers = {
        "parallel": train_parallel_model,
        "sequential": train_sequential_model,
        "complexity": train_complexity_model,
    }
    r = trainers[args.model]()
    if r:
        print(f"{r['model_name']} v{r['version']}: {r['metrics']}")
    else:
        print("Недостаточно данных для обучения")


if __name__ == "__main__":
    main()
