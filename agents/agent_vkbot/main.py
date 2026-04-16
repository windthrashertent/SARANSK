from shared.config import get_config
from shared import database as db


def main() -> None:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    from agents.agent_vkbot.bot import get_bot
    b = get_bot()
    b.run_forever()


if __name__ == "__main__":
    main()
