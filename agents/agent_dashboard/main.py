import argparse
from agents.agent_dashboard.app import create_app, run_server


def main():
    parser = argparse.ArgumentParser(description="Аналитический дашборд")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    if args.host or args.port:
        from shared.config import get_config
        from shared import database as db
        cfg = get_config()
        db.init_db(cfg.database.abs_path)
        app = create_app()
        app.run(
            host=args.host or cfg.dashboard.host,
            port=args.port or cfg.dashboard.port,
            debug=False,
        )
    else:
        run_server()


if __name__ == "__main__":
    main()
