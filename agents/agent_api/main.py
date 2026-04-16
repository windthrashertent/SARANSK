from shared.config import get_config


def main() -> None:
    import uvicorn
    cfg = get_config()
    uvicorn.run(
        "agents.agent_api.app:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
