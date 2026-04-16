import tempfile
from pathlib import Path

from shared.config import load_config, AppConfig, reset_config, get_config


def test_load_config_defaults():
    cfg = load_config(path="nonexistent_path_12345.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.database.path == "data/db.sqlite"
    assert cfg.api.port == 8000
    assert cfg.llm.provider == "rule_based"


def test_load_config_from_yaml():
    content = """
database:
  path: custom/test.db
api:
  port: 9999
vk:
  token: test_token
  group_id: 42
"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8",
    ) as f:
        f.write(content)
        f.flush()
        cfg = load_config(f.name)

    assert cfg.database.path == "custom/test.db"
    assert cfg.api.port == 9999
    assert cfg.vk.token == "test_token"
    assert cfg.vk.group_id == 42
    assert cfg.data.raw_dir == "data/raw"

    Path(f.name).unlink()


def test_get_config_singleton():
    reset_config()
    cfg1 = get_config(path="nonexistent_path_12345.yaml")
    cfg2 = get_config()
    assert cfg1 is cfg2
    reset_config()


def test_abs_paths():
    cfg = load_config(path="nonexistent_path_12345.yaml")
    assert cfg.database.abs_path.name == "db.sqlite"
    assert cfg.data.abs_raw_dir.name == "raw"
    assert cfg.data.abs_dataset_path.name == "dataset.csv"
    assert cfg.data.abs_models_dir.name == "models"
