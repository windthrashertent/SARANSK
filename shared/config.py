from dataclasses import dataclass, field
from pathlib import Path
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DatabaseConfig:
    path: str = "data/db.sqlite"

    @property
    def abs_path(self) -> Path:
        return _PROJECT_ROOT / self.path


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    dataset_path: str = "data/dataset.csv"
    models_dir: str = "data/models"

    @property
    def abs_raw_dir(self) -> Path:
        return _PROJECT_ROOT / self.raw_dir

    @property
    def abs_dataset_path(self) -> Path:
        return _PROJECT_ROOT / self.dataset_path

    @property
    def abs_models_dir(self) -> Path:
        return _PROJECT_ROOT / self.models_dir


@dataclass
class VKConfig:
    token: str = ""
    group_id: int = 0


@dataclass
class APIConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 8050


@dataclass
class LLMConfig:
    provider: str = "rule_based"


@dataclass
class AppConfig:
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    vk: VKConfig = field(default_factory=VKConfig)
    api: APIConfig = field(default_factory=APIConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


def _dict_to_config(raw: dict) -> AppConfig:
    cfg = AppConfig()
    if "database" in raw:
        cfg.database = DatabaseConfig(**raw["database"])
    if "data" in raw:
        cfg.data = DataConfig(**raw["data"])
    if "vk" in raw:
        cfg.vk = VKConfig(**raw["vk"])
    if "api" in raw:
        cfg.api = APIConfig(**raw["api"])
    if "dashboard" in raw:
        cfg.dashboard = DashboardConfig(**raw["dashboard"])
    if "llm" in raw:
        cfg.llm = LLMConfig(**raw["llm"])
    return cfg


def load_config(path: Path | str | None = None) -> AppConfig:
    if path is None:
        path = _PROJECT_ROOT / "config.yaml"
    path = Path(path)
    if not path.exists():
        return AppConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _dict_to_config(raw)


_config: AppConfig | None = None


def get_config(path: Path | str | None = None) -> AppConfig:
    global _config
    if _config is None:
        _config = load_config(path)
    return _config


def reset_config() -> None:
    global _config
    _config = None
