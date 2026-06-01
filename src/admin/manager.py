import shutil
from pathlib import Path

import yaml

from src.config.schema import AppConfig, ModelConfig
from src.router.engine import RouterEngine


class ConfigManager:
    def __init__(self, config_path: Path, engine: RouterEngine):
        self._config_path = config_path
        self._engine = engine

    def list_models(self) -> dict[str, ModelConfig]:
        config = self._load_config()
        return config.models

    def add_model(self, key: str, cfg: ModelConfig) -> None:
        config = self._load_config()
        if key in config.models:
            raise ValueError(f"model key '{key}' already exists")
        config.models[key] = cfg
        self._backup_and_write(config)

    def update_model(self, key: str, cfg: ModelConfig) -> None:
        config = self._load_config()
        if key not in config.models:
            raise ValueError(f"model key '{key}' not found")
        config.models[key] = cfg
        self._backup_and_write(config)

    def delete_model(self, key: str) -> None:
        config = self._load_config()
        if key not in config.models:
            raise ValueError(f"model key '{key}' not found")
        del config.models[key]
        self._backup_and_write(config)

    def _load_config(self) -> AppConfig:
        with open(self._config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return AppConfig(**raw)

    def _backup_and_write(self, config: AppConfig) -> None:
        bak_path = self._config_path.with_suffix(".yaml.bak")
        shutil.copy2(self._config_path, bak_path)

        raw: dict = {"server": config.server.model_dump(), "models": {}, "rules": []}
        for key, cfg in config.models.items():
            raw["models"][key] = cfg.model_dump()
        for rule in config.rules:
            raw["rules"].append(rule.model_dump())

        with open(self._config_path, "w", encoding="utf-8") as f:
            yaml.dump(raw, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

        self._engine.reload(config)
