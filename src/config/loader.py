import os
import re
from pathlib import Path

import yaml

from .schema import AppConfig

_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env(value: str) -> str:
    def _replacer(match: re.Match) -> str:
        return os.environ.get(match.group(1), "")

    return _ENV_VAR_PATTERN.sub(_replacer, value)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    for model_data in raw.get("models", {}).values():
        if "api_key" in model_data:
            model_data["api_key"] = _resolve_env(model_data["api_key"])

    return AppConfig(**raw)
