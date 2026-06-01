import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.admin.manager import ConfigManager
from src.config.schema import AppConfig, ModelConfig
from src.router.engine import RouterEngine


SAMPLE_YAML = """
server:
  host: "0.0.0.0"
  port: 8000

models:
  m1:
    provider: p1
    api_base: "https://api.p1.com"
    api_key: "k1"
    model: "m1-model"
    type: text
    timeout: 30

rules: []
"""


def _write_temp_yaml(content: str) -> str:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    tmp.write(content)
    tmp.close()
    return tmp.name


class TestConfigManager:
    def test_list_models(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)
            models = mgr.list_models()
            assert "m1" in models
            assert models["m1"].provider == "p1"
        finally:
            os.unlink(path)

    def test_add_model(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            new_cfg = ModelConfig(
                provider="p2",
                api_base="https://api.p2.com",
                api_key="k2",
                model="m2-model",
                type="multimodal",
                timeout=120,
            )
            mgr.add_model("m2", new_cfg)
            assert "m2" in mgr.list_models()
            assert mgr.list_models()["m2"].type == "multimodal"

            bak_path = Path(path).with_suffix(".yaml.bak")
            assert bak_path.exists()
        finally:
            os.unlink(path)
            bak = Path(path).with_suffix(".yaml.bak")
            if bak.exists():
                os.unlink(bak)

    def test_add_model_duplicate_key_raises(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            new_cfg = ModelConfig(
                provider="p2",
                api_base="https://api.p2.com",
                api_key="k2",
                model="m2-model",
                type="text",
                timeout=30,
            )
            with pytest.raises(ValueError, match="already exists"):
                mgr.add_model("m1", new_cfg)
        finally:
            os.unlink(path)

    def test_update_model(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            updated = ModelConfig(
                provider="p1-updated",
                api_base="https://api.new.com",
                api_key="new-key",
                model="new-model",
                type="multimodal",
                timeout=90,
            )
            mgr.update_model("m1", updated)
            m = mgr.list_models()["m1"]
            assert m.provider == "p1-updated"
            assert m.timeout == 90
        finally:
            os.unlink(path)
            bak = Path(path).with_suffix(".yaml.bak")
            if bak.exists():
                os.unlink(bak)

    def test_update_model_missing_key_raises(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            cfg = ModelConfig(
                provider="x",
                api_base="https://x.com",
                api_key="x",
                model="x",
                type="text",
            )
            with pytest.raises(ValueError, match="not found"):
                mgr.update_model("nonexistent", cfg)
        finally:
            os.unlink(path)

    def test_delete_model(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            mgr.delete_model("m1")
            assert "m1" not in mgr.list_models()
        finally:
            os.unlink(path)
            bak = Path(path).with_suffix(".yaml.bak")
            if bak.exists():
                os.unlink(bak)

    def test_delete_model_missing_key_raises(self):
        path = _write_temp_yaml(SAMPLE_YAML)
        try:
            config = AppConfig(**yaml.safe_load(open(path, encoding="utf-8")))
            engine = RouterEngine(config)
            mgr = ConfigManager(Path(path), engine)

            with pytest.raises(ValueError, match="not found"):
                mgr.delete_model("nonexistent")
        finally:
            os.unlink(path)
