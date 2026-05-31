import os
import tempfile
from src.config.loader import load_config


def test_load_config_resolves_env_vars():
    yaml_content = """
server:
  port: 9000

models:
  test-model:
    provider: test
    api_base: "https://api.test.com/v1"
    api_key: "${TEST_API_KEY}"
    model: "test-model-v1"
    type: text

rules: []
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    os.environ["TEST_API_KEY"] = "sk-secret-123"

    try:
        config = load_config(tmp_path)
        assert config.server.port == 9000
        assert config.models["test-model"].api_key == "sk-secret-123"
        assert config.models["test-model"].api_base == "https://api.test.com/v1"
        assert config.models["test-model"].model == "test-model-v1"
    finally:
        os.unlink(tmp_path)
        del os.environ["TEST_API_KEY"]


def test_load_config_default_values():
    yaml_content = """
models:
  minimal:
    provider: mini
    api_base: "https://api.example.com"
    api_key: "no-env-var"
    model: "mini"
    type: text
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert config.server.host == "0.0.0.0"
        assert config.server.port == 8000
        assert config.server.default_model == "auto"
        assert config.rules == []
    finally:
        os.unlink(tmp_path)


def test_load_config_with_rules():
    yaml_content = """
models:
  m1:
    provider: p1
    api_base: "https://api.p1.com"
    api_key: "k1"
    model: "m1"
    type: text

rules:
  - name: "rule-1"
    conditions:
      - type: content_check
        field: has_image
        operator: equals
        value: true
    target: m1
    fallback: []
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert len(config.rules) == 1
        assert config.rules[0].name == "rule-1"
        assert config.rules[0].conditions[0].field == "has_image"
        assert config.rules[0].conditions[0].value == True
    finally:
        os.unlink(tmp_path)
