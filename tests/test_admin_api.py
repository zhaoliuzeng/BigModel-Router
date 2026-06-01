import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.config.schema import (
    AppConfig,
    ModelConfig,
    ServerConfig,
)
from src.main import create_app


SAMPLE_YAML = """
server:
  host: "127.0.0.1"
  port: 8000

models:
  text-model:
    provider: test
    api_base: "https://api.test.com"
    api_key: "k"
    model: "text-1"
    type: text
    timeout: 30

rules: []
"""


@pytest.fixture
def client():
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    tmp.write(SAMPLE_YAML)
    tmp.close()
    tmp_path = Path(tmp.name)

    with patch("src.main.CONFIG_PATH", tmp_path), patch("src.main.load_config") as mock_load:
        mock_config = AppConfig(
            server=ServerConfig(host="127.0.0.1", port=8000),
            models={
                "text-model": ModelConfig(
                    provider="test",
                    api_base="https://api.test.com",
                    api_key="k",
                    model="text-1",
                    type="text",
                    timeout=30,
                ),
            },
            rules=[],
        )
        mock_load.return_value = mock_config
        app = create_app()
        yield TestClient(app)

    os.unlink(tmp_path)
    bak = tmp_path.with_suffix(".yaml.bak")
    if bak.exists():
        os.unlink(bak)


class TestAdminModelsAPI:
    def test_list_models(self, client):
        response = client.get("/admin/api/models")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert "text-model" in data["models"]

    def test_add_model(self, client):
        payload = {
            "provider": "new-provider",
            "api_base": "https://api.new.com",
            "api_key": "sk-new",
            "model": "new-model",
            "type": "multimodal",
            "timeout": 120,
        }
        response = client.post("/admin/api/models/new-model", json=payload)
        assert response.status_code == 201

    def test_add_duplicate_model_fails(self, client):
        payload = {
            "provider": "dup",
            "api_base": "https://api.dup.com",
            "api_key": "k",
            "model": "dup",
            "type": "text",
        }
        client.post("/admin/api/models/dup-model", json=payload)
        response = client.post("/admin/api/models/dup-model", json=payload)
        assert response.status_code == 409

    def test_update_model(self, client):
        payload = {
            "provider": "updated",
            "api_base": "https://api.updated.com",
            "api_key": "sk-updated",
            "model": "updated-model",
            "type": "multimodal",
            "timeout": 90,
        }
        response = client.put("/admin/api/models/text-model", json=payload)
        assert response.status_code == 200

    def test_update_nonexistent_model_fails(self, client):
        payload = {
            "provider": "x",
            "api_base": "https://x.com",
            "api_key": "x",
            "model": "x",
            "type": "text",
        }
        response = client.put("/admin/api/models/nonexistent", json=payload)
        assert response.status_code == 404

    def test_delete_model(self, client):
        client.post(
            "/admin/api/models/to-delete",
            json={
                "provider": "td",
                "api_base": "https://td.com",
                "api_key": "k",
                "model": "td",
                "type": "text",
            },
        )
        response = client.delete("/admin/api/models/to-delete")
        assert response.status_code == 200

    def test_delete_nonexistent_model_fails(self, client):
        response = client.delete("/admin/api/models/nonexistent")
        assert response.status_code == 404

    def test_add_model_invalid_type(self, client):
        payload = {
            "provider": "bad",
            "api_base": "https://bad.com",
            "api_key": "k",
            "model": "bad",
            "type": "invalid_type",
        }
        response = client.post("/admin/api/models/bad-model", json=payload)
        assert response.status_code == 422

    def test_admin_page_served(self, client):
        response = client.get("/admin")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
