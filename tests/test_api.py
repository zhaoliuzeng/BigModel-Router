from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from src.main import create_app


@pytest.fixture
def client():
    with patch("src.main.load_config") as mock_load:
        from src.config.schema import (
            AppConfig,
            ServerConfig,
            ModelConfig,
            RouteRule,
            RuleCondition,
        )
        mock_config = AppConfig(
            server=ServerConfig(host="127.0.0.1", port=8000),
            models={
                "text-model": ModelConfig(
                    provider="test", api_base="https://api.test.com",
                    api_key="k", model="text-1", type="text", timeout=30
                ),
                "vision-model": ModelConfig(
                    provider="test", api_base="https://api.vision.com",
                    api_key="k", model="vision-1", type="multimodal", timeout=30
                ),
            },
            rules=[
                RouteRule(
                    name="vision-rule",
                    conditions=[RuleCondition(type="content_check", field="has_image", operator="equals", value=True)],
                    target="vision-model",
                    fallback=[],
                ),
                RouteRule(
                    name="text-rule",
                    conditions=[],
                    target="text-model",
                    fallback=[],
                ),
            ],
        )
        mock_load.return_value = mock_config
        app = create_app()
        yield TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "text-model" in data["models"]
    assert "vision-model" in data["models"]


def test_list_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 2


def test_chat_completions_text_routing(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {
            "id": "test-1",
            "object": "chat.completion",
            "created": 0,
            "model": "text-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
        }

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Hello!"


def test_chat_completions_vision_routing(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {
            "id": "test-2",
            "object": "chat.completion",
            "created": 0,
            "model": "vision-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "I see a cat"}, "finish_reason": "stop"}],
        }

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]}],
            "stream": False,
        })

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "I see a cat"


def test_chat_completions_streaming(client):
    async def mock_stream(cfg, msgs):
        yield {"id": "s-1", "object": "chat.completion.chunk", "created": 0, "model": "text-1", "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}
        yield {"id": "s-1", "object": "chat.completion.chunk", "created": 0, "model": "text-1", "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]}

    with patch("src.router.invoker.invoke_model_stream") as mock_stream_patch:
        mock_stream_patch.return_value = mock_stream(None, None)

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        })

        assert response.status_code == 200
        lines = response.text.strip().split("\n\n")
        assert len(lines) == 3
        assert "Hello" in lines[0]
        assert "[DONE]" in lines[-1]


def test_chat_completions_error_handling(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.side_effect = RuntimeError("all models failed")

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })

        assert response.status_code == 500
        data = response.json()
        assert "error" in data
        assert data["error"]["message"] == "all models failed"
