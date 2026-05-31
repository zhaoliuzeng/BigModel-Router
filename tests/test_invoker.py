from unittest.mock import AsyncMock, patch
import pytest
from src.router.invoker import ModelInvoker
from src.config.schema import ModelConfig


def make_config(provider="t", api_base="https://api.t.com", api_key="k", model="m", type="text", timeout=30):
    return ModelConfig(provider=provider, api_base=api_base, api_key=api_key, model=model, type=type, timeout=timeout)


@pytest.mark.asyncio
async def test_invoke_sync_success():
    models = {"m1": make_config(model="m1-model")}
    invoker = ModelInvoker(models)

    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {"id": "resp-1", "choices": [{"message": {"content": "hello"}}]}
        result = await invoker.invoke_sync("m1", [], [{"role": "user", "content": "hi"}])
        assert result["id"] == "resp-1"
        mock_invoke.assert_called_once()


@pytest.mark.asyncio
async def test_invoke_sync_fallback_on_primary_failure():
    models = {
        "primary": make_config(model="primary-model"),
        "fallback1": make_config(model="fallback-model"),
    }
    invoker = ModelInvoker(models)

    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.side_effect = [RuntimeError("primary down"), {"id": "fb-1", "choices": []}]
        result = await invoker.invoke_sync("primary", ["fallback1"], [{"role": "user", "content": "hi"}])
        assert result["id"] == "fb-1"


@pytest.mark.asyncio
async def test_invoke_sync_all_fail():
    models = {"m1": make_config(), "m2": make_config()}
    invoker = ModelInvoker(models)

    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.side_effect = RuntimeError("all dead")
        with pytest.raises(RuntimeError, match="all dead"):
            await invoker.invoke_sync("m1", ["m2"], [{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_invoke_sync_skips_missing_model():
    models = {"m1": make_config(model="m1-model")}
    invoker = ModelInvoker(models)

    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {"id": "r1"}
        result = await invoker.invoke_sync("m1", ["non-existent"], [{"role": "user", "content": "hi"}])
        assert result["id"] == "r1"


@pytest.mark.asyncio
async def test_invoke_stream_fallback_on_primary_failure():
    models = {
        "primary": make_config(model="primary-model"),
        "fallback1": make_config(model="fallback-model"),
    }
    invoker = ModelInvoker(models)

    async def failing_stream(cfg, msgs):
        raise RuntimeError("primary stream down")
        yield

    async def working_stream(cfg, msgs):
        yield {"choices": [{"delta": {"content": "from_fallback"}}]}

    with patch("src.router.invoker.invoke_model_stream") as mock_stream:
        mock_stream.side_effect = [failing_stream(models["primary"], []), working_stream(models["fallback1"], [])]
        chunks = []
        async for chunk in invoker.invoke_stream("primary", ["fallback1"], [{"role": "user", "content": "hi"}]):
            chunks.append(chunk)
        assert len(chunks) == 1
        assert chunks[0]["choices"][0]["delta"]["content"] == "from_fallback"
