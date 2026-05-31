from typing import Any, AsyncIterator

from src.adapters.langchain_adapter import invoke_model, invoke_model_stream
from src.config.schema import ModelConfig


class ModelInvoker:
    def __init__(self, model_configs: dict[str, ModelConfig]):
        self._model_configs = model_configs

    async def invoke_sync(
        self,
        model_key: str,
        fallback_keys: list[str],
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        chain = [model_key] + fallback_keys
        last_error: Exception | None = None
        for key in chain:
            cfg = self._model_configs.get(key)
            if cfg is None:
                continue
            try:
                return await invoke_model(cfg, messages)
            except Exception as e:
                last_error = e
        raise last_error or RuntimeError("all models in chain failed")

    async def invoke_stream(
        self,
        model_key: str,
        fallback_keys: list[str],
        messages: list[dict[str, Any]],
    ) -> AsyncIterator[dict[str, Any]]:
        chain = [model_key] + fallback_keys
        last_error: Exception | None = None
        for key in chain:
            cfg = self._model_configs.get(key)
            if cfg is None:
                continue
            try:
                async for chunk in invoke_model_stream(cfg, messages):
                    yield chunk
                return
            except Exception as e:
                last_error = e
        raise last_error or RuntimeError("all models in stream chain failed")
