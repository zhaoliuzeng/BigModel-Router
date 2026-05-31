from typing import Any, AsyncIterator

from src.config.schema import AppConfig
from src.router.detector import ContentDetector
from src.router.matcher import RuleMatcher
from src.router.invoker import ModelInvoker


class RouterEngine:
    def __init__(self, config: AppConfig):
        self._detector = ContentDetector()
        self._matcher = RuleMatcher(config.rules)
        self._invoker = ModelInvoker(config.models)

    async def route(
        self,
        messages: list[dict[str, Any]],
        stream: bool = False,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        features = self._detector.extract_features(messages)
        target, fallback = self._matcher.match(features)
        if stream:
            return self._invoker.invoke_stream(target, fallback, messages)
        return await self._invoker.invoke_sync(target, fallback, messages)
