from typing import Any, AsyncIterator

from src.config.schema import AppConfig
from src.router.detector import ContentDetector
from src.router.matcher import RuleMatcher
from src.router.invoker import ModelInvoker
from src.utils.logger import log_route


class RouterEngine:
    def __init__(self, config: AppConfig):
        self._detector = ContentDetector()
        self._matcher = RuleMatcher(config.rules)
        self._invoker = ModelInvoker(config.models)

    def reload(self, config: AppConfig):
        self._matcher = RuleMatcher(config.rules)
        self._invoker = ModelInvoker(config.models)

    async def route(
        self,
        messages: list[dict[str, Any]],
        stream: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        features = self._detector.extract_features(messages)
        target, rule_name, fallback = self._matcher.match(features)
        log_route(features, target, fallback, rule_name)
        if stream:
            return self._invoker.invoke_stream(target, fallback, messages, tools, tool_choice)
        return await self._invoker.invoke_sync(target, fallback, messages, tools, tool_choice)
