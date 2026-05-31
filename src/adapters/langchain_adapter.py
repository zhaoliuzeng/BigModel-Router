from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config.schema import ModelConfig


def _to_langchain_messages(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    role_map: dict[str, type[BaseMessage]] = {
        "user": HumanMessage,
        "assistant": AIMessage,
        "system": SystemMessage,
    }
    result: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        cls = role_map.get(role, HumanMessage)
        result.append(cls(content=content))
    return result


def _aimessage_to_openai_response(msg: AIMessage, model: str) -> dict[str, Any]:
    return {
        "id": msg.id or "chatcmpl-unknown",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": msg.content,
            },
            "finish_reason": msg.response_metadata.get("finish_reason", "stop"),
        }],
    }


async def invoke_model(cfg: ModelConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    chat = ChatOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.api_base,
        model=cfg.model,
        timeout=cfg.timeout,
    )
    lc_messages = _to_langchain_messages(messages)
    response = await chat.ainvoke(lc_messages)
    return _aimessage_to_openai_response(response, cfg.model)


async def invoke_model_stream(
    cfg: ModelConfig,
    messages: list[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    chat = ChatOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.api_base,
        model=cfg.model,
        timeout=cfg.timeout,
        streaming=True,
    )
    lc_messages = _to_langchain_messages(messages)
    async for chunk in chat.astream(lc_messages):
        yield {
            "id": chunk.id or "chatcmpl-unknown",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": cfg.model,
            "choices": [{
                "index": 0,
                "delta": {"content": chunk.content},
                "finish_reason": None,
            }],
        }
