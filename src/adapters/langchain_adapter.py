from typing import Any, AsyncIterator
import json
import re

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI

from src.config.schema import ModelConfig
from src.utils.logger import (
    log_error,
    log_prompt,
    log_response,
    log_stream_chunk,
    log_stream_end,
    log_stream_start,
)

_MODEL_SIGNATURE_PATTERN = re.compile(r"\n{0,2}由模型\s+[^\n]+\s+回复\s*$")


def _strip_model_signature(content: Any) -> Any:
    if isinstance(content, str):
        return _MODEL_SIGNATURE_PATTERN.sub("", content)
    return content


def _parse_tool_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else {}
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"value": arguments}
    return {}


def _to_langchain_messages(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    role_map: dict[str, type[BaseMessage]] = {
        "user": HumanMessage,
        "assistant": AIMessage,
        "system": SystemMessage,
        "tool": ToolMessage,
    }
    result: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = _strip_model_signature(msg.get("content", "") or "")
        cls = role_map.get(role, HumanMessage)

        kwargs: dict[str, Any] = {"content": content}

        if role == "assistant" and msg.get("tool_calls"):
            lc_tool_calls = [
                {
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "args": _parse_tool_arguments(tc.get("function", {}).get("arguments", "{}")),
                    "type": "tool_call",
                }
                for tc in msg["tool_calls"]
            ]
            kwargs["tool_calls"] = lc_tool_calls
            kwargs["content"] = content or ""

        if role == "tool":
            kwargs["tool_call_id"] = msg.get("tool_call_id", "")

        result.append(cls(**kwargs))
    return result


def _lc_tool_calls_to_openai(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": tc.get("id", ""),
            "type": "function",
            "function": {
                "name": tc.get("name", ""),
                "arguments": tc.get("args", "{}") if isinstance(tc.get("args"), str) else json.dumps(tc.get("args", {})),
            },
        }
        for tc in tool_calls
    ]


def _aimessage_to_openai_response(msg: AIMessage, model: str) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": msg.content,
    }
    if msg.tool_calls:
        message["tool_calls"] = _lc_tool_calls_to_openai(msg.tool_calls)
    return {
        "id": msg.id or "chatcmpl-unknown",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": msg.response_metadata.get("finish_reason", "stop"),
        }],
    }


async def invoke_model(
    cfg: ModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> dict[str, Any]:
    chat = ChatOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.api_base,
        model=cfg.model,
        timeout=cfg.timeout,
    )
    lc_messages = _to_langchain_messages(messages)
    start_ts = log_prompt(cfg.provider, cfg.provider, cfg.model, messages)

    kwargs: dict[str, Any] = {"messages": lc_messages}
    if tools:
        kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

    try:
        response = await chat.ainvoke(**kwargs)
        result = _aimessage_to_openai_response(response, cfg.model)
        content = response.content if hasattr(response, "content") else str(response)
        log_response(cfg.provider, cfg.provider, cfg.model, content, start_ts, "stop")
        return result
    except Exception as e:
        log_error(cfg.provider, str(e))
        raise


async def invoke_model_stream(
    cfg: ModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> AsyncIterator[dict[str, Any]]:
    chat = ChatOpenAI(
        api_key=cfg.api_key,
        base_url=cfg.api_base,
        model=cfg.model,
        timeout=cfg.timeout,
        streaming=True,
    )
    lc_messages = _to_langchain_messages(messages)
    start_ts = log_stream_start(cfg.provider, cfg.provider, cfg.model, messages)
    accumulated: list[str] = []

    stream_kwargs: dict[str, Any] = {"input": lc_messages}
    if tools:
        stream_kwargs["tools"] = tools

    try:
        async for chunk in chat.astream(**stream_kwargs):
            chunk_content = chunk.content if chunk.content else ""
            if chunk_content:
                accumulated.append(str(chunk_content))
                log_stream_chunk(cfg.provider, cfg.provider, cfg.model, str(chunk_content))

            delta: dict[str, Any] = {}

            if chunk.content:
                delta["content"] = chunk.content

            if chunk.tool_call_chunks:
                tool_calls: list[dict[str, Any]] = []
                for tc in chunk.tool_call_chunks:
                    tc_item: dict[str, Any] = {"index": tc.get("index", 0)}
                    if tc.get("id"):
                        tc_item["id"] = tc["id"]
                        tc_item["type"] = "function"
                    func: dict[str, Any] = {}
                    if tc.get("name"):
                        func["name"] = tc["name"]
                    if tc.get("args"):
                        func["arguments"] = tc["args"]
                    if func:
                        tc_item["function"] = func
                    tool_calls.append(tc_item)
                if tool_calls:
                    delta["tool_calls"] = tool_calls

            finish_reason = None
            if chunk.response_metadata:
                finish_reason = chunk.response_metadata.get("finish_reason")

            if delta or finish_reason:
                yield {
                    "id": chunk.id or "chatcmpl-unknown",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": cfg.model,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                    }],
                }
        log_stream_end(start_ts, "".join(accumulated))
    except Exception as e:
        log_error(cfg.provider, str(e))
        raise
