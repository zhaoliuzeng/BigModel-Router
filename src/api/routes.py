import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages: list[dict[str, Any]] = body.get("messages", [])
    stream: bool = body.get("stream", False)
    tools: list[dict[str, Any]] | None = body.get("tools")
    tool_choice: Any = body.get("tool_choice")

    engine = request.app.state.router_engine

    if stream:
        async def generate():
            try:
                result = await engine.route(messages, stream=True, tools=tools, tool_choice=tool_choice)
                async for chunk in result:
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                error_chunk = {
                    "error": {
                        "message": str(e),
                        "type": "server_error",
                        "code": 500,
                    }
                }
                yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = await engine.route(messages, stream=False, tools=tools, tool_choice=tool_choice)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": str(e),
                    "type": "server_error",
                    "code": 500,
                }
            },
        )


@router.get("/v1/models")
async def list_models(request: Request):
    config = request.app.state.config
    models_list = [
        {
            "id": key,
            "object": "model",
            "owned_by": cfg.provider,
        }
        for key, cfg in config.models.items()
    ]
    return {"object": "list", "data": models_list}


@router.get("/health")
async def health_check(request: Request):
    config = request.app.state.config
    return {
        "status": "ok",
        "models": list(config.models.keys()),
        "rules_count": len(config.rules),
    }
