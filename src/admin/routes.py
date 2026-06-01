from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from src.config.schema import ModelConfig

admin_router = APIRouter(prefix="/admin")

STATIC_DIR = Path(__file__).parent / "static"


@admin_router.get("")
async def admin_page():
    return FileResponse(STATIC_DIR / "admin.html", media_type="text/html")


@admin_router.get("/api/models")
async def list_models(request: Request):
    mgr = request.app.state.config_manager
    models_raw = {}
    for key, cfg in mgr.list_models().items():
        models_raw[key] = cfg.model_dump()
    return {"models": models_raw}


@admin_router.post("/api/models/{key}", status_code=201)
async def add_model(key: str, body: ModelConfig, request: Request):
    mgr = request.app.state.config_manager
    try:
        mgr.add_model(key, body)
    except ValueError as e:
        return JSONResponse(status_code=409, content={"detail": str(e)})
    return {"ok": True}


@admin_router.put("/api/models/{key}")
async def update_model(key: str, body: ModelConfig, request: Request):
    mgr = request.app.state.config_manager
    try:
        mgr.update_model(key, body)
    except ValueError as e:
        return JSONResponse(status_code=404, content={"detail": str(e)})
    return {"ok": True}


@admin_router.delete("/api/models/{key}")
async def delete_model(key: str, request: Request):
    mgr = request.app.state.config_manager
    try:
        mgr.delete_model(key)
    except ValueError as e:
        return JSONResponse(status_code=404, content={"detail": str(e)})
    return {"ok": True}
