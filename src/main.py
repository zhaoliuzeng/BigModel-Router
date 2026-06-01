from pathlib import Path

from fastapi import FastAPI

from src.admin.manager import ConfigManager
from src.admin.routes import admin_router
from src.api.routes import router
from src.config.loader import load_config
from src.router.engine import RouterEngine


CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def create_app() -> FastAPI:
    config = load_config(str(CONFIG_PATH))
    engine = RouterEngine(config)

    config_manager = ConfigManager(CONFIG_PATH, engine)

    app = FastAPI(title="OpenRouter-Louie", version="0.1.0")
    app.state.config = config
    app.state.router_engine = engine
    app.state.config_manager = config_manager
    app.include_router(router)
    app.include_router(admin_router)

    return app


def main():
    import uvicorn

    config = load_config(str(CONFIG_PATH))
    uvicorn.run(
        "src.main:create_app",
        host=config.server.host,
        port=config.server.port,
        factory=True,
        reload=False,
    )


if __name__ == "__main__":
    main()
