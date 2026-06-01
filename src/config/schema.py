from typing import Literal

from pydantic import BaseModel


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    default_model: str = "auto"


class ModelConfig(BaseModel):
    provider: str
    api_base: str
    api_key: str
    model: str
    type: Literal["text", "multimodal"]
    timeout: int = 60


class RuleCondition(BaseModel):
    type: str
    field: str
    operator: str
    value: bool | str | int


class RouteRule(BaseModel):
    name: str
    conditions: list[RuleCondition] = []
    target: str
    fallback: list[str] = []


class AppConfig(BaseModel):
    server: ServerConfig = ServerConfig()
    models: dict[str, ModelConfig]
    rules: list[RouteRule] = []
