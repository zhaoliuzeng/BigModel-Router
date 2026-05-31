# OpenRouter-Louie Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local AI model routing proxy that exposes an OpenAI-compatible API, auto-routing requests to different backend models (DeepSeek, Xiaomi, Zhipu) based on content detection (text vs multimodal) with automatic fallback.

**Architecture:** FastAPI HTTP layer receives OpenAI-format requests, RouterEngine (ContentDetector → RuleMatcher → ModelInvoker) determines the target model and calls it via LangChain ChatOpenAI, with configurable YAML rules and fallback chains.

**Tech Stack:** Python 3.11+, FastAPI, LangChain (langchain-openai), Pydantic v2, PyYAML, uvicorn, pytest, pytest-asyncio

---

## File Structure

```
openrouter-louie/
├── config.yaml                      # User-maintained config
├── pyproject.toml                   # Project dependencies
├── .gitignore
├── .env.example
├── src/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app factory + uvicorn entry
│   ├── config/
│   │   ├── __init__.py
│   │   ├── schema.py                # Pydantic config models
│   │   └── loader.py                # YAML load + ${ENV_VAR} resolve
│   ├── router/
│   │   ├── __init__.py
│   │   ├── engine.py                # RouterEngine orchestrator
│   │   ├── detector.py              # ContentDetector
│   │   ├── matcher.py               # RuleMatcher
│   │   └── invoker.py               # ModelInvoker + fallback
│   ├── adapters/
│   │   ├── __init__.py
│   │   └── langchain_adapter.py     # ChatOpenAI wrapper + message conversion
│   └── api/
│       ├── __init__.py
│       └── routes.py                # FastAPI routes
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_detector.py
    ├── test_matcher.py
    ├── test_invoker.py
    ├── test_loader.py
    ├── test_adapter.py
    └── test_api.py
```

---

### Task 1: Project Skeleton

**Files:**
- Create: `d:\codes-2026\openrouter-louie\pyproject.toml`
- Create: `d:\codes-2026\openrouter-louie\.gitignore`
- Create: `d:\codes-2026\openrouter-louie\.env.example`
- Create: `d:\codes-2026\openrouter-louie\src\__init__.py`
- Create: `d:\codes-2026\openrouter-louie\src\config\__init__.py`
- Create: `d:\codes-2026\openrouter-louie\src\router\__init__.py`
- Create: `d:\codes-2026\openrouter-louie\src\adapters\__init__.py`
- Create: `d:\codes-2026\openrouter-louie\src\api\__init__.py`
- Create: `d:\codes-2026\openrouter-louie\tests\__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "openrouter-louie"
version = "0.1.0"
description = "AI model routing proxy with content-based intelligent dispatch"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "pyyaml>=6.0",
    "pydantic>=2.0",
    "langchain>=0.3.0",
    "langchain-openai>=0.2.0",
    "httpx>=0.27.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24.0",
]

[build-system]
requires = ["setuptools>=75.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: Create .gitignore**

```
__pycache__/
*.pyc
.env
.venv/
venv/
*.egg-info/
dist/
.pytest_cache/
```

- [ ] **Step 3: Create .env.example**

```
DEEPSEEK_API_KEY=sk-your-deepseek-key
XIAOMI_API_KEY=sk-your-xiaomi-key
ZHIPU_API_KEY=your-zhipu-key
```

- [ ] **Step 4: Create all `__init__.py` files (empty)**

Run: Create empty files at all paths listed above.

- [ ] **Step 5: Install dependencies and verify**

```powershell
pip install -e ".[dev]"
```

- [ ] **Step 6: Commit**

```bash
git init
git add -A
git commit -m "chore: initialize project skeleton with pyproject.toml and directory structure"
```

---

### Task 2: Config Schema (Pydantic Models)

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\config\schema.py`

- [ ] **Step 1: Write schema.py**

```python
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
    type: str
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
```

- [ ] **Step 2: Verify import works**

```powershell
python -c "from src.config.schema import AppConfig; print('OK')"
```

Expected: prints `OK`

- [ ] **Step 3: Commit**

```bash
git add src/config/schema.py
git commit -m "feat: add Pydantic config schema models"
```

---

### Task 3: Config Loader (YAML + ENV Var Injection)

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\config\loader.py`
- Create: `d:\codes-2026\openrouter-louie\tests\conftest.py`
- Create: `d:\codes-2026\openrouter-louie\tests\test_loader.py`

- [ ] **Step 1: Write failing test (test_loader.py)**

```python
import os
import tempfile
import pytest
from src.config.loader import load_config


def test_load_config_resolves_env_vars():
    yaml_content = """
server:
  port: 9000

models:
  test-model:
    provider: test
    api_base: "https://api.test.com/v1"
    api_key: "${TEST_API_KEY}"
    model: "test-model-v1"
    type: text

rules: []
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    os.environ["TEST_API_KEY"] = "sk-secret-123"

    try:
        config = load_config(tmp_path)
        assert config.server.port == 9000
        assert config.models["test-model"].api_key == "sk-secret-123"
        assert config.models["test-model"].api_base == "https://api.test.com/v1"
        assert config.models["test-model"].model == "test-model-v1"
    finally:
        os.unlink(tmp_path)
        del os.environ["TEST_API_KEY"]


def test_load_config_default_values():
    yaml_content = """
models:
  minimal:
    provider: mini
    api_base: "https://api.example.com"
    api_key: "no-env-var"
    model: "mini"
    type: text
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert config.server.host == "0.0.0.0"
        assert config.server.port == 8000
        assert config.server.default_model == "auto"
        assert config.rules == []
    finally:
        os.unlink(tmp_path)


def test_load_config_with_rules():
    yaml_content = """
models:
  m1:
    provider: p1
    api_base: "https://api.p1.com"
    api_key: "k1"
    model: "m1"
    type: text

rules:
  - name: "rule-1"
    conditions:
      - type: content_check
        field: has_image
        operator: equals
        value: true
    target: m1
    fallback: []
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        tmp_path = f.name

    try:
        config = load_config(tmp_path)
        assert len(config.rules) == 1
        assert config.rules[0].name == "rule-1"
        assert config.rules[0].conditions[0].field == "has_image"
        assert config.rules[0].conditions[0].value == True
    finally:
        os.unlink(tmp_path)
```

- [ ] **Step 2: Write conftest.py**

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
```

- [ ] **Step 3: Run tests to verify they fail**

```powershell
pytest tests/test_loader.py -v
```

Expected: all 3 tests FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 4: Write loader.py**

```python
import os
import re
from pathlib import Path

import yaml

from .schema import AppConfig

_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env(value: str) -> str:
    def _replacer(match: re.Match) -> str:
        return os.environ.get(match.group(1), "")

    return _ENV_VAR_PATTERN.sub(_replacer, value)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    for model_data in raw.get("models", {}).values():
        if "api_key" in model_data:
            model_data["api_key"] = _resolve_env(model_data["api_key"])

    return AppConfig(**raw)
```

- [ ] **Step 5: Run tests to verify they pass**

```powershell
pytest tests/test_loader.py -v
```

Expected: all 3 tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/config/loader.py tests/conftest.py tests/test_loader.py
git commit -m "feat: add YAML config loader with env var injection"
```

---

### Task 4: config.yaml

**Files:**
- Create: `d:\codes-2026\openrouter-louie\config.yaml`

- [ ] **Step 1: Write config.yaml**

```yaml
server:
  host: "0.0.0.0"
  port: 8000
  default_model: "auto"

models:
  deepseek-v3:
    provider: deepseek
    api_base: "https://api.deepseek.com/v1"
    api_key: "${DEEPSEEK_API_KEY}"
    model: "deepseek-chat"
    type: text
    timeout: 60

  xiaomi-vision:
    provider: xiaomi
    api_base: "https://api.xiaomi.com/v1"
    api_key: "${XIAOMI_API_KEY}"
    model: "mi-mo-vision"
    type: multimodal
    timeout: 120

  zhipu-glm4:
    provider: zhipu
    api_base: "https://open.bigmodel.cn/api/paas/v4"
    api_key: "${ZHIPU_API_KEY}"
    model: "glm-4-plus"
    type: text
    timeout: 60

  zhipu-glm4v:
    provider: zhipu
    api_base: "https://open.bigmodel.cn/api/paas/v4"
    api_key: "${ZHIPU_API_KEY}"
    model: "glm-4v-plus"
    type: multimodal
    timeout: 120

rules:
  - name: "multimodal-to-xiaomi"
    conditions:
      - type: content_check
        field: has_image
        operator: equals
        value: true
    target: xiaomi-vision
    fallback:
      - zhipu-glm4v

  - name: "default-text-to-deepseek"
    conditions: []
    target: deepseek-v3
    fallback:
      - zhipu-glm4
```

- [ ] **Step 2: Verify config.yaml loads**

```powershell
python -c "from src.config.loader import load_config; c = load_config('config.yaml'); print(c.models.keys())"
```

Expected: prints `dict_keys(['deepseek-v3', 'xiaomi-vision', 'zhipu-glm4', 'zhipu-glm4v'])`

- [ ] **Step 3: Commit**

```bash
git add config.yaml
git commit -m "feat: add default config.yaml with DeepSeek, Xiaomi, and Zhipu models"
```

---

### Task 5: ContentDetector

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\router\detector.py`
- Create: `d:\codes-2026\openrouter-louie\tests\test_detector.py`

- [ ] **Step 1: Write failing tests (test_detector.py)**

```python
from src.router.detector import ContentDetector


def test_detect_has_image_with_image_url():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
        ]}
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True


def test_detect_has_image_with_base64_image():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
        ]}
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True


def test_detect_no_image_pure_text():
    detector = ContentDetector()
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello world"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is False


def test_detect_no_image_empty_messages():
    detector = ContentDetector()
    messages = []
    features = detector.extract_features(messages)
    assert features["has_image"] is False


def test_detect_has_image_multiple_messages():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
        ]},
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_detector.py -v
```

Expected: all 5 tests FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write detector.py**

```python
from typing import Any


class ContentDetector:
    def extract_features(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        features: dict[str, Any] = {}
        features["has_image"] = self._has_image(messages)
        return features

    def _has_image(self, messages: list[dict[str, Any]]) -> bool:
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        return True
        return False
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_detector.py -v
```

Expected: all 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/router/detector.py tests/test_detector.py
git commit -m "feat: add ContentDetector with has_image feature extraction"
```

---

### Task 6: RuleMatcher

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\router\matcher.py`
- Create: `d:\codes-2026\openrouter-louie\tests\test_matcher.py`

- [ ] **Step 1: Write failing tests (test_matcher.py)**

```python
import pytest
from src.router.matcher import RuleMatcher, NoRuleMatchedError
from src.config.schema import RouteRule, RuleCondition


def make_rule(name, conditions, target, fallback=None):
    return RouteRule(
        name=name,
        conditions=conditions or [],
        target=target,
        fallback=fallback or [],
    )


def test_match_first_rule_with_image():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model", ["fallback-1"]),
        make_rule("r2", [], "text-model"),
    ]
    matcher = RuleMatcher(rules)
    target, fallback = matcher.match({"has_image": True})
    assert target == "vision-model"
    assert fallback == ["fallback-1"]


def test_match_fallback_to_default_rule():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
        make_rule("r2", [], "text-model", ["fallback-text"]),
    ]
    matcher = RuleMatcher(rules)
    target, fallback = matcher.match({"has_image": False})
    assert target == "text-model"
    assert fallback == ["fallback-text"]


def test_match_empty_conditions_is_catch_all():
    rules = [
        make_rule("catch-all", [], "default-model"),
    ]
    matcher = RuleMatcher(rules)
    target, fallback = matcher.match({"has_image": True})
    assert target == "default-model"


def test_match_respects_order():
    rules = [
        make_rule("first", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
        make_rule("second", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "another-vision"),
    ]
    matcher = RuleMatcher(rules)
    target, _ = matcher.match({"has_image": True})
    assert target == "vision-model"


def test_no_rule_matched_raises_error():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
    ]
    matcher = RuleMatcher(rules)
    with pytest.raises(NoRuleMatchedError):
        matcher.match({"has_image": False})


def test_condition_equals_with_string_value():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="language", operator="equals", value="zh")], "chinese-model"),
    ]
    matcher = RuleMatcher(rules)
    target, _ = matcher.match({"language": "zh"})
    assert target == "chinese-model"
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_matcher.py -v
```

Expected: all 6 tests FAIL

- [ ] **Step 3: Write matcher.py**

```python
from src.config.schema import RouteRule


class NoRuleMatchedError(Exception):
    pass


class RuleMatcher:
    def __init__(self, rules: list[RouteRule]):
        self._rules = rules

    def match(self, features: dict) -> tuple[str, list[str]]:
        for rule in self._rules:
            if self._check_conditions(rule.conditions, features):
                return rule.target, list(rule.fallback)
        raise NoRuleMatchedError("no rule matched for features: {}".format(features))

    def _check_conditions(self, conditions, features):
        for cond in conditions:
            field_val = features.get(cond.field)
            if cond.operator == "equals":
                if field_val != cond.value:
                    return False
        return True
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_matcher.py -v
```

Expected: all 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/router/matcher.py tests/test_matcher.py
git commit -m "feat: add RuleMatcher with condition-based rule matching"
```

---

### Task 7: LangChain Adapter

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\adapters\langchain_adapter.py`
- Create: `d:\codes-2026\openrouter-louie\tests\test_adapter.py`

- [ ] **Step 1: Write failing tests (test_adapter.py)**

```python
from unittest.mock import AsyncMock, patch, MagicMock
from src.adapters.langchain_adapter import _to_langchain_messages, _aimessage_to_openai_response


def test_to_langchain_messages_pure_text():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    result = _to_langchain_messages(messages)
    assert len(result) == 3
    assert result[0].content == "You are helpful."
    assert result[0].type == "system"
    assert result[1].content == "Hello"
    assert result[1].type == "human"
    assert result[2].content == "Hi!"
    assert result[2].type == "ai"


def test_to_langchain_messages_multimodal():
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]}
    ]
    result = _to_langchain_messages(messages)
    assert len(result) == 1
    assert result[0].type == "human"
    assert isinstance(result[0].content, list)
    assert result[0].content[0]["type"] == "text"


def test_to_langchain_messages_default_role():
    messages = [
        {"role": "unknown", "content": "Test"}
    ]
    result = _to_langchain_messages(messages)
    assert result[0].type == "human"


def test_aimessage_to_openai_response():
    mock_msg = MagicMock()
    mock_msg.id = "chatcmpl-123"
    mock_msg.content = "Hello from AI"
    mock_msg.response_metadata = {"finish_reason": "stop"}

    response = _aimessage_to_openai_response(mock_msg, "test-model")
    assert response["id"] == "chatcmpl-123"
    assert response["object"] == "chat.completion"
    assert response["model"] == "test-model"
    assert response["choices"][0]["message"]["content"] == "Hello from AI"
    assert response["choices"][0]["message"]["role"] == "assistant"
    assert response["choices"][0]["finish_reason"] == "stop"


def test_aimessage_to_openai_response_without_id():
    mock_msg = MagicMock()
    mock_msg.id = None
    mock_msg.content = "Response"
    mock_msg.response_metadata = {}

    response = _aimessage_to_openai_response(mock_msg, "m")
    assert response["id"] == "chatcmpl-unknown"
    assert response["choices"][0]["finish_reason"] == "stop"
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_adapter.py -v
```

Expected: all 5 tests FAIL

- [ ] **Step 3: Write langchain_adapter.py**

```python
import json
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
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_adapter.py -v
```

Expected: all 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/adapters/langchain_adapter.py tests/test_adapter.py
git commit -m "feat: add LangChain adapter with OpenAI message conversion and streaming"
```

---

### Task 8: ModelInvoker (with Fallback)

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\router\invoker.py`
- Create: `d:\codes-2026\openrouter-louie\tests\test_invoker.py`

- [ ] **Step 1: Write failing tests (test_invoker.py)**

```python
from unittest.mock import AsyncMock, patch, MagicMock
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
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
pytest tests/test_invoker.py -v
```

Expected: all 5 tests FAIL

- [ ] **Step 3: Write invoker.py**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```powershell
pytest tests/test_invoker.py -v
```

Expected: all 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/router/invoker.py tests/test_invoker.py
git commit -m "feat: add ModelInvoker with fallback chain support (sync + streaming)"
```

---

### Task 9: RouterEngine

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\router\engine.py`

- [ ] **Step 1: Write engine.py**

```python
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
```

- [ ] **Step 2: Verify import works**

```powershell
python -c "from src.router.engine import RouterEngine; print('OK')"
```

Expected: prints `OK`

- [ ] **Step 3: Commit**

```bash
git add src/router/engine.py
git commit -m "feat: add RouterEngine orchestrating detector, matcher, and invoker"
```

---

### Task 10: FastAPI Routes

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\api\routes.py`

- [ ] **Step 1: Write routes.py**

```python
import json
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages: list[dict[str, Any]] = body.get("messages", [])
    stream: bool = body.get("stream", False)

    engine = request.app.state.router_engine

    if stream:
        async def generate():
            try:
                result = engine.route(messages, stream=True)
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
        result = await engine.route(messages, stream=False)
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
```

- [ ] **Step 2: Verify import works**

```powershell
python -c "from src.api.routes import router; print('OK')"
```

Expected: prints `OK`

- [ ] **Step 3: Commit**

```bash
git add src/api/routes.py
git commit -m "feat: add FastAPI routes for OpenAI-compatible chat completions endpoint"
```

---

### Task 11: Main Entry Point

**Files:**
- Create: `d:\codes-2026\openrouter-louie\src\main.py`

- [ ] **Step 1: Write main.py**

```python
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import router
from src.config.loader import load_config
from src.router.engine import RouterEngine


CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def create_app() -> FastAPI:
    config = load_config(str(CONFIG_PATH))
    engine = RouterEngine(config)

    app = FastAPI(title="OpenRouter-Louie", version="0.1.0")
    app.state.config = config
    app.state.router_engine = engine
    app.include_router(router)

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
```

- [ ] **Step 2: Verify app can be created**

```powershell
python -c "from src.main import create_app; app = create_app(); print('App created:', app.title)"
```

Expected: prints `App created: OpenRouter-Louie`

- [ ] **Step 3: Commit**

```bash
git add src/main.py
git commit -m "feat: add FastAPI app factory and uvicorn entry point"
```

---

### Task 12: API Integration Tests

**Files:**
- Create: `d:\codes-2026\openrouter-louie\tests\test_api.py`

- [ ] **Step 1: Write integration tests (test_api.py)**

```python
from unittest.mock import AsyncMock, patch
import pytest
from fastapi.testclient import TestClient
from src.main import create_app


@pytest.fixture
def client():
    with patch("src.main.load_config") as mock_load:
        from src.config.schema import (
            AppConfig,
            ServerConfig,
            ModelConfig,
            RouteRule,
            RuleCondition,
        )
        mock_config = AppConfig(
            server=ServerConfig(host="127.0.0.1", port=8000),
            models={
                "text-model": ModelConfig(
                    provider="test", api_base="https://api.test.com",
                    api_key="k", model="text-1", type="text", timeout=30
                ),
                "vision-model": ModelConfig(
                    provider="test", api_base="https://api.vision.com",
                    api_key="k", model="vision-1", type="multimodal", timeout=30
                ),
            },
            rules=[
                RouteRule(
                    name="vision-rule",
                    conditions=[RuleCondition(type="content_check", field="has_image", operator="equals", value=True)],
                    target="vision-model",
                    fallback=[],
                ),
                RouteRule(
                    name="text-rule",
                    conditions=[],
                    target="text-model",
                    fallback=[],
                ),
            ],
        )
        mock_load.return_value = mock_config
        app = create_app()
        yield TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "text-model" in data["models"]
    assert "vision-model" in data["models"]


def test_list_models(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 2


def test_chat_completions_text_routing(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {
            "id": "test-1",
            "object": "chat.completion",
            "created": 0,
            "model": "text-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
        }

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Hello!"


def test_chat_completions_vision_routing(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.return_value = {
            "id": "test-2",
            "object": "chat.completion",
            "created": 0,
            "model": "vision-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "I see a cat"}, "finish_reason": "stop"}],
        }

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]}],
            "stream": False,
        })

        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "I see a cat"


def test_chat_completions_streaming(client):
    async def mock_stream(cfg, msgs):
        yield {"id": "s-1", "object": "chat.completion.chunk", "created": 0, "model": "text-1", "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]}
        yield {"id": "s-1", "object": "chat.completion.chunk", "created": 0, "model": "text-1", "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]}

    with patch("src.router.invoker.invoke_model_stream") as mock_stream_patch:
        mock_stream_patch.return_value = mock_stream(None, None)

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        })

        assert response.status_code == 200
        lines = response.text.strip().split("\n\n")
        assert len(lines) >= 2
        assert "Hello" in lines[0]
        assert "[DONE]" in lines[-1]


def test_chat_completions_error_handling(client):
    with patch("src.router.invoker.invoke_model", new_callable=AsyncMock) as mock_invoke:
        mock_invoke.side_effect = RuntimeError("all models failed")

        response = client.post("/v1/chat/completions", json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })

        assert response.status_code == 500
        data = response.json()
        assert "error" in data
        assert data["error"]["message"] == "all models failed"
```

- [ ] **Step 2: Run tests to verify they pass**

```powershell
pytest tests/test_api.py -v
```

Expected: all 6 tests PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_api.py
git commit -m "test: add API integration tests for health, models, chat completions (sync + stream)"
```

---

### Task 13: Final Verification

- [ ] **Step 1: Run full test suite**

```powershell
pytest tests/ -v
```

Expected: all tests PASS (5 detector + 6 matcher + 5 adapter + 5 invoker + 3 loader + 6 api = 30 tests)

- [ ] **Step 2: Start dev server and smoke test**

```powershell
python -m src.main
```

In another terminal:

```powershell
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

Expected: health returns `{"status":"ok","models":[...]}`, models returns OpenAI-format list

- [ ] **Step 3: Stop server**

Press `Ctrl+C` in the server terminal.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore: final verification — all tests passing, dev server smoke test OK"
```

---
