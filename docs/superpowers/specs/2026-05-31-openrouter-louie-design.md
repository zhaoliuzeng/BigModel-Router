# OpenRouter-Louie 设计文档

**日期**: 2026-05-31
**状态**: 已确认

---

## 一、项目概述

### 核心目标

在前端客户端（如 WorkBuddy）中，只需配置一个统一的自定义模型名称，系统即可根据请求内容类型，自动、智能地将请求路由分流到最合适的后端大模型。

### 核心能力

1. **场景化自动分流**：纯文本 → DeepSeek，含图片 → 小米视觉模型（可配置）
2. **零感切换用户体验**：前端无需切换模型，自动故障转移
3. **本地化部署**：Windows 环境，YAML 配置驱动，命令行启动

---

## 二、技术选型

| 决策项     | 选择                                  | 理由                                                     |
| ---------- | ------------------------------------- | -------------------------------------------------------- |
| 框架       | FastAPI + LangChain                   | FastAPI 高性能异步；LangChain 统一多厂商 ChatOpenAI 封装 |
| 配置格式   | YAML                                  | 可读性强、支持注释和 `${ENV}` 环境变量引用               |
| API 协议   | OpenAI 兼容 `/v1/chat/completions`    | 市面上最通用的协议，前端零适配                           |
| 模型接入   | 第三方 API 供应商                     | 非本地部署，通过各厂商 API 调用                          |
| 架构模式   | 自建路由引擎 + LangChain 仅做模型调用 | 路由逻辑透明可控，LangChain 不参与路由                   |
| 运行方式   | `uvicorn` 命令行直接启动              | 轻量、Windows 原生友好                                   |
| 可视化界面 | 第二期                                | 第一期纯配置文件驱动                                     |

---

## 三、系统架构

```
┌─────────────┐     OpenAI API      ┌──────────────────────┐
│  WorkBuddy   │ ──── /v1/chat/ ──▶  │   FastAPI 服务层      │
│  (或其他前端) │    completions      │  (OpenAI 兼容端点)    │
└─────────────┘                      └──────────┬───────────┘
                                                │
                                        请求体 (messages)
                                                │
                                       ┌────────▼───────────┐
                                       │    RouterEngine     │
                                       │  ┌──────────────┐  │
                                       │  │ ContentDetector│  │
                                       │  │ (多模态/纯文本)│  │
                                       │  ├──────────────┤  │
                                       │  │ RuleMatcher   │  │
                                       │  │ (YAML规则→模型)│  │
                                       │  ├──────────────┤  │
                                       │  │ ModelInvoker  │  │
                                       │  │ (primary→fallback)│
                                       │  └──────────────┘  │
                                       └────────┬───────────┘
                                                │
                                       ┌────────▼───────────┐
                                       │   LangChain 适配层  │
                                       │  (ChatOpenAI 封装)  │
                                       └────────┬───────────┘
                                                │
                                       ┌────────▼───────────┐
                                       │   外部 API 供应商    │
                                       │ (DeepSeek/小米/智谱)│
                                       └───────────────────┘
```

### 数据流

1. 前端发送 `POST /v1/chat/completions`，`model` 字段填任意自定义名（如 `auto`）
2. 服务收到后，RouterEngine 扫描 `messages` 数组内容
3. 匹配到第一条命中的 YAML 路由规则 → 确定目标模型和 API 配置
4. 通过 LangChain `ChatOpenAI` 调用目标模型 API，支持流式/非流式
5. 若调用失败，自动沿 fallback 链切换到备用模型
6. 响应原样透传回前端

---

## 四、模块设计

### 4.1 四个核心模块

| 模块        | 路径                                | 职责                                      |
| ----------- | ----------------------------------- | ----------------------------------------- |
| `api/`      | `src/api/routes.py`                 | FastAPI 端点，OpenAI 请求/响应格式转换    |
| `router/`   | `src/router/`                       | 内容检测 + 规则引擎 + 故障转移            |
| `adapters/` | `src/adapters/langchain_adapter.py` | LangChain ChatOpenAI 统一封装             |
| `config/`   | `src/config/loader.py`              | YAML 配置加载 + `${ENV_VAR}` 环境变量注入 |

### 4.2 ContentDetector（内容检测器）

扫描 `messages` 数组，提取特征字典。

**第一期特征**：
| 特征字段 | 含义 | 检测方式 |
|---------|------|---------|
| `has_image` | 是否包含图片 | 遍历 messages，检测 content 是否为 `[{type: "image_url", ...}]` 数组格式 |

**第二期可扩展特征**：

- `message_count` — 对话轮数
- `language` — 中文/英文识别
- `task_type` — 代码/翻译/日常对话（System Prompt 分析）

### 4.3 RuleMatcher（规则匹配器）

遍历 YAML 中 `rules` 数组，自上而下匹配。第一条 `conditions` 全部满足的规则命中并停止。`conditions: []` 表示兜底规则。

**匹配语法**：`field / operator / value` 三元组

- 示例：`{field: has_image, operator: equals, value: true}`

### 4.4 ModelInvoker（模型调用器 + 故障转移）

从 `models` 注册表取目标模型配置，通过 LangChain `ChatOpenAI` 发起调用。若失败，按规则的 `fallback` 列表逐个重试，全部失败则返回错误。

---

## 五、API 端点设计

| 端点                   | 方法 | 用途                                         |
| ---------------------- | ---- | -------------------------------------------- |
| `/v1/chat/completions` | POST | 核心路由端点，支持 `stream: true/false`      |
| `/v1/models`           | GET  | 返回配置中所有模型名列表                     |
| `/health`              | GET  | 健康检查 `{"status": "ok", "models": {...}}` |

### 请求示例

```json
{
  "model": "auto",
  "messages": [
    { "role": "user", "content": "你好" },
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": { "url": "data:image/png;base64,..." }
        }
      ]
    }
  ],
  "stream": false
}
```

- `model` 字段由服务端忽略，按规则自动路由
- 流式/非流式均支持，响应格式与 OpenAI 一致

---

## 六、配置文件设计（config.yaml）

```yaml
server:
  host: "0.0.0.0"
  port: 8000
  default_model: "auto" # 给前端用的推荐模型名，服务端忽略 model 字段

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
  - name: "多模态 → 小米视觉"
    conditions:
      - type: content_check
        field: has_image
        operator: equals
        value: true
    target: xiaomi-vision
    fallback:
      - zhipu-glm4v

  - name: "默认文本 → DeepSeek"
    conditions: []
    target: deepseek-v3
    fallback:
      - zhipu-glm4
```

**关键设计**：

- `${ENV_VAR}` 语法引用环境变量，避免密钥硬编码
- `rules` 自上而下匹配，命中即停
- `conditions: []` 为兜底规则
- `target` 和 `fallback` 中的值引用 `models` 下的注册 key（如 `deepseek-v3`），不是 `model` 字段值
- 每个规则独立配置 `fallback` 链
- `type: text | multimodal` 标记模型能力
- 请求中的 `model` 字段（如 `"auto"`）由服务端忽略，实际路由完全由规则引擎决定

---

## 七、项目结构

```
openrouter-louie/
├── config.yaml              # 用户唯一需要改的文件
├── pyproject.toml           # Python 项目依赖
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-05-31-openrouter-louie-design.md
├── src/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口，uvicorn 启动
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # /v1/chat/completions, /v1/models, /health
│   ├── router/
│   │   ├── __init__.py
│   │   ├── engine.py        # RouterEngine 主类
│   │   ├── detector.py      # ContentDetector
│   │   ├── matcher.py       # RuleMatcher
│   │   └── invoker.py       # ModelInvoker (含 fallback)
│   ├── adapters/
│   │   ├── __init__.py
│   │   └── langchain_adapter.py  # LangChain ChatOpenAI 统一封装
│   └── config/
│       ├── __init__.py
│       │── loader.py        # YAML 配置加载 + 环境变量注入
│       └── schema.py        # 配置数据模型（dataclass/Pydantic）
```

---

## 八、限制与风险

1. **第一期仅支持 `has_image` 特征**：不包含 Agent 任务分发、语义路由等高级功能，这些在第二期实现
2. **无可视化界面**：第一期纯 YAML 配置，Web 管理面板在第二期
3. **仅支持 OpenAI 兼容 API 的厂商**：通过 LangChain `ChatOpenAI` 调用，要求供应商提供 OpenAI 兼容端点
4. **单进程运行**：无分布式/高可用设计，满足个人使用场景
5. **故障转移无重试退避**：第一版直接切换，不做指数退避

---

## 九、第二期规划（不纳入本期实施）

- Web 管理面板（模型增删改查、路由规则可视化编辑、健康监控）
- Agent 任务分发路由（代码生成、翻译、推理等不同任务路由到不同模型）
- 更多内容特征（语言检测、对话轮数、任务类型分析）
- 请求日志与调用统计
- 请求修剪/整流功能
