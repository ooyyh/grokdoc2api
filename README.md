# grokdoc2api

把 **docs.grok.com** 的匿名文档助手变成 **OpenAI / Anthropic / Gemini 兼容 API**。

无需 API Key，单个 Python 文件即可跑起来；支持流式输出、工具调用、上下文压缩和多路由轮换。

> **English**: a self-hosted gateway that exposes the anonymous assistant on
> `docs.grok.com` through four standard LLM protocols (OpenAI Chat Completions,
> Anthropic Messages, OpenAI Responses, Gemini `v1beta`). It streams real SSE
> frames, bridges function calling with a cursor2api-style text protocol, and
> keeps requests inside the upstream's real payload limits.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Protocols](https://img.shields.io/badge/protocols-OpenAI%20%7C%20Anthropic%20%7C%20Gemini-8A2BE2)](#协议支持)

---

## 特性

- **四种协议一套后端**：OpenAI Chat Completions、Anthropic Messages、OpenAI Responses、Google Gemini（`v1beta`）
- **真流式**：SSE 逐帧转发，不是伪流式
- **工具调用**：cursor2api 风格的文本桥（随机 trigger + `<invoke>` XML），支持 `tool_choice: auto / required / 指定函数`
- **上下文封套**：自动拆分超长消息 + 确定性裁剪，避免上游 HTTP 400
- **路由池轮换**：5 条文档路由自动重试，429 递增退避
- **零依赖服务**：标准库 `http.server` + `curl_cffi`，无框架
- **可观测**：健康检查、网关信息、失败现场落盘（堆栈 + 原始请求）

---

## 快速开始

```bash
pip install -r requirements.txt

# 默认监听 8090
python grokdoc_proxy.py

# 自定义端口
GROKDOC_PORT=2222 python grokdoc_proxy.py
```

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"grok-docs","messages":[{"role":"user","content":"hi"}]}'
```

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "grok-docs",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello..."}, "finish_reason": "stop"}]
}
```

### 客户端接入

```python
# OpenAI SDK
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="grok-docs",
    messages=[{"role": "user", "content": "hello"}],
).choices[0].message.content)
```

```python
# Anthropic SDK
from anthropic import Anthropic
client = Anthropic(base_url="http://127.0.0.1:8090", api_key="not-needed")
print(client.messages.create(
    model="grok-docs", max_tokens=512,
    messages=[{"role": "user", "content": "hello"}],
).content[0].text)
```

```python
# Gemini SDK（google-genai）
from google import genai
client = genai.Client(api_key="not-needed",
                      http_options={"base_url": "http://127.0.0.1:8090"})
print(client.models.generate_content(
    model="grok-docs", contents="hello").text)
```

---

## 协议支持

| 协议 | 端点 | 流式 | 工具调用 |
|---|---|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` | ✅ | ✅ `tool_calls` |
| Anthropic Messages | `POST /v1/messages` | ✅ | ✅ `tool_use` |
| OpenAI Responses | `POST /v1/responses` | ✅ | ✅ `function_call` |
| Gemini | `POST /v1beta/models/{model}:generateContent` | ✅ | ✅ `functionCall` |
| Gemini 流式 | `POST /v1beta/models/{model}:streamGenerateContent?alt=sse` | ✅ | ✅ |
| 模型列表 | `GET /v1/models`、`GET /v1beta/models` | — | — |
| 网关信息 / 健康 | `GET /`、`GET /health`、`HEAD /` | — | — |

---

## 工具调用

上游没有原生 function calling，这里用 **cursor2api** 的文本协议桥接：

1. 把工具清单压成 `name | 顶层参数 | 描述`，注入首条消息；
2. 每次请求生成随机 trigger：`<<CALL_a1b2c3d4>>`；
3. 模型按协议输出：

   ```
   <<CALL_a1b2c3d4>>
   <invoke name="get_weather">{"city": "Beijing"}</invoke>
   ```

4. 代理流式过滤 trigger 与 `<invoke>` 块，转成目标协议的 `tool_calls` / `tool_use` / `functionCall`；
5. 工具结果以 `<tool_result id="...">` 回传，形成多轮闭环；
6. assistant 历史里的拒答话术会被清洗成中性确认，避免连锁拒绝。

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "grok-docs",
    "messages": [{"role": "user", "content": "北京天气怎么样？"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "查询城市天气",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}
      }
    }],
    "tool_choice": "required"
  }'
```

> 注意：这是**文本协议模拟**，不是上游原生能力。模型偶尔会不按格式输出，代理会退化为普通文本回复。

---

## 上下文封套（重要）

实测 `docs.grok.com` 对**请求体积**非常敏感，超限直接返回 `HTTP 400`（空 body），不是按 token 计算：

| 请求形状 | 结果 |
|---|---|
| 单条 user 8,000 字符 | 200 |
| 单条 user 12,000 字符 | **400** |
| system 8,000 + user | **400** |
| 3 × user 4,000（总 12k） | 200 |
| 4 × 6,000（总 24k） | **400** |

因此代理内置三层封套：

| 参数 | 默认 | 作用 |
|---|---|---|
| `GROKDOC_CONTEXT_BUDGET` | `12000` | 请求总字符上限 |
| `GROKDOC_CONTEXT_KEEP` | `7000` | 尾部对话保留预算 |
| `GROKDOC_MSG_CAP` | `5500` | 单条消息硬上限，超出自动拆条 |
| `GROKDOC_TOOL_TEXT_CAP` | `3600` | 工具清单文本上限 |

压缩是**确定性**的：不做上游摘要（摘要请求本身也会 400/429），只做拆条 + 保留首条（工具协议/系统提示开头）+ 保留尾部最近消息。

---

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `GROKDOC_PORT` | `8090` | 监听端口 |
| `GROKDOC_PROXY` | 空 | 上游 HTTP 代理，如 `http://127.0.0.1:7897` |
| `GROKDOC_ROUTE` | `/build/overview` | 首选文档路由 |
| `GROKDOC_CONTEXT_BUDGET` | `12000` | 总字符预算 |
| `GROKDOC_CONTEXT_KEEP` | `7000` | 尾部保留预算 |
| `GROKDOC_MSG_CAP` | `5500` | 单条消息上限 |
| `GROKDOC_TOOL_TEXT_CAP` | `3600` | 工具块上限 |

指定路由：模型名后加冒号，例如 `grok-docs:/models`。

---

## systemd 部署

```bash
sudo mkdir -p /opt/grokdoc2api
sudo cp grokdoc_proxy.py proto_compat.py /opt/grokdoc2api/

sudo cp deploy/grokdoc-proxy.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now grokdoc-proxy
systemctl status grokdoc-proxy
```

`deploy/grokdoc-proxy.service`：

```ini
[Unit]
Description=grokdoc2api - OpenAI/Anthropic/Gemini compatible proxy
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/grokdoc2api
Environment=GROKDOC_PORT=2222
ExecStart=/usr/bin/python3 /opt/grokdoc2api/grokdoc_proxy.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

---

## 架构

```
client (OpenAI / Anthropic / Gemini SDK)
        │
        ▼
┌─────────────────────────────────────────────┐
│  grokdoc_proxy.py                           │
│  ├─ proto_compat.py   四协议互转             │
│  ├─ tools_block()     trigger + 工具清单     │
│  ├─ compact_messages() 12k 封套             │
│  ├─ InvokeFilter     流式过滤 <invoke>       │
│  └─ upstream_chat()   路由池 + 429 退避      │
└─────────────────────────────────────────────┘
        │  POST /api/chat  (SSE)
        ▼
   docs.grok.com 匿名文档助手
```

### 可靠性细节

- `request_queue_size = 256`（默认 5，并发一多会丢 SYN）
- 支持 `Transfer-Encoding: chunked` 请求体
- 未匹配路径先读完 body，避免残包污染 keep-alive
- 502 时把堆栈与请求指纹写入 `error_dump.json`，最近一次原始请求存入 `fail_last.json`

---

## 已知限制

- 上游是**文档助手**，不是通用编码模型；复杂 agent 任务效果有限
- 单次请求体积上限约 12–16k 字符（见上文封套）
- 上游路由偶发全挂，代理会重试 14 次（含退避），仍可能返回 502
- 无鉴权：请只监听内网 / 加反向代理做访问控制
- 上游协议可能随时变更，本项目不保证长期可用

---

## 免责声明

本项目仅用于**协议研究、互操作性与个人学习**。请遵守目标站点的服务条款与当地法律，不要用于商业转售、批量滥用或任何侵权场景。作者不对使用后果负责。

---

## License

[MIT](LICENSE)
