# 模型连接配置

工作台顶部选择“模型设置”，分别配置回答生成、向量模型和可选的候选重排。三路可以采用不同服务、端口、模型和密钥。保存立即生效，重新启动后仍使用保存的配置。

## 选择模型服务

| 服务类型 | 地址示例 | 模型名 | 密钥 |
| --- | --- | --- | --- |
| Ollama | `http://127.0.0.1:11434` | 例如 `qwen2.5:3b`、`bge-m3`，需先拉取 | 本机默认无鉴权；代理可填 Key |
| 本机小型向量模型（CPU） | 不需要 HTTP 地址 | `BAAI/bge-small-zh-v1.5`，中文、512 维 | 不需要 Key；需安装 `.[local-embeddings]` |
| 自建 OpenAI 兼容服务 | 例如 LM Studio 的 `http://127.0.0.1:1234/v1` | 服务实际提供的聊天或向量模型 ID | 按服务鉴权设置，可为空 |
| OpenAI Chat Completions | 例如 `https://api.openai.com/v1` 或兼容网关根地址 | 服务商支持的聊天模型 ID | Bearer API Key |
| OpenAI Responses（仅回答） | 例如 `https://api.openai.com/v1` 或兼容网关根地址 | 服务商支持 Responses 的模型 ID | Bearer API Key |
| Anthropic Messages（仅回答） | `https://api.anthropic.com/v1` 或兼容网关根地址 | 例如 `claude-sonnet-4-5`，以实际开放模型为准 | 该服务的 API Key |
| Gemini 原生 API（仅回答） | `https://generativelanguage.googleapis.com/v1beta` 或兼容网关根地址 | 例如 `gemini-2.5-flash`，以实际开放模型为准 | 该服务的 API Key |
| Cohere 兼容重排 | 例如 `https://api.cohere.com/v2` | 支持的重排模型 ID | 需要 Key |
| 本地 CrossEncoder | 不需要 HTTP 地址 | 模型名称或本地路径 | 不需要 Key；需安装可选依赖 |

地址填写 API 根路径，不包含最终操作路径。Chat Completions 追加 `/chat/completions`，Responses 追加 `/responses`，Anthropic 追加 `/messages`，Gemini 使用 `/models/{模型名}:generateContent`。Ollama 使用服务根地址并追加 `/api/chat` 或 `/api/embed`，OpenAI 兼容向量服务追加 `/embeddings`。端口由模型服务实际监听的端口决定，RAG 后端默认 `8000` 端口提供知识库业务接口。

OpenAI Responses、Anthropic Messages 和 Gemini 原生 API 用于回答生成；向量支持 Ollama、OpenAI 兼容服务和本机 FastEmbed。应用按所选协议发送请求，调用失败时不会自动切换。使用第三方网关时，需确认它支持对应协议，且 API Key 有权访问所选模型。

工作台请求 `POST /api/v1/query`，用 `Accept: text/event-stream, application/json` 优先接收阶段进度、来源和回答，也能读取完整 JSON。自行调用 API 时，可用 `POST /api/v1/query/stream` 明确请求事件流，或对 `POST /api/v1/query` 指定 `Accept: application/json` 获取完整结果。

Ollama、OpenAI Chat Completions、Responses、Anthropic Messages 和 Gemini 均已实现流式生成。使用兼容网关时，请确认它支持所选协议的流式输出。连接测试通过后，还可在工作台用示例资料发起一次提问，确认能收到完整回答。

Responses 设置 `store=false`。Anthropic 使用 `x-api-key` 和 `anthropic-version: 2023-06-01`，单次回答最多请求 2048 个输出 token。Gemini 用 `x-goog-api-key` 请求头传 Key。这三种适配器只提取回答正文，跳过推理、工具调用和 Gemini thought 内容。无正文、被拦截或无效响应会报模型错误。

流式回答必须包含非空正文和结束标记。Ollama 需要 `done: true`，若提供 `done_reason`，其值必须为 `stop`。OpenAI Chat 需要 `finish_reason: "stop"` 以及 `[DONE]`。缺少结束标记或回答被截断时，工作台会提示生成失败。非流式请求也会校验服务返回的结束状态，但兼容网关完全省略这些字段时，适配器接受非空正文，无法判断回答是否被截断。

模型服务需要支持选定的协议；聊天模型和向量模型应分别支持对应任务。自建 vLLM、LM Studio 或其他服务只要提供相应的 OpenAI 兼容端点，即可通过此入口连接。

连续追问使用同一个回答模型先补全检索问题，再根据检索来源生成回答，比独立问答多一次模型请求。使用云端回答服务时，选入前文的历史问答也会发送至该服务。历史选择与参数限制见[连续问答与会话](conversation.md)。

如果只有聊天 API，可以将回答生成连接云端，将向量模型设为“本机小型向量模型（CPU）”。先执行 `pip install -e ".[local-embeddings]"`，模型名称使用 `BAAI/bge-small-zh-v1.5`。它通过 FastEmbed / ONNX Runtime 在 CPU 计算向量，不需要 Ollama、PyTorch 或显卡。首次测试或上传会下载约 90 MB 模型，此后复用本机缓存；向量计算不发送文档到云端。回答生成仍会将检索到的片段发送到配置的聊天 API。

模型缓存默认位于 `%LOCALAPPDATA%/rag-learning/fastembed`（其他系统为 `~/.cache/rag-learning/fastembed`），可以通过 `FASTEMBED_CACHE_PATH` 指定目录。首次下载需要联网。模型按需加载并在当前进程复用，更换向量模型后仍需重建索引。

## 获取可用模型

在回答生成或向量模型中填写服务类型、地址和所需 Key 后，点击“获取模型列表”，再从“可用模型”中选择。模型名称可以先留空，也可继续手动填写。查询只使用所选一路的草稿配置；相同服务和地址下会使用已保存的 Key。查询和选择都不会保存配置，选定后可测试连接，再保存。

Ollama 读取已安装的模型；OpenAI Chat / Responses 和 OpenAI 兼容向量服务读取 `/models`；Anthropic、Gemini 使用各自的模型列表接口，Gemini 只保留支持 `generateContent` 的模型。本机 FastEmbed 返回当前支持的小型模型，不触发下载或加载。重排暂不提供列表入口。OpenAI 兼容服务返回的列表可能同时含聊天和向量模型，需通过对应的连接测试确认所选模型支持当前任务。

修改协议、地址、Key 或清除密钥后，旧列表会移除，需重新获取。空列表或服务不提供列表接口时，可手动填写模型名称。分页查询最多读取 5 页、保留 500 个模型，并设置约 20 秒的查询预算；结果不完整时页面会提示。分页中途失败会报告错误，可手动重试；接口不返回上次查询结果或密钥。

## 配置与测试

切换服务类型时，页面按回答、向量、重排分别填入默认模型与地址，避免把本机向量模型名称带入 API 服务。向量默认示例分别为 Ollama 的 `bge-m3`、OpenAI 兼容接口的 `text-embedding-3-small`、本机的 `BAAI/bge-small-zh-v1.5`；重排默认示例为 Cohere 的 `rerank-v3.5`、CrossEncoder 的 `BAAI/bge-reranker-base`。这些只是初始值，仍需选择服务实际提供的模型。

同一设置面板内，切回曾编辑的服务会恢复该服务的地址和模型草稿，方便比较本机与远程配置。此草稿只在面板内存中保留，保存成功后以服务返回的配置为准；不缓存或恢复输入的密钥、模型列表与连接测试成功状态。密钥是否沿用仍取决于后端已保存的服务类型和地址是否一致。

1. 选择服务类型，填写完整的 `http://` 或 `https://` 地址、模型名和所需 Key。地址不能包含用户名、密码、查询参数或片段；鉴权使用 Key 字段。
2. 点击对应一路的“测试连接”。测试会实际调用该模型，用固定文本验证所选任务；不读取知识库，不保存配置。云端测试会产生一次对应的模型调用。
3. 点击“保存模型配置”。保存失败时保留原配置；在相同服务和地址下，留空保留原 Key；勾选“清除已保存的密钥”可移除。更换服务类型或地址时，旧 Key 会自动清除以免误发到新服务，要鉴权时请重新输入该服务的 Key。
4. 如果更换了向量模型、服务类型或地址，关闭面板并点击工作台的“重建索引”。成功前查询和上传会返回 `INDEX_REBUILD_REQUIRED`。仅修改生成或重排配置、仅轮换向量 Key，不要求重建。

保存不会自动调用 HTTP 模型服务，因此保存成功仅表示配置已应用；连接是否可用以“测试连接”和真实业务调用为准。本地 CrossEncoder 在启用时会加载模型，加载失败会保留原配置。

## 环境变量与保存位置

`.env` 提供启动默认值。两路独立地址可用 `GENERATION_BASE_URL` 和 `EMBEDDING_BASE_URL`，两路 Key 可用 `GENERATION_API_KEY` 和 `EMBEDDING_API_KEY`。`GENERATION_PROVIDER` 支持 `ollama`、`openai`、`openai_responses`、`anthropic`、`gemini`。Chat Completions 和 Responses 使用 `OPENAI_GENERATION_MODEL`；Ollama、Anthropic、Gemini 使用 `GENERATION_MODEL`。OpenAI 兼容向量使用 `OPENAI_EMBEDDING_MODEL`，Ollama 向量使用 `EMBEDDING_MODEL`。本机向量模型使用 `EMBEDDING_PROVIDER=fastembed`、`EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5`，不使用地址或 Key。

没有独立地址时，Ollama 使用 `OLLAMA_BASE_URL`，Chat Completions / Responses 使用 `OPENAI_BASE_URL`，Anthropic / Gemini 使用上表中的官方根地址。只有 Chat Completions / Responses 可回退到 `OPENAI_API_KEY`；Anthropic / Gemini 需设置 `GENERATION_API_KEY`，不会继承 OpenAI 的 Key。显式设置为空的独立 Key 表示无鉴权。

例如，使用 Anthropic 回答和本机向量，可设置：

```dotenv
GENERATION_PROVIDER=anthropic
GENERATION_MODEL=claude-sonnet-4-5
GENERATION_BASE_URL=https://api.anthropic.com/v1
GENERATION_API_KEY=
EMBEDDING_PROVIDER=fastembed
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
```

将实际 Key 填入本机 `.env` 或工作台。模型名以服务实际提供的名称为准。

工作台配置保存在 `DATA_DIR/model-settings.json`，优先于 `.env`，不改写 `.env`。密钥以明文保存在该本机文件中；接口只返回 `api_key_configured` 状态，页面不将密钥存入浏览器本地存储。备份或迁移数据目录时，应妥善保管该文件。要恢复环境变量默认值，先停止服务，再移除此文件并重启。

服务以单进程运行，默认监听本机回环地址。配置更改与文档管理、查询准备和索引操作共用进程内锁。连接测试使用配置快照独立运行，不改变正在使用的模型配置。

`scripts/evaluate.py` 的完整模式也读取同一 `DATA_DIR/model-settings.json`，向量与重排使用工作台保存的配置；没有保存文件时使用环境默认值。评估只初始化所需适配器，不调用回答生成模型、不改写配置。离线 `--lexical-only` 不读取此文件，保存配置损坏时仍可运行离线评估。

## 接口

- `GET /api/v1/model-settings`：三路配置、密钥配置状态与 `index_requires_rebuild`；响应禁止缓存。
- `PUT /api/v1/model-settings`：提交 `generation`、`embedding`、可选 `rerank`；每路包含 `provider`、`base_url`、`model`、可选 `api_key` 和 `clear_api_key`。省略重排配置时保留当前设置。
- `POST /api/v1/model-settings/test`：相同请求体加 `target`（`generation`、`embedding` 或 `rerank`）；仅测试指定一路，不提交其他字段中的修改。返回状态、目标与 `duration_ms`。
- `POST /api/v1/model-settings/models`：提交 `{ "target": "generation", "connection": { "provider": "openai", "base_url": "https://api.openai.com/v1" } }`；`target` 支持 `generation` 或 `embedding`，`connection` 也可含 `model`、`api_key` 和 `clear_api_key`，模型名允许省略或留空。返回 `{ "target": "generation", "models": [{ "id": "模型 ID" }], "truncated": false }`。查询不保存配置、不修改索引；所有响应禁止缓存。

字段错误返回 `MODEL_SETTINGS_INVALID`（422），本机保存失败返回 `MODEL_SETTINGS_SAVE_FAILED`（503），模型调用或本地重排加载失败返回 `PROVIDER_UNAVAILABLE`（502），参数结构校验失败返回 `VALIDATION_ERROR`。错误响应包含请求编号，不返回 Key 或上游原始异常。错误处理详见 [故障排查](troubleshooting.md)。
