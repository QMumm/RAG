# RAG Learning Project

基于 FastAPI 和 React 的中文文档问答与 RAG 实验项目。将本地文档构建为知识库，通过 BM25 与向量混合检索生成带来源的回答，并在工作台中查看切分、召回、融合和重排结果。

适合搭建个人文档问答工具，也适合通过可视化实验理解检索增强生成（Retrieval-Augmented Generation）的完整流程。

## 核心功能

- **多格式文档**：支持 TXT、Markdown、PDF、DOCX，提供上传、删除、重新解析、资料筛选与已入库切分片段预览；PDF 引用保留页码。
- **切分实验**：支持段落感知、固定长度和 Markdown 标题切分，可调整长度与重叠并预览结果。
- **混合检索**：结合 BM25 和 Chroma 向量检索，通过 RRF 融合排名，可选 CrossEncoder 或 Cohere 重排。
- **可追溯问答**：支持按单份或多份资料提问，补充命中片段的相邻上下文，展示来源正文与页码范围。
- **连续问答**：结合最近同资料范围的问答理解追问，重新检索后生成回答；自动保存当前页签的对话、草稿与资料选择。
- **阅读与整理**：支持 Markdown 表格和代码块、引用定位、回答与代码复制，以及 Markdown 对话导出。
- **灵活模型配置**：回答支持 Ollama、OpenAI Chat Completions / Responses、Anthropic Messages 和 Gemini；向量与重排服务可独立选择。
- **检索过程可视化**：流式展示回答与阶段进度，支持调节检索片段数（Top-K），查看各阶段候选、相对分值条、RRF/精排排名来源与耗时占比，并支持浅色 / 深色主题切换。
- **持久化与评估**：使用 SQLite 和 Chroma 保存资料及索引，支持索引重建、离线检索评估与基线回归检查。

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 后端 | Python、FastAPI、Pydantic |
| 前端 | React、TypeScript、Vite |
| 存储 | SQLite、Chroma |
| 检索 | jieba、BM25、向量检索、RRF |
| 测试 | pytest、Vitest、Testing Library、GitHub Actions |

## 快速开始

以下命令在项目根目录的 Windows PowerShell 中执行。

### 环境要求

- Python 3.11 或 3.12
- Node.js 20、npm
- Ollama（默认模型方案）；也可使用[其他模型服务](docs/model-configuration.md)

### 1. 安装后端依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

### 2. 准备模型并启动后端

安装并启动 [Ollama](https://ollama.com/)，下载默认回答模型和向量模型：

```powershell
ollama pull qwen2.5:3b
ollama pull bge-m3
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

后端地址为 `http://127.0.0.1:8000`，交互式 API 文档位于 [Swagger UI](http://127.0.0.1:8000/docs)。

### 3. 启动前端

另开一个 PowerShell 窗口，进入项目根目录：

```powershell
cd frontend
npm ci
npm run dev
```

打开终端显示的地址，默认为 [http://127.0.0.1:5173](http://127.0.0.1:5173)。开发服务器将 `/api` 和 `/health` 请求代理到后端；如需更改后端地址，在 `frontend/.env.local` 中设置 `VITE_BACKEND_URL`。

### 4. 上传资料并提问

1. 在“模型设置”中检查回答与向量配置，测试连接后保存。
2. 上传文档，可先使用仓库中的 [RAG 示例资料](data/examples/rag_intro.md)。
3. 输入“RAG 的两个主要阶段是什么？”，或选择问题模板并填写具体内容。
4. 展开来源核对回答依据，打开检索链路查看各阶段结果。

在资料列表中勾选文件可限定提问范围。“切分实验”可独立预览不同切分参数，不修改知识库。

点击资料旁的片段预览按钮可按页加载已入库正文，每页最多 50 段，支持直接跳页。关键词和 PDF 页码筛选覆盖整份文档，例如输入「第 121 页」可定位该页片段。筛选后回到第一页，片段编号与复制内容保持原样。加载失败时可按原页码和筛选条件重试。

检索链路中，每个阶段的候选每页显示 8 项，可翻页查看全部结果及完整原文。分值条始终与该阶段的全部候选比较，切换所检查的问题后回到第一页。

回答支持 Markdown 标题、列表、表格和代码块，点击 `[1]`、`[2]` 等引用编号可定位来源。可复制回答或代码，并将对话与来源导出为 Markdown。

支持连续追问，例如先问“RAG 的两个阶段是什么？”，再问“展开第二点”。系统结合最近同资料范围的问答补全检索问题，每轮重新检索来源。当前页签自动保存问答与草稿，刷新后可恢复；长期保存可使用导出功能。停止回答、修改问题、重试及保存规则见[连续问答与会话](docs/conversation.md)。

## 模型与配置

模型设置支持分别配置回答生成、向量模型和可选重排器，填写服务地址、模型 ID 和 API Key。回答与向量模型可获取服务提供的模型列表，也可手动填写。

| 用途 | 支持的服务 |
| --- | --- |
| 回答生成 | Ollama、OpenAI Chat Completions、OpenAI Responses、Anthropic Messages、Gemini |
| 向量嵌入 | Ollama、OpenAI 兼容接口、FastEmbed 本地 CPU 模型 |
| 候选重排 | 关闭重排、CrossEncoder、Cohere |

也可通过 [.env.example](.env.example) 配置默认值。常用配置包括：

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `GENERATION_PROVIDER` | 回答生成服务 | `ollama` |
| `EMBEDDING_PROVIDER` | 向量服务 | `ollama` |
| `RERANK_PROVIDER` | 重排服务 | `none` |
| `DATA_DIR` | 文档、索引及模型设置的保存目录 | `./data` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 上传时的切分长度与重叠字符数 | `800` / `120` |
| `RETRIEVAL_CANDIDATES` | 每路检索候选数 | `20` |
| `DEFAULT_TOP_K` | 默认用于回答的检索结果数 | `5` |

工作台保存的模型设置优先于 `.env`，存放于 `DATA_DIR/model-settings.json`，其中 API Key 以本机明文保存。修改向量服务、地址或模型后需重建索引；只更换回答模型或密钥无需重建。

使用 FastEmbed 或 CrossEncoder 时，分别安装对应的可选依赖：

```powershell
pip install -e ".[local-embeddings]"
pip install -e ".[local-reranker]"
```

完整的协议、地址、密钥规则与配置示例见[模型配置](docs/model-configuration.md)。

服务默认供本机使用，无身份认证，同一数据目录使用单进程运行。使用云端模型时，问题、用于追问的历史问答、文档片段或向量请求会发送至对应服务。PDF 处理依赖可提取的文本层，扫描件需要先进行 OCR。

## API

完整请求与响应结构可在后端启动后查看 [Swagger UI](http://127.0.0.1:8000/docs)。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health` | 查看服务、模型、文档与索引状态 |
| `GET /api/v1/documents` | 获取文档列表 |
| `GET /api/v1/documents/{document_id}/chunks` | 查看已入库文档的切分片段与字数统计 |
| `POST /api/v1/documents` | 上传文档并建立索引 |
| `DELETE /api/v1/documents/{document_id}` | 删除文档及其索引 |
| `POST /api/v1/chunk-preview` | 预览文本切分 |
| `POST /api/v1/query` | 检索并生成回答（请求头含 `Accept: text/event-stream` 时返回 SSE 流） |
| `POST /api/v1/query/stream` | 流式检索并逐段输出阶段进度、来源证据与回答（SSE） |
| `POST /api/v1/index/rebuild` | 重建向量索引，可选重新解析文档 |
| `GET /api/v1/model-settings` | 获取模型配置，不返回密钥原文 |
| `PUT /api/v1/model-settings` | 保存并应用模型配置 |
| `POST /api/v1/model-settings/test` | 测试模型连接 |
| `POST /api/v1/model-settings/models` | 获取模型列表 |

片段接口示例为 `GET /api/v1/documents/{document_id}/chunks?page=2&page_size=50&q=BM25`。传入以下任一参数即启用分页，省略全部参数时沿用完整文档响应。

| 参数 | 说明 |
| --- | --- |
| `page` | 从 1 开始，默认 1。超出末页时返回末页，无匹配时返回第 1 页和空数组 |
| `page_size` | 每页 1–100 段，默认 50 |
| `q` | 最多 500 个字符，忽略首尾空白与大小写，按字面内容匹配正文或 PDF 页码标签 |

分页响应的 `page` 和 `page_size` 表示实际页码和每页容量。`matched_count` 是筛选后的总段数，`chunks` 仅含当页片段，`index` 保留原文从 0 开始的序号。`chunk_count`、`total_chars`、`min_chars`、`max_chars` 和 `max_page` 始终按整份文档统计，其中 `max_page` 是已入库片段中的最大 PDF 页码，没有页码时为 `null`。

上传示例资料：

```powershell
curl.exe -F "file=@data/examples/rag_intro.md" http://127.0.0.1:8000/api/v1/documents
```

在 Swagger UI 中向 `POST /api/v1/query` 提交：

```json
{
  "question": "RAG 的两个主要阶段是什么？",
  "top_k": 5,
  "include_debug": true
}
```

响应包含 `answer` 和 `sources`；开启 `include_debug` 后返回检索阶段数据。通过 `document_ids` 限定资料范围，具体规则见[按资料范围提问](docs/document-scope.md)。

通过可选的 `history` 传入之前已完成的问答，可让 API 理解连续追问：

```json
{
  "question": "展开第二点",
  "history": [
    {
      "question": "RAG 的两个阶段是什么？",
      "answer": "1. 索引阶段：解析、切分和保存向量。2. 查询阶段：召回资料并生成回答。"
    }
  ],
  "include_debug": true
}
```

`history` 按时间顺序传入，最多 3 轮，总计不超过 12000 个字符。追问使用当前回答模型补全检索问题，再按本次资料范围检索；省略 `history` 时执行独立问答。字段限制、范围规则与调试示例见[连续问答与会话](docs/conversation.md)。

## 测试与评估

在项目根目录使用已安装开发依赖的虚拟环境运行代码检查与后端测试。

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m pytest
```

从项目根目录运行前端测试与生产构建。首次安装或锁文件变动后先运行 `npm --prefix frontend ci`。

```powershell
npm --prefix frontend test
npm --prefix frontend run build
```

在项目根目录执行离线 BM25 评估与基线比较：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --lexical-only --baseline docs/evaluation-baseline.json --output evaluation-report.json --comparison-output evaluation-comparison.json
```

自动测试与离线 BM25 评估无需启动模型服务。去掉 `--lexical-only` 可评估向量检索、RRF 和已配置的重排器，需要相应模型服务；评估不调用回答生成模型。

内置教学集包含 6 篇资料、35 个问题，输出 P@k、R@k、nDCG@k、Hit@k 和 MRR。评估结果用于比较实验与检索回归，详见[检索评估与回归检查](docs/evaluation-regression.md)。使用实际模型检查上传、问答、重建与删除流程，参见[端到端测试](docs/smoke-test.md)。

## 上传 GitHub 前的检查

先按[测试与评估](#测试与评估)运行 Ruff、后端测试、前端测试、生产构建和 BM25 基线比较。仓库的 [GitHub Actions 工作流](.github/workflows/ci.yml)会在推送和创建拉取请求时运行这些检查，使用 Python 3.11 和 Node.js 20。

在项目根目录检查工作区，特别留意 `??` 标记的新文件。新增的前端组件、接口校验模块和回归测试需要随引用它们的代码一起提交。

```powershell
git status --short --untracked-files=all
git diff --check
.\.venv\Scripts\python.exe scripts/check_release_safety.py
```

按文件选择要暂存的改动。保留 `.env.example`、`frontend/package-lock.json`、`data/examples/` 和 `data/evaluation/`。本机的 `.env`、上传原件、知识库、模型设置、依赖目录和构建产物应留在本地。自定义 `DATA_DIR` 时也要检查该目录是否会被 Git 收录。

暂存后核对即将提交的文件和差异，再运行一次发布检查。

```powershell
git diff --cached --stat
git diff --cached --check
.\.venv\Scripts\python.exe scripts/check_release_safety.py
```

发布脚本检查已跟踪文件、未被忽略的新文件和已暂存的改动，识别常见本地文件路径和项目使用的 API Key 赋值。它不会检查提交历史或识别所有敏感内容。分享日志、评估报告和示例文档前，请人工复核正文。检查失败时参考[故障排查](docs/troubleshooting.md#发布检查与本地清理)。

## 项目结构

```text
.
├── src/rag_learning/   # 后端：解析、检索、模型适配与存储
├── frontend/           # React 工作台
├── data/examples/      # 示例资料
├── data/evaluation/    # 版本化教学评估集
├── docs/               # 使用指南与设计说明
├── scripts/            # 发布检查、评估与端到端测试脚本
├── tests/              # 后端测试
└── main.py             # FastAPI 入口
```

## 文档

- [架构与数据流](docs/architecture.md)：模块职责、查询流程与索引恢复机制。
- [模型配置](docs/model-configuration.md)：本地与云端模型的连接方式。
- [连续问答与会话](docs/conversation.md)：连续追问、刷新恢复、来源定位与对话导出。
- [按资料范围提问](docs/document-scope.md)：范围选择与 API 参数。
- [PDF 文本提取与重新解析](docs/pdf-text-recovery.md)：文本处理机制与资料维护。
- [RAG 学习路线](docs/learning-path.md)：切分、召回、融合、重排与评估实验。
- [检索评估与回归检查](docs/evaluation-regression.md)：指标、基线与 CI 配置。
- [端到端测试](docs/smoke-test.md)：使用实际模型验证完整流程。
- [故障排查](docs/troubleshooting.md)：错误码、索引恢复与日志定位。
- [路线图](docs/roadmap.md)：后续功能与改进方向。

## 许可证

本项目采用 [MIT License](LICENSE)。
