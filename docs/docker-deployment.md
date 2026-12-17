# Docker Compose 部署

Docker Compose 会构建前端和 FastAPI 后端镜像。默认 Ollama 模型服务可按需启用，上传文件、索引、数据库和模型设置保存在 Docker 命名卷中。

## 准备配置

需要 Docker Engine 或 Docker Desktop，并安装 Docker Compose v2.24 或更新版本。

默认后端基础镜像为 `python:3.11-slim`。如果 Docker Hub 镜像代理返回 403 或无法拉取，可在构建时临时换用其他兼容镜像，例如 AWS Public ECR 上的 Python 官方镜像。

PowerShell：

```powershell
$env:PYTHON_BASE_IMAGE = "public.ecr.aws/docker/library/python:3.11-slim"
docker compose --profile local-models up -d --build
Remove-Item Env:PYTHON_BASE_IMAGE
```

Linux 或 macOS：

```shell
PYTHON_BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim docker compose --profile local-models up -d --build
```

在仓库根目录复制环境变量示例文件。

```powershell
Copy-Item .env.example .env
```

Linux 或 macOS 可运行 `cp .env.example .env`。默认使用 Compose 网络中的 Ollama。若使用云端模型，编辑 `.env` 设置对应的 provider、模型和 API Key。`.env` 不会打进镜像或提交到 Git。

## 使用 Ollama 本地模型

在仓库根目录构建并启动服务。

```shell
docker compose --profile local-models up -d --build
```

首次使用需下载默认回答模型和向量模型。

```shell
docker compose --profile local-models exec ollama ollama pull qwen2.5:3b
docker compose --profile local-models exec ollama ollama pull bge-m3
```

打开 <http://127.0.0.1:8080>，在“模型设置”中测试并保存配置。查看启动状态可运行 `docker compose --profile local-models ps`，查看日志可运行 `docker compose --profile local-models logs -f backend ollama`。

模型权重保存在 `ollama-models` 卷中。默认容器使用 CPU，推理速度取决于模型大小和宿主机资源。

## 使用云端模型

在 `.env` 中设置 provider 与凭据，例如使用 OpenAI 兼容服务时配置 `GENERATION_PROVIDER`、`EMBEDDING_PROVIDER` 和 `OPENAI_API_KEY`。随后启动前端和后端，不启用 Ollama profile。

```shell
docker compose up -d --build
```

`.env.example` 列出各 provider 的变量。后端容器会读取 `.env`，其中的密钥不会写入镜像。模型设置页面保存的配置优先于环境变量，并存放在 `rag-data` 卷中。

如果需要连接宿主机上运行的 Ollama，可在 `.env` 中设置 `DOCKER_OLLAMA_BASE_URL`，例如 Docker Desktop 环境使用 `http://host.docker.internal:11434`。宿主机 Ollama 还需允许来自 Docker 网络的连接。

## 服务与持久化

- 浏览器通过 Nginx 访问前端，`/api/` 和 `/health` 会转发给后端。流式问答关闭了 Nginx 响应缓冲。
- 后端只运行一个 Uvicorn worker，符合当前数据目录的单进程写入约束。
- `rag-data` 卷保存上传文件、SQLite 数据库、Chroma 索引和工作台模型设置。
- `ollama-models` 卷保存 Ollama 模型。云端模型部署不需要启用该服务。
- 默认只将 Web 端口绑定到 `127.0.0.1:8080`。可通过 `RAG_HTTP_PORT` 更改端口，通过 `RAG_BIND_ADDRESS` 更改绑定地址。

应用默认不提供用户认证。不要将端口直接暴露到公网。远程部署应使用 HTTPS、身份认证和访问控制，并限制防火墙开放范围。若提高 `MAX_UPLOAD_BYTES`，也要同步调整 `docker/nginx.conf` 中的 `client_max_body_size`。

停止服务但保留数据可运行 `docker compose down`。删除容器和命名卷会永久删除上传文件、索引、模型设置及 Ollama 模型权重，避免在需要保留数据时使用 `docker compose down -v`。
