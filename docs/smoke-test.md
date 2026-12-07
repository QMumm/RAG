# 端到端测试（Windows）

`scripts/smoke.py` 面向已经启动的后端，通过实际配置的 provider 验证健康检查、临时上传、带调试查询、重建、重建后查询和删除清理。脚本仅使用 Python 标准库。以下步骤使用唯一临时数据目录和独立端口，不需要上传个人资料。

## 前提

在项目根目录按 README 安装 Python 3.11/3.12 虚拟环境和项目依赖。安装并启动 Ollama 桌面应用或 `ollama serve`，确认以下两个模型可用：

```powershell
ollama pull qwen2.5:3b
ollama pull bge-m3
ollama list
```

首次下载和模型载入可能较慢；先等待拉取命令成功，再启动后端。

## 窗口一：启动隔离后端

新开一个 PowerShell 窗口，进入项目根目录。下面的变量仅对该窗口及其子进程生效；每次运行都会产生一个新的临时 `DATA_DIR`：

```powershell
$env:DATA_DIR = Join-Path $env:TEMP ("rag-smoke-" + [guid]::NewGuid().ToString("N"))
$env:GENERATION_PROVIDER = "ollama"
$env:GENERATION_MODEL = "qwen2.5:3b"
$env:EMBEDDING_PROVIDER = "ollama"
$env:EMBEDDING_MODEL = "bge-m3"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:RERANK_PROVIDER = "none"
Write-Host "Smoke DATA_DIR: $env:DATA_DIR"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 18001
```

保留该窗口，等待日志显示 `Application startup complete`。使用单进程运行；同一个数据目录不应被其他后端实例共同写入。若端口已被占用，换一个空闲端口，并同步修改下面的 URL。

## 窗口二：检查就绪并执行

另开 PowerShell 窗口，进入同一个项目根目录。先检查就绪：

```powershell
Invoke-RestMethod http://127.0.0.1:18001/health
```

应返回 `status=ok`，且 `documents`、`chunks`、`indexed_vectors` 都为 `0`。然后保存本次执行记录并运行脚本：

```powershell
$smokeLog = Join-Path $env:TEMP ("rag-smoke-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
Start-Transcript -Path $smokeLog
.\.venv\Scripts\python.exe scripts/smoke.py --base-url http://127.0.0.1:18001 --timeout 300
$smokeExit = $LASTEXITCODE
Stop-Transcript
Write-Host "Exit code: $smokeExit; log: $smokeLog"
```

成功时退出码为 `0`，输出各操作的 `PASS`、客户端耗时（秒）、provider 阶段耗时（毫秒），最后显示 `PASS smoke workflow completed`。脚本要求回答非空、来源包含测试创建的临时文档，并检查检索阶段调试结构。测试覆盖接口与模型调用流程；回答质量需要结合来源核对或单独评估。

失败时退出码为 `1`，输出 `FAIL` 和处理提示。脚本在查询或重建失败时也会尝试清理使用唯一文件名创建的测试文档；上传已经提交但响应丢失时，会通过文档列表找回并清理。若提示 `Cleanup failed`，等后端未完成的请求结束后再查看文档列表，只处理提示中的 `rag-smoke-<唯一标记>.txt`。结束后在窗口一按 `Ctrl+C` 停止后端；脚本删除测试文档，不删除临时数据目录本身。

## 参数与常见问题

```powershell
.\.venv\Scripts\python.exe scripts/smoke.py --help
```

默认每个请求超时为 180 秒，可用 `--timeout` 增加冷启动等待时间。`--base-url` 指定后端地址。默认遇到非空知识库会在写入前停止；优先按上面的步骤新建临时目录。在已有测试知识库上执行时，可显式传入 `--allow-existing-documents`：这会重建全部已有文档的索引，但清理只删除脚本创建的临时文档，不删除运行前存在的文档。

| 现象 | 处理方法 |
| --- | --- |
| 连接失败或超时 | 确认窗口一仍在运行、端口一致，并检查后端日志；模型首次载入慢时增大 `--timeout` |
| HTTP 409 或 `needs_rebuild` | 使用全新的临时 `DATA_DIR`；已有知识库更换 embedding 配置后需先成功重建 |
| HTTP 413 | 检查 `MAX_UPLOAD_BYTES` 是否小到无法容纳测试文本 |
| HTTP 502 | 确认 Ollama 已启动，两个模型已拉取，provider 地址及配置一致；云端 provider 还需核对凭据 |
| HTTP 503 | 检查后端启动、本地磁盘空间与目录权限；索引重建存储或提交失败时原索引保留，修复后可重试 |
| 非空库被拒绝 | 新建隔离后端，或明确接受重建已有测试索引后使用 `--allow-existing-documents` |

对于更换 embedding 配置后失败的重建，健康状态仍为 `needs_rebuild`。可修复后再次调用重建接口；需要先恢复查询时，恢复原 embedding 配置并重启后端。索引切换的保证和单进程边界见 [架构说明](architecture.md)。
