"""FastAPI application and HTTP interface."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Generator, Iterator
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

from anyio import CancelScope
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, StreamingResponse

from .chunking import chunk_pages
from .config import Settings
from .conversation import normalize_history
from .ingestion import DocumentParseError, parse_document
from .model_settings import (
    ModelCatalogRequest,
    ModelSettingsRequest,
    ModelSettingsSaveError,
    ModelTestRequest,
    load_model_settings,
)
from .observability import (
    configure_logging,
    get_request_id,
    log_event,
    record_stage,
    request_id_context,
)
from .providers import ProviderError, create_providers
from .service import (
    DocumentScopeError,
    DocumentScopeNotFoundError,
    IndexMismatchError,
    IndexRebuildError,
    RAGService,
)
from .storage import ChromaVectorStore, SQLiteRepository

PROVIDER_ERROR_DETAIL = (
    "The configured RAG provider could not complete the request. "
    "Check provider availability and credentials."
)
INTERNAL_ERROR_DETAIL = (
    "The RAG service could not complete the request. "
    "Check the backend log using the request ID."
)


def _model_test_error_detail(
    target: str, error: ProviderError, *, catalog: bool = False,
) -> str:
    """Expose fixed diagnostic advice, never provider messages, URLs or credentials."""
    label = {"generation": "回答生成", "embedding": "向量模型", "rerank": "候选重排"}[target]
    messages = {
        "model_not_found": "模型不可用。请确认模型名称，以及当前密钥或分组是否有权使用该模型。",
        "endpoint_not_supported": (
            "接口或地址不存在，或不支持所选协议。请检查服务类型和 API 根地址。"
        ),
        "authentication": (
            "鉴权失败。请检查 API Key 和服务权限；更换服务类型或地址后需重新填写密钥。"
        ),
        "client_restricted": (
            "当前密钥或账号仅限 Codex 官方客户端，无法用于此 RAG 应用。"
            "请向服务商申请通用 API 分组或更换支持通用 API 的密钥。"
        ),
        "rate_limit": "请求受到限流。请检查服务额度或稍后重试。",
        "connection": "无法连接模型服务。请检查服务地址、网络和代理设置。",
        "timeout": "请求超时。请检查网络连接和模型服务状态后重试。",
        "invalid_response": "服务响应格式不符合所选协议。请确认该接口支持所选模型任务。",
        "request_rejected": "上游拒绝了请求。请检查模型名称和该服务支持的接口协议。",
        "upstream": "上游服务暂时不可用。请稍后重试或检查服务商状态。",
        "provider_error": "模型测试未完成。请检查模型配置和服务状态。",
    }
    if catalog:
        messages["provider_error"] = "请检查服务类型、API 根地址和密钥后重试。"
    action = "获取模型列表失败：" if catalog else ""
    detail = f"{label}：{action}{messages[error.error_code]}"
    if error.upstream_status is not None:
        detail += f"（上游 HTTP {error.upstream_status}）"
    return detail


class APIError(HTTPException):
    def __init__(self, status_code: int, detail: str, code: str):
        super().__init__(status_code=status_code, detail=detail)
        self.code = code


class _QueryEventIterator(Iterator[str]):
    """Serialize advancing and closing a generator shared with worker threads."""

    def __init__(self, events: Generator[str, None, None]):
        self._events = events
        self._lock = Lock()

    def __next__(self) -> str:
        with self._lock:
            return next(self._events)

    def close(self) -> None:
        with self._lock:
            self._events.close()


class _QueryStreamingResponse(StreamingResponse):
    """Close the sync SSE iterator even when ASGI cancels a send or loses the peer."""

    def __init__(self, events: Generator[str, None, None]):
        self._events = _QueryEventIterator(events)
        super().__init__(
            self._events,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette's threadpool adapter does not propagate cancellation to
            # sync generators. Shield cleanup from an already cancelled scope;
            # the iterator lock also handles native Task.cancel during next().
            with CancelScope(shield=True):
                await run_in_threadpool(self._events.close)


def _error_response(request: Request, status_code: int, detail: str, code: str, **kwargs):
    request.state.error_code = code
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "code": code, "request_id": get_request_id()},
        **kwargs,
    )


def _prefers_event_stream(accept: str) -> bool:
    qualities: dict[str, float] = {}
    for item in accept.lower().split(","):
        media_type, *parameters = item.split(";")
        quality = 1.0
        for parameter in parameters:
            name, _, value = parameter.partition("=")
            if name.strip() == "q":
                try:
                    quality = float(value.strip())
                except ValueError:
                    quality = 0.0
                if not 0 <= quality <= 1:
                    quality = 0.0
        media_type = media_type.strip()
        qualities[media_type] = max(qualities.get(media_type, 0.0), quality)
    # Keep JSON as the default unless the client explicitly requests SSE.
    stream_quality = qualities.get("text/event-stream", 0.0)
    json_quality = qualities.get(
        "application/json", qualities.get("application/*", qualities.get("*/*", 0.0)),
    )
    return stream_quality > 0 and stream_quality >= json_quality


class ConversationTurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=4000)]
    answer: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=8000)]

    @field_validator("question", "answer")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Conversation text must not be blank")
        return value


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    include_debug: bool = False
    document_ids: list[Annotated[str, StringConstraints(
        strict=True, strip_whitespace=True, min_length=1, max_length=128,
    )]] | None = Field(default=None, min_length=1, max_length=100)
    history: list[ConversationTurnRequest] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def bounded_history(self):
        normalize_history([turn.model_dump() for turn in self.history])
        return self


class ErrorResponse(BaseModel):
    detail: str
    code: str
    request_id: str


def create_service(settings: Settings | None = None) -> RAGService:
    settings = load_model_settings(settings or Settings.from_env())
    settings.validate()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    embedder, generator, reranker = create_providers(settings)
    repository = SQLiteRepository(settings.sqlite_path)
    vector_store = ChromaVectorStore(
        settings.chroma_dir,
        repository.get_index_fingerprint() or embedder.fingerprint,
        collection_name=repository.get_index_collection_name(),
    )
    try:
        return RAGService(
            settings=settings,
            repository=repository,
            vector_store=vector_store,
            embedder=embedder,
            generator=generator,
            reranker=reranker,
        )
    except BaseException:
        vector_store.close()
        raise


def create_app(service: RAGService | None = None) -> FastAPI:
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or create_service()
        try:
            yield
        finally:
            if service is None:
                with CancelScope(shield=True):
                    await run_in_threadpool(app.state.service.close)

    app = FastAPI(
        title="RAG 学习项目",
        description="一个可拆解学习的检索增强生成服务：BM25、向量检索、RRF 与重排。",
        version="0.1.0",
        lifespan=lifespan,
        responses={
            422: {"model": ErrorResponse, "description": "Request validation failed"},
            "default": {"model": ErrorResponse, "description": "RAG request failed"},
        },
    )

    @app.middleware("http")
    async def correlate_request(request: Request, call_next):
        with request_id_context(uuid.uuid4().hex):
            started = perf_counter()
            error_type = None
            try:
                response = await call_next(request)
            except Exception as exc:
                error_type = type(exc).__name__
                response = _error_response(request, 500, INTERNAL_ERROR_DETAIL, "INTERNAL_ERROR")
            response.headers["X-Request-ID"] = get_request_id()
            route = request.scope.get("route")
            if getattr(route, "path", None) == "/api/v1/model-settings/models":
                response.headers["Cache-Control"] = "no-store"
            log_event(
                "request_completed",
                level=logging.ERROR if response.status_code >= 500 else logging.INFO,
                method=request.method,
                route=getattr(route, "path", "unmatched"),
                status_code=response.status_code,
                code=getattr(request.state, "error_code", None),
                duration_ms=round((perf_counter() - started) * 1000, 3),
                error_type=error_type,
            )
            return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        default_codes = {
            404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 413: "FILE_TOO_LARGE",
            422: "VALIDATION_ERROR", 503: "SERVICE_NOT_READY",
        }
        code = getattr(exc, "code", default_codes.get(exc.status_code, "HTTP_ERROR"))
        detail = exc.detail if isinstance(exc.detail, str) else "The request could not be completed"
        return _error_response(request, exc.status_code, detail, code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return _error_response(
            request, 422, "Request validation failed. Check the request fields and file selection.",
            "VALIDATION_ERROR",
        )

    cors_origins = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "Accept"],
        expose_headers=["X-Request-ID"],
    )

    def get_service() -> RAGService:
        current = getattr(app.state, "service", None)
        if current is None:
            raise APIError(503, "RAG service is not ready", "SERVICE_NOT_READY")
        return current

    @app.get("/health")
    def health():
        return get_service().health()

    @app.get("/api/v1/model-settings")
    def model_settings():
        return JSONResponse(get_service().model_settings(), headers={"Cache-Control": "no-store"})

    def model_configuration_error(
        operation, *, target: str | None = None, catalog: bool = False,
    ):
        try:
            return operation()
        except ProviderError as exc:
            detail = (
                _model_test_error_detail(target, exc, catalog=catalog)
                if target else PROVIDER_ERROR_DETAIL
            )
            raise APIError(502, detail, "PROVIDER_UNAVAILABLE") from exc
        except ModelSettingsSaveError as exc:
            raise APIError(
                503, "Model settings could not be saved. Check local storage and retry.",
                "MODEL_SETTINGS_SAVE_FAILED",
            ) from exc
        except ValueError as exc:
            raise APIError(
                422, "Check the provider, HTTP service address, model name and credentials.",
                "MODEL_SETTINGS_INVALID",
            ) from exc

    @app.put("/api/v1/model-settings")
    def update_model_settings(request: ModelSettingsRequest):
        result = model_configuration_error(lambda: get_service().update_model_settings(request))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/model-settings/test")
    def test_model_connection(request: ModelTestRequest):
        return model_configuration_error(
            lambda: get_service().test_model_connection(request), target=request.target,
        )

    @app.post("/api/v1/model-settings/models")
    def list_models(request: ModelCatalogRequest):
        result = model_configuration_error(
            lambda: get_service().list_models(request), target=request.target, catalog=True,
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/documents", status_code=201)
    async def upload_document(file: Annotated[UploadFile, File()]):
        contents = await file.read(get_service().settings.max_upload_bytes + 1)
        if len(contents) > get_service().settings.max_upload_bytes:
            raise APIError(
                413, "Uploaded file exceeds the configured size limit", "FILE_TOO_LARGE"
            )
        try:
            document = await run_in_threadpool(
                get_service().ingest, file.filename or "upload", contents,
            )
            return {
                "document_id": document.document_id,
                "filename": document.filename,
                "size_bytes": document.size_bytes,
                "chunk_count": document.chunk_count,
                "created_at": document.created_at,
            }
        except ProviderError as exc:
            raise APIError(502, PROVIDER_ERROR_DETAIL, "PROVIDER_UNAVAILABLE") from exc
        except DocumentParseError as exc:
            raise APIError(400, str(exc), "INVALID_DOCUMENT") from exc
        except ValueError as exc:
            raise APIError(
                400, "The document could not be processed. Check its format and text content.",
                "INVALID_DOCUMENT",
            ) from exc
        except IndexMismatchError as exc:
            raise APIError(409, str(exc), "INDEX_REBUILD_REQUIRED") from exc

    @app.post("/api/v1/chunk-preview")
    async def chunk_preview(
        file: Annotated[UploadFile, File()],
        strategy: Literal["paragraph", "fixed", "markdown_heading"] = "paragraph",
        max_chars: int = Query(default=800, ge=80, le=4000),
        overlap: int = Query(default=120, ge=0, le=3999),
    ):
        contents = await file.read(get_service().settings.max_upload_bytes + 1)
        if len(contents) > get_service().settings.max_upload_bytes:
            raise APIError(
                413, "Uploaded file exceeds the configured size limit", "FILE_TOO_LARGE"
            )
        if overlap >= max_chars:
            raise APIError(422, "overlap must be smaller than max_chars", "VALIDATION_ERROR")
        try:
            with record_stage("parse"):
                pages = await run_in_threadpool(
                    parse_document, file.filename or "preview.txt", contents
                )
            with record_stage("chunking"):
                pieces = await run_in_threadpool(
                    chunk_pages,
                    pages,
                    max_chars=max_chars,
                    overlap=overlap,
                    strategy=strategy,
                )
            return {
                "filename": file.filename or "preview.txt",
                "strategy": strategy,
                "max_chars": max_chars,
                "overlap": overlap,
                "chunk_count": len(pieces),
                "chunks": [
                    {"index": index, "text": text, "page_number": page}
                    for index, (text, page) in enumerate(pieces)
                ],
            }
        except DocumentParseError as exc:
            raise APIError(400, str(exc), "INVALID_DOCUMENT") from exc
        except ValueError as exc:
            raise APIError(400, "The document could not be processed", "INVALID_DOCUMENT") from exc

    @app.get("/api/v1/documents")
    def list_documents():
        return [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "size_bytes": document.size_bytes,
                "chunk_count": document.chunk_count,
                "created_at": document.created_at,
            }
            for document in get_service().list_documents()
        ]

    @app.get("/api/v1/documents/{document_id}/chunks")
    def get_document_chunks(
        document_id: str,
        page: int | None = Query(default=None, ge=1),
        page_size: int | None = Query(default=None, ge=1, le=100),
        q: str | None = Query(default=None, max_length=500),
    ):
        payload = get_service().get_document_chunks(
            document_id, page=page, page_size=page_size, query=q,
        )
        if payload is None:
            raise APIError(404, "Document not found", "DOCUMENT_NOT_FOUND")
        return payload

    @app.delete("/api/v1/documents/{document_id}", status_code=204)
    def delete_document(document_id: str):
        if not get_service().delete_document(document_id):
            raise APIError(404, "Document not found", "DOCUMENT_NOT_FOUND")
        return None

    def _sse_event(payload: dict[str, object]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False, allow_nan=False)}\n\n"

    def _stream_query(request: QueryRequest, *, route_path: str) -> StreamingResponse:
        question = request.question.strip()
        if not question:
            raise APIError(
                422, "Question must contain non-whitespace characters", "VALIDATION_ERROR",
            )
        service_instance = get_service()
        request_id = get_request_id() or uuid.uuid4().hex
        history_payload = (
            [turn.model_dump() for turn in request.history] if request.history else None
        )

        def generate_events():
            started = perf_counter()
            terminal_status = 200
            terminal_code: str | None = None
            error_type: str | None = None
            completed = False
            stream = service_instance.query_stream(
                question,
                top_k=request.top_k,
                include_debug=request.include_debug,
                document_ids=request.document_ids,
                history=history_payload,
            )
            try:
                while True:
                    try:
                        with request_id_context(request_id):
                            event = next(stream)
                    except StopIteration:
                        completed = True
                        return
                    except DocumentScopeError as exc:
                        terminal_status, terminal_code, error_type = (
                            422, "VALIDATION_ERROR", type(exc).__name__,
                        )
                        completed = True
                        yield _sse_event({
                            "type": "error", "status": 422, "code": "VALIDATION_ERROR",
                            "detail": "Invalid document query scope", "request_id": request_id,
                        })
                        return
                    except DocumentScopeNotFoundError as exc:
                        terminal_status, terminal_code, error_type = (
                            404, "DOCUMENT_NOT_FOUND", type(exc).__name__,
                        )
                        completed = True
                        yield _sse_event({
                            "type": "error", "status": 404, "code": "DOCUMENT_NOT_FOUND",
                            "detail": "Selected documents are no longer available",
                            "request_id": request_id,
                        })
                        return
                    except IndexMismatchError as exc:
                        terminal_status, terminal_code, error_type = (
                            409, "INDEX_REBUILD_REQUIRED", type(exc).__name__,
                        )
                        completed = True
                        yield _sse_event({
                            "type": "error", "status": 409, "code": "INDEX_REBUILD_REQUIRED",
                            "detail": str(exc), "request_id": request_id,
                        })
                        return
                    except (ProviderError, ValueError) as exc:
                        terminal_status, terminal_code, error_type = (
                            502, "PROVIDER_UNAVAILABLE", type(exc).__name__,
                        )
                        completed = True
                        yield _sse_event({
                            "type": "error", "status": 502, "code": "PROVIDER_UNAVAILABLE",
                            "detail": PROVIDER_ERROR_DETAIL, "request_id": request_id,
                        })
                        return
                    except Exception as exc:
                        terminal_status, terminal_code, error_type = (
                            500, "INTERNAL_ERROR", type(exc).__name__,
                        )
                        completed = True
                        yield _sse_event({
                            "type": "error", "status": 500, "code": "INTERNAL_ERROR",
                            "detail": INTERNAL_ERROR_DETAIL, "request_id": request_id,
                        })
                        return
                    if event.get("type") == "done":
                        # Clients may stop reading immediately after this terminal frame.
                        completed = True
                    yield _sse_event(event)
            finally:
                with request_id_context(request_id):
                    try:
                        stream.close()
                    finally:
                        if not completed and terminal_code is None:
                            terminal_code = "CLIENT_DISCONNECTED"
                        log_event(
                            "stream_completed",
                            level=logging.ERROR if terminal_status >= 500 else logging.INFO,
                            method="POST",
                            route=route_path,
                            status_code=terminal_status,
                            code=terminal_code,
                            duration_ms=round((perf_counter() - started) * 1000, 3),
                            error_type=error_type,
                        )

        return _QueryStreamingResponse(generate_events())

    @app.post("/api/v1/query/stream")
    def query_stream(request: QueryRequest):
        return _stream_query(request, route_path="/api/v1/query/stream")

    @app.post("/api/v1/query")
    def query(http_request: Request, request: QueryRequest):
        if _prefers_event_stream(http_request.headers.get("accept", "")):
            return _stream_query(request, route_path="/api/v1/query")
        question = request.question.strip()
        if not question:
            raise APIError(
                422, "Question must contain non-whitespace characters", "VALIDATION_ERROR",
            )
        try:
            return get_service().query(
                question, top_k=request.top_k, include_debug=request.include_debug,
                document_ids=request.document_ids,
                **({"history": [turn.model_dump() for turn in request.history]}
                   if request.history else {}),
            )
        except DocumentScopeError as exc:
            raise APIError(422, "Invalid document query scope", "VALIDATION_ERROR") from exc
        except DocumentScopeNotFoundError as exc:
            raise APIError(
                404, "Selected documents are no longer available", "DOCUMENT_NOT_FOUND",
            ) from exc
        except ProviderError as exc:
            raise APIError(502, PROVIDER_ERROR_DETAIL, "PROVIDER_UNAVAILABLE") from exc
        except ValueError as exc:
            raise APIError(502, PROVIDER_ERROR_DETAIL, "PROVIDER_UNAVAILABLE") from exc
        except IndexMismatchError as exc:
            raise APIError(409, str(exc), "INDEX_REBUILD_REQUIRED") from exc

    @app.post("/api/v1/index/rebuild")
    def rebuild_index(reparse_documents: bool = False):
        try:
            count = (
                get_service().rebuild_index(reparse_documents=True)
                if reparse_documents else get_service().rebuild_index()
            )
            return {"status": "ok", "chunks_reembedded": count}
        except DocumentParseError as exc:
            raise APIError(
                400, "Original documents could not be parsed. Check retained uploads or re-upload.",
                "INVALID_DOCUMENT",
            ) from exc
        except ProviderError as exc:
            raise APIError(502, PROVIDER_ERROR_DETAIL, "PROVIDER_UNAVAILABLE") from exc
        except IndexRebuildError as exc:
            raise APIError(503, str(exc), "INDEX_REBUILD_FAILED") from exc
        except ValueError as exc:
            raise APIError(502, PROVIDER_ERROR_DETAIL, "PROVIDER_UNAVAILABLE") from exc

    return app


app = create_app()
