"""Tests for SSE streaming queries, chunk inspection, provenance ranks, and SQLite batching."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.config import Settings
from rag_learning.models import Chunk, Document
from rag_learning.native_generation import (
    AnthropicGenerator,
    GeminiGenerator,
    OpenAIResponsesGenerator,
)
from rag_learning.providers import OllamaGenerator, OpenAIGenerator, ProviderError
from rag_learning.storage import SQLiteRepository


def _parse_sse(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


class _FakeStreamResponse:
    def __init__(self, lines: list[str], status_code: int = 200):
        self._lines = lines
        self.status_code = status_code
        self.text = "\n".join(lines)

    def read(self):
        return self.text.encode("utf-8")

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test")
            response = httpx.Response(self.status_code, text=self.text, request=request)
            raise httpx.HTTPStatusError("upstream failure", request=request, response=response)

    def iter_lines(self):
        yield from self._lines


def test_document_chunks_endpoint_and_404(tmp_path):
    service, _, _ = make_service(tmp_path)
    app = create_app(service)

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/documents",
            files={"file": ("notes.md", "第一段内容。\n\n第二段内容。".encode())},
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["document_id"]

        result = client.get(f"/api/v1/documents/{document_id}/chunks")
        assert result.status_code == 200
        body = result.json()
        assert body["document_id"] == document_id
        assert body["filename"] == "notes.md"
        assert body["chunk_count"] == len(body["chunks"]) >= 1
        assert body["total_chars"] == sum(item["char_count"] for item in body["chunks"])
        assert body["chunks"][0]["index"] == 0
        assert "第一段内容" in body["chunks"][0]["text"]

        missing = client.get("/api/v1/documents/does-not-exist/chunks")
        assert missing.status_code == 404
        assert missing.json()["code"] == "DOCUMENT_NOT_FOUND"


def test_health_exposes_active_generation_and_rerank_without_secrets(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(
        data_dir=tmp_path,
        generation_provider="openai",
        openai_generation_model="gpt-4o-mini",
        openai_api_key="super-secret-token",
        embedding_provider="ollama",
        embedding_model="bge-m3",
        rerank_provider="cross_encoder",
        rerank_model="BAAI/bge-reranker-base",
    )
    with TestClient(create_app(service)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["generation_model"] == "openai:gpt-4o-mini"
    assert body["embedding_model"] == "ollama:bge-m3"
    assert body["rerank_model"] == "cross_encoder:BAAI/bge-reranker-base"
    assert "super-secret-token" not in response.text


def test_debug_candidates_include_provenance_ranks(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(
        data_dir=tmp_path, chunk_size=250, chunk_overlap=30,
        retrieval_candidates=10, rerank_provider="cross_encoder",
    )
    service.ingest("lesson.md", b"BM25 and vector retrieval are fused by RRF.")

    debug = service.query("BM25 RRF", include_debug=True)["debug"]
    rrf_item = debug["stages"]["rrf"][0]
    rerank_item = debug["stages"]["rerank"][0]
    assert rrf_item["bm25_rank"] == 1
    assert rrf_item["vector_rank"] == 1
    assert rerank_item["bm25_rank"] == 1
    assert rerank_item["vector_rank"] == 1
    assert rerank_item["rrf_rank"] == 1


def test_sqlite_get_chunks_batches_over_variable_limit(tmp_path):
    repo = SQLiteRepository(tmp_path / "rag.sqlite3")
    doc = Document(
        "doc-many", "many.txt", str(tmp_path / "many.txt"), 100, 620, "2026-12-08T00:00:00Z",
    )
    chunks = [Chunk(f"doc-many:{i}", "doc-many", "many.txt", f"chunk {i}") for i in range(620)]
    repo.add_document(doc, chunks)

    # Include duplicates and >500 unique IDs to exercise batching.
    ids = [chunk.chunk_id for chunk in chunks] + ["doc-many:0", "doc-many:619"]
    loaded = repo.get_chunks(ids)
    assert len(loaded) == 620
    assert loaded["doc-many:0"].text == "chunk 0"
    assert loaded["doc-many:619"].text == "chunk 619"


def test_query_stream_endpoint_and_content_negotiation(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", "RAG 包括索引与查询两个阶段。".encode())

    class StreamingGenerator:
        def generate(self, question, context):
            return "fallback"

        def generate_stream(self, question, context):
            yield "RAG 包括"
            yield "索引与查询"
            yield "两个阶段 [1]。"

        def rewrite_query(self, question, history):
            return f"改写：{question}"

    service.generator = StreamingGenerator()
    with TestClient(create_app(service)) as client:
        stream_res = client.post(
            "/api/v1/query/stream",
            json={"question": "RAG 有哪些阶段？", "include_debug": True},
        )
        assert stream_res.status_code == 200
        assert stream_res.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(stream_res.text)
        types = [event["type"] for event in events]
        assert types == ["stage", "evidence", "stage", "delta", "delta", "delta", "done"]
        assert events[0]["stage"] == "retrieving"
        assert len(events[1]["sources"]) == 1
        assert events[2]["stage"] == "generating"
        assert "".join(e["text"] for e in events if e["type"] == "delta") == (
            "RAG 包括索引与查询两个阶段 [1]。"
        )
        assert events[-1]["answer"] == "RAG 包括索引与查询两个阶段 [1]。"
        assert events[-1]["debug"]["timings_ms"]["total"] >= 0

        # Content negotiation on /api/v1/query with Accept: text/event-stream.
        negotiated = client.post(
            "/api/v1/query",
            headers={"Accept": "text/event-stream, application/json"},
            json={
                "question": "展开说说",
                "include_debug": True,
                "history": [{"question": "RAG 是什么？", "answer": "检索增强生成。"}],
            },
        )
        assert negotiated.status_code == 200
        assert negotiated.headers["content-type"].startswith("text/event-stream")
        neg_events = _parse_sse(negotiated.text)
        assert [e["stage"] for e in neg_events if e["type"] == "stage"] == [
            "rewriting", "retrieving", "generating",
        ]
        assert neg_events[-1]["debug"]["query_context"]["retrieval_question"] == "改写：展开说说"


def test_query_stream_handles_provider_error_safely(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")

    class BrokenStreamGenerator:
        def generate(self, question, context):
            raise ProviderError("secret https://internal.example/v1 failure")

        def generate_stream(self, question, context):
            yield "partial "
            raise ProviderError("secret https://internal.example/v1 failure")

    service.generator = BrokenStreamGenerator()
    with TestClient(create_app(service)) as client:
        res = client.post("/api/v1/query/stream", json={"question": "retrieval?"})
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "PROVIDER_UNAVAILABLE"
    assert "internal.example" not in res.text


@pytest.mark.parametrize(
    ("generator", "lines", "expected"),
    [
        (
            OllamaGenerator("http://127.0.0.1:11434", "qwen2.5:3b"),
            [
                json.dumps({"message": {"content": "你好"}, "done": False}),
                json.dumps({"message": {"content": "世界"}, "done": True, "done_reason": "stop"}),
            ],
            "你好世界",
        ),
        (
            OpenAIGenerator("https://api.example/v1", "k", "gpt-4o-mini"),
            [
                'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"RAG"},"finish_reason":"stop"}]}',
                "data: [DONE]",
            ],
            "Hello RAG",
        ),
        (
            OpenAIResponsesGenerator("https://api.example/v1", "k", "gpt-4o-mini"),
            [
                'data: {"type":"response.output_text.delta","delta":"Part 1 "}',
                'data: {"type":"response.output_text.delta","delta":"Part 2"}',
                (
                    'data: {"type":"response.completed",'
                    '"response":{"status":"completed","error":null}}'
                ),
            ],
            "Part 1 Part 2",
        ),
        (
            AnthropicGenerator("https://api.example/v1", "k", "claude-sonnet-4-5"),
            [
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"A"}}',
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"B"}}',
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
                'data: {"type":"message_stop"}',
            ],
            "AB",
        ),
        (
            GeminiGenerator("https://api.example/v1beta", "k", "gemini-2.5-flash"),
            [
                'data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"secret"}]}}]}',
                (
                    'data: {"candidates":[{"content":{"parts":'
                    '[{"text":"Gem"}]},"finishReason":null}]}'
                ),
                (
                    'data: {"candidates":[{"content":{"parts":'
                    '[{"text":"ini"}]},"finishReason":"STOP"}]}'
                ),
            ],
            "Gemini",
        ),
    ],
)
def test_provider_streaming_adapters(monkeypatch, generator, lines, expected):
    @contextmanager
    def fake_stream(*args, **kwargs):
        yield _FakeStreamResponse([part for line in lines for part in (line, "")])

    monkeypatch.setattr(httpx, "stream", fake_stream)
    chunks = list(generator.generate_stream("question", "context"))
    assert "".join(chunks) == expected


def test_query_stream_empty_kb_with_history_skips_rewriting_stage(tmp_path):
    service, _, _ = make_service(tmp_path)
    rewrite_called = []

    class GuardedGenerator:
        def generate(self, question, context):
            raise AssertionError("Should not generate on empty KB")

        def rewrite_query(self, question, history):
            rewrite_called.append(True)
            return question

    service.generator = GuardedGenerator()
    with TestClient(create_app(service)) as client:
        res = client.post(
            "/api/v1/query/stream",
            json={
                "question": "展开说说",
                "history": [{"question": "RAG 是什么？", "answer": "检索增强生成。"}],
            },
        )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert [event["type"] for event in events] == ["done"]
    assert rewrite_called == []


def test_query_stream_closes_upstream_and_logs_stream_completion(tmp_path, caplog):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")
    closed = []

    class TrackedStreamGenerator:
        def generate(self, question, context):
            return "fallback"

        def generate_stream(self, question, context):
            try:
                yield "first "
                yield "second"
            finally:
                closed.append(True)

    service.generator = TrackedStreamGenerator()
    caplog.set_level(logging.INFO, logger="rag_learning.observability")

    # 1. Completed stream logs stream_completed with status 200 and closes generator.
    with TestClient(create_app(service)) as client:
        res = client.post("/api/v1/query/stream", json={"question": "retrieval?"})
    assert res.status_code == 200
    assert closed == [True]
    stream_logs = [
        record for record in caplog.records
        if getattr(record, "event", None) == "stream_completed"
    ]
    assert len(stream_logs) == 1
    assert stream_logs[0].request_id == res.headers["x-request-id"]
    assert stream_logs[0].status_code == 200
    assert stream_logs[0].code is None
    assert stream_logs[0].route == "/api/v1/query/stream"

    # 2. Failed stream logs stream_completed with terminal status 502 and PROVIDER_UNAVAILABLE.
    caplog.clear()

    class FailingStreamGenerator:
        def generate(self, question, context):
            raise ProviderError("https://secret.internal/api failed")

        def generate_stream(self, question, context):
            yield "partial"
            raise ProviderError("https://secret.internal/api failed")

    service.generator = FailingStreamGenerator()
    with TestClient(create_app(service)) as client:
        failed = client.post("/api/v1/query/stream", json={"question": "retrieval?"})
    stream_logs = [
        record for record in caplog.records
        if getattr(record, "event", None) == "stream_completed"
    ]
    assert len(stream_logs) == 1
    assert stream_logs[0].request_id == failed.headers["x-request-id"]
    assert stream_logs[0].status_code == 502
    assert stream_logs[0].code == "PROVIDER_UNAVAILABLE"
    assert "secret.internal" not in str([record.__dict__ for record in stream_logs])

    # 3. Closing the SSE iterator early deterministically closes the underlying generator.
    closed.clear()
    caplog.clear()
    service.generator = TrackedStreamGenerator()
    with TestClient(create_app(service)) as client:
        with client.stream("POST", "/api/v1/query/stream", json={"question": "retrieval?"}) as r:
            for line in r.iter_lines():
                if '"type": "delta"' in line or '"type":"delta"' in line:
                    break
    assert closed == [True]
