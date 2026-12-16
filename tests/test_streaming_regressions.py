"""Regression coverage for interrupted model streams and streamed answer cleanup."""

import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service
from test_streaming_and_chunks import _FakeStreamResponse, _parse_sse

from rag_learning.api import create_app
from rag_learning.native_generation import (
    AnthropicGenerator,
    GeminiGenerator,
    OpenAIResponsesGenerator,
)
from rag_learning.providers import OllamaGenerator, OpenAIGenerator, ProviderError


@pytest.mark.parametrize(
    ("generator", "lines"),
    [
        pytest.param(
            OpenAIGenerator("https://example.test/v1", "test-key", "chat"),
            ['data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}'],
            id="chat-eof-before-finish",
        ),
        pytest.param(
            OpenAIGenerator("https://example.test/v1", "test-key", "chat"),
            ['data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}'],
            id="chat-eof-before-done",
        ),
        pytest.param(
            OpenAIGenerator("https://example.test/v1", "test-key", "chat"),
            [
                'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}',
                "data: [DONE]",
            ],
            id="chat-done-without-finish-reason",
        ),
        pytest.param(
            OpenAIGenerator("https://example.test/v1", "test-key", "chat"),
            [
                'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}',
                'data: {"error":{"message":"private upstream failure"}}',
                "data: [DONE]",
            ],
            id="chat-in-band-error",
        ),
        pytest.param(
            OllamaGenerator("https://example.test", "chat"),
            [json.dumps({"message": {"content": "partial"}})],
            id="ollama-eof-without-done",
        ),
        pytest.param(
            OllamaGenerator("https://example.test", "chat"),
            [
                json.dumps({"message": {"content": "partial"}, "done": False}),
                json.dumps({"error": "private upstream failure", "done": True}),
            ],
            id="ollama-in-band-error",
        ),
        pytest.param(
            AnthropicGenerator("https://example.test/v1", "test-key", "chat"),
            [
                'data: {"type":"content_block_delta",'
                '"delta":{"type":"text_delta","text":"partial"}}',
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
            ],
            id="anthropic-eof-before-message-stop",
        ),
    ],
)
def test_incomplete_or_failed_provider_stream_never_emits_done(
    tmp_path, monkeypatch, generator, lines,
):
    @contextmanager
    def fake_stream(*args, **kwargs):
        yield _FakeStreamResponse([part for line in lines for part in (line, "")])

    monkeypatch.setattr(httpx, "stream", fake_stream)
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")
    service.generator = generator
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query/stream", json={"question": "retrieval?"})

    events = _parse_sse(response.text)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "PROVIDER_UNAVAILABLE"
    assert events[-1]["request_id"] == response.headers["x-request-id"]
    assert not any(event["type"] == "done" for event in events)
    assert "private upstream failure" not in response.text


@pytest.mark.parametrize(
    ("generator", "payloads"),
    [
        (
            OpenAIGenerator("https://example.test/v1", "test-key", "chat"),
            [
                {"choices": [{"delta": {"content": "Answer"}, "finish_reason": "stop"}]},
                "[DONE]",
            ],
        ),
        (
            OpenAIResponsesGenerator("https://example.test/v1", "test-key", "chat"),
            [
                {"type": "response.output_text.delta", "delta": "Answer"},
                {"type": "response.completed", "response": {"status": "completed"}},
            ],
        ),
        (
            AnthropicGenerator("https://example.test/v1", "test-key", "chat"),
            [
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Answer"}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                {"type": "message_stop"},
            ],
        ),
        (
            GeminiGenerator("https://example.test/v1beta", "test-key", "chat"),
            [{"candidates": [{
                "content": {"parts": [{"text": "Answer"}]}, "finishReason": "STOP",
            }]}],
        ),
        (
            GeminiGenerator("https://example.test/v1beta", "test-key", "chat"),
            [
                {"candidates": [{"content": {"parts": [{"text": "Answer"}]}}]},
                {"candidates": [{"finishReason": "STOP"}]},
            ],
        ),
    ],
)
@pytest.mark.parametrize("truncate_terminal", [False, True])
def test_provider_validates_sse_event_frames(monkeypatch, generator, payloads, truncate_terminal):
    lines = []
    for payload in payloads:
        data = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
        lines.extend([": heartbeat", "event: message", "id: 123"])
        lines.extend(f"data: {line}" for line in data.splitlines())
        lines.append("")
    if truncate_terminal:
        lines.pop()

    class Response(_FakeStreamResponse):
        def iter_lines(self):
            yield from super().iter_lines()
            if not truncate_terminal:
                raise httpx.ReadError("connection failed after the completion event")

    @contextmanager
    def fake_stream(*args, **kwargs):
        yield Response(lines)

    monkeypatch.setattr(httpx, "stream", fake_stream)
    if truncate_terminal:
        with pytest.raises(ProviderError) as failure:
            list(generator.generate_stream("question", "context"))
        assert failure.value.category == "invalid_response"
    else:
        assert "".join(generator.generate_stream("question", "context")) == "Answer"


@pytest.mark.parametrize("accept", [
    "text/event-stream;q=0, application/json",
    "text/event-stream;q=0.1, application/json;q=0.9",
    "text/event-streaming",
    "text/event-stream;q=0.1, */*;q=0.9",
    "text/event-stream;q=invalid, application/json",
    "*/*",
])
def test_query_honors_accept_preference_for_json(tmp_path, accept):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/query", headers={"Accept": accept}, json={"question": "retrieval?"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "answer" in response.json()


@pytest.mark.parametrize("accept", [
    "text/event-stream",
    "TEXT/EVENT-STREAM;q=0.9, application/json;q=0.1",
    "text/event-stream, application/json",
])
def test_query_honors_accept_preference_for_stream(tmp_path, accept):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/query", headers={"Accept": accept}, json={"question": "retrieval?"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _parse_sse(response.text)[-1]["type"] == "done"


@pytest.mark.parametrize("split", range(1, len("<decision")))
def test_control_tag_prefix_never_leaks_into_answer_deltas(tmp_path, split):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")
    control = '<decision question="next?"><option>Continue</option></decision>'

    class Generator:
        def generate_stream(self, question, context):
            yield "The answer [1]. " + control[:split]
            yield control[split:]

    service.generator = Generator()
    events = list(service.query_stream("retrieval?"))
    deltas = "".join(event["text"] for event in events if event["type"] == "delta")
    assert deltas.strip() == "The answer [1]."
    assert events[-1]["answer"] == "The answer [1]."


@pytest.mark.parametrize("text", ["x < y", "a <decoy> b", "answer <dec", "answer <"])
def test_non_control_angle_brackets_survive_streaming(tmp_path, text):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")

    class Generator:
        def generate_stream(self, question, context):
            yield from text

    service.generator = Generator()
    events = list(service.query_stream("retrieval?"))
    assert "".join(event["text"] for event in events if event["type"] == "delta") == text
    assert events[-1]["answer"] == text
