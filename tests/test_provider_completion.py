"""Explicit completion status and embedding indices cannot be silently ignored."""

import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.providers import (
    OllamaGenerator,
    OpenAIEmbeddings,
    OpenAIGenerator,
    ProviderError,
)

PRIVATE_TEXT = "private-incomplete-answer"
PRIVATE_KEY = "private-provider-key"
PRIVATE_URL = "https://private-provider.test/v1"


def install_response(monkeypatch, payload):
    def post(url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)


def generator(provider):
    if provider == "openai":
        return OpenAIGenerator(PRIVATE_URL, PRIVATE_KEY, "test-model")
    return OllamaGenerator(PRIVATE_URL, "test-model", PRIVATE_KEY)


def completion_payload(provider, metadata):
    message = {"role": "assistant", "content": f" {PRIVATE_TEXT} "}
    if provider == "openai":
        return {"choices": [{"message": message, **metadata}]}
    return {"message": message, **metadata}


@pytest.mark.parametrize("reason", [
    "length", "content_filter", "tool_calls", "function_call", "unknown", None, False, [], {},
])
def test_openai_rejects_explicit_nonfinal_completion(monkeypatch, reason):
    install_response(monkeypatch, completion_payload("openai", {"finish_reason": reason}))

    with pytest.raises(ProviderError) as captured:
        generator("openai").generate("question", "evidence")

    assert captured.value.category == "invalid_response"
    assert PRIVATE_TEXT not in str(captured.value)


@pytest.mark.parametrize("metadata", [
    {"done": False}, {"done": 0}, {"done": 1}, {"done": None}, {"done": "true"},
    {"done_reason": "length"}, {"done_reason": "unknown"}, {"done_reason": None},
    {"done_reason": False}, {"done_reason": []}, {"done_reason": {}},
    {"done": False, "done_reason": "stop"}, {"done": True, "done_reason": "length"},
])
def test_ollama_rejects_explicit_nonfinal_completion(monkeypatch, metadata):
    install_response(monkeypatch, completion_payload("ollama", metadata))

    with pytest.raises(ProviderError) as captured:
        generator("ollama").generate("question", "evidence")

    assert captured.value.category == "invalid_response"
    assert PRIVATE_TEXT not in str(captured.value)


@pytest.mark.parametrize("provider,metadata", [
    ("openai", {"finish_reason": "stop"}), ("openai", {}),
    ("ollama", {"done": True, "done_reason": "stop"}), ("ollama", {"done": True}),
    ("ollama", {"done_reason": "stop"}), ("ollama", {}),
])
def test_final_and_compatible_completion_without_metadata_keep_working(
    monkeypatch, provider, metadata,
):
    install_response(monkeypatch, completion_payload(provider, metadata))
    assert generator(provider).generate("question", "evidence") == PRIVATE_TEXT


@pytest.mark.parametrize("indices", [
    [False, True], [0.0, 1.0], ["0", "1"], [0, 0], [0, 2], [-1, 1], [None, 1],
])
def test_openai_embeddings_reject_invalid_input_indices(monkeypatch, indices):
    install_response(monkeypatch, {"data": [
        {"index": index, "embedding": [float(position), 1.0]}
        for position, index in enumerate(indices)
    ]})

    with pytest.raises(ProviderError) as captured:
        OpenAIEmbeddings(PRIVATE_URL, PRIVATE_KEY, "test-model").embed(["first", "second"])

    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("data", [
    None, {}, "not a list", [None], [[]], ["not a row"], [{"embedding": [1.0]}],
])
def test_openai_embeddings_require_list_of_indexed_objects(monkeypatch, data):
    install_response(monkeypatch, {"data": data})

    with pytest.raises(ProviderError) as captured:
        OpenAIEmbeddings(PRIVATE_URL, PRIVATE_KEY, "test-model").embed(["first"])

    assert captured.value.category == "invalid_response"


def test_openai_embeddings_reorder_strict_integer_indices(monkeypatch):
    install_response(monkeypatch, {"data": [
        {"index": 1, "embedding": [2.0, 1.0]},
        {"index": 0, "embedding": [1.0, 2.0]},
    ]})
    assert OpenAIEmbeddings(PRIVATE_URL, PRIVATE_KEY, "test-model").embed(
        ["first", "second"],
    ) == [[1.0, 2.0], [2.0, 1.0]]


def assert_safe_provider_error(response, caplog, stage):
    assert response.status_code == 502
    assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
    request_id = response.headers["X-Request-ID"]
    assert response.json()["request_id"] == request_id
    records = [record for record in caplog.records if record.name == "rag_learning.observability"]
    failed = [record for record in records if getattr(record, "event", None) == "stage_failed"]
    assert len(failed) == 1
    assert failed[0].stage == stage
    assert failed[0].error_category == "invalid_response"
    assert failed[0].request_id == request_id
    logged = str([record.__dict__ for record in records])
    for value in (PRIVATE_TEXT, PRIVATE_KEY, PRIVATE_URL):
        assert value not in response.text
        assert value not in logged


@pytest.mark.parametrize("provider", ["openai", "ollama"])
@pytest.mark.parametrize("operation", ["query", "connection-test"])
def test_nonfinal_generation_is_rejected_through_http(
    tmp_path, monkeypatch, caplog, provider, operation,
):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.txt", b"RAG retrieves relevant evidence.")
    service.generator = generator(provider)
    metadata = (
        {"finish_reason": "length"} if provider == "openai"
        else {"done": True, "done_reason": "length"}
    )
    install_response(monkeypatch, completion_payload(provider, metadata))
    caplog.clear()
    caplog.set_level(logging.INFO, logger="rag_learning.observability")

    with TestClient(create_app(service)) as client:
        if operation == "query":
            response = client.post("/api/v1/query", json={"question": "RAG retrieves what?"})
            stage = "generation"
        else:
            response = client.post("/api/v1/model-settings/test", json={
                "generation": {
                    "provider": provider, "base_url": PRIVATE_URL,
                    "model": "test-model", "api_key": PRIVATE_KEY,
                },
                "embedding": {"provider": "ollama", "model": "bge-m3"},
                "target": "generation",
            })
            stage = "model_connection_test"
    assert_safe_provider_error(response, caplog, stage)
    assert not (tmp_path / "model-settings.json").exists()


@pytest.mark.parametrize("operation", ["upload", "connection-test"])
def test_boolean_embedding_index_is_rejected_through_http(
    tmp_path, monkeypatch, caplog, operation,
):
    service, repository, vectors = make_service(tmp_path)
    service.embedder = OpenAIEmbeddings(PRIVATE_URL, PRIVATE_KEY, "test-model")
    install_response(monkeypatch, {"data": [{"index": False, "embedding": [1.0, 2.0]}]})
    caplog.set_level(logging.INFO, logger="rag_learning.observability")

    with TestClient(create_app(service)) as client:
        if operation == "upload":
            response = client.post(
                "/api/v1/documents", files={"file": ("lesson.txt", b"retrieval evidence")},
            )
            stage = "embedding"
        else:
            response = client.post("/api/v1/model-settings/test", json={
                "generation": {"provider": "ollama", "model": "qwen2.5:3b"},
                "embedding": {
                    "provider": "openai", "base_url": PRIVATE_URL,
                    "model": "test-model", "api_key": PRIVATE_KEY,
                },
                "target": "embedding",
            })
            stage = "model_connection_test"
    assert_safe_provider_error(response, caplog, stage)
    assert repository.all_chunks() == []
    assert vectors.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []
    assert not repository.is_index_dirty()
