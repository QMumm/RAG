from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.config import Settings
from rag_learning.providers import (
    CohereReranker,
    CrossEncoderReranker,
    NoOpReranker,
    OllamaEmbeddings,
    OllamaGenerator,
    OpenAIEmbeddings,
    OpenAIGenerator,
    ProviderError,
    create_embedder,
    create_generator,
    create_providers,
    create_reranker,
)


def test_ollama_embedding_http_error_is_wrapped(monkeypatch):
    request = httpx.Request("POST", "http://ollama.test/api/embed")

    def fail(*args, **kwargs):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr("rag_learning.providers.httpx.post", fail)

    with pytest.raises(ProviderError, match="Ollama embeddings failed"):
        OllamaEmbeddings("http://ollama.test", "bge-m3").embed(["lesson"])


def test_openai_generation_http_status_is_wrapped(monkeypatch):
    request = httpx.Request("POST", "https://api.test/v1/chat/completions")
    response = httpx.Response(503, request=request, text="temporarily unavailable")
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)

    with pytest.raises(ProviderError, match="Generation API failed"):
        OpenAIGenerator("https://api.test/v1", "test-key", "test-model").generate(
            "question", "context"
        )


ADAPTERS = ["ollama-embedding", "openai-embedding", "ollama-chat", "openai-chat", "cohere"]


def call_adapter(adapter):
    if adapter == "ollama-embedding":
        return OllamaEmbeddings("https://provider.test", "test-model").embed(["first", "second"])
    if adapter == "openai-embedding":
        return OpenAIEmbeddings("https://provider.test", "test-key", "test-model").embed(
            ["first", "second"]
        )
    if adapter == "ollama-chat":
        return OllamaGenerator("https://provider.test", "test-model").generate(
            "question", "context"
        )
    if adapter == "openai-chat":
        return OpenAIGenerator("https://provider.test", "test-key", "test-model").generate(
            "question", "context"
        )
    return CohereReranker("https://provider.test", "test-key", "test-model").score(
        "question", ["first", "second"]
    )


def install_response(monkeypatch, payload, status=200):
    request = httpx.Request("POST", "https://provider.test")
    response = httpx.Response(status, request=request, content=json.dumps(payload).encode())
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)
    return response


def test_provider_error_preserves_message_and_uses_only_fixed_categories():
    error = ProviderError("legacy provider error")
    assert isinstance(error, RuntimeError)
    assert str(error) == "legacy provider error"
    assert error.category == "provider_error"
    assert ProviderError("error", category="private-api-key").category == "provider_error"


def local_reranker(predict):
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = SimpleNamespace(predict=predict)
    return reranker


@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_local_reranker_wraps_model_loading_failure_without_private_details(
    monkeypatch, error_type,
):
    cause = error_type("https://models.private.example/download?token=private-credential")

    def fail(model_name):
        raise cause

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=fail))
    with pytest.raises(ProviderError) as captured:
        CrossEncoderReranker("private-model")

    assert captured.value.category == "provider_error"
    assert captured.value.__cause__ is cause
    assert str(captured.value) == "CrossEncoder model could not be loaded"


def test_local_reranker_wraps_inference_failure_and_preserves_cause():
    cause = RuntimeError("private model inference details")

    def fail(pairs):
        raise cause

    with pytest.raises(ProviderError) as captured:
        local_reranker(fail).score("query", ["document"])

    assert captured.value.category == "provider_error"
    assert captured.value.__cause__ is cause
    assert "private model" not in str(captured.value)


@pytest.mark.parametrize("scores", [
    None, [], [True], ["0.5"], [None], [[0.5]],
    [float("nan")], [float("inf")], [float("-inf")],
])
def test_local_reranker_rejects_invalid_predictions(scores):
    with pytest.raises(ProviderError) as captured:
        local_reranker(lambda pairs: scores).score("query", ["document"])

    assert captured.value.category == "invalid_response"


def test_local_reranker_keeps_finite_scores_and_skips_empty_requests():
    calls = []

    def predict(pairs):
        calls.append(pairs)
        return [1, -0.25]

    reranker = local_reranker(predict)
    assert reranker.score("query", []) == []
    assert calls == []
    assert reranker.score("query", ["first", "second"]) == [1.0, -0.25]
    assert calls == [[("query", "first"), ("query", "second")]]


@pytest.mark.parametrize("failure", ["nan", "inference"])
def test_local_reranker_failure_uses_provider_http_contract(tmp_path, failure):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.txt", b"A searchable retrieval lesson.")
    service.settings = replace(service.settings, rerank_provider="cross_encoder")

    def predict(pairs):
        if failure == "inference":
            raise RuntimeError("private inference failure")
        return [float("nan")] * len(pairs)

    service.reranker = local_reranker(predict)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": "retrieval"})

    assert response.status_code == 502
    assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
    assert "private inference" not in response.text


def test_independent_provider_factories_do_not_initialize_unused_models(monkeypatch):
    def unused(*args):
        raise AssertionError("Unused provider must not be initialized")

    monkeypatch.setattr("rag_learning.providers.OllamaGenerator", unused)
    monkeypatch.setattr("rag_learning.providers.CrossEncoderReranker", unused)
    embedder = create_embedder(Settings(rerank_provider="cross_encoder"))
    assert isinstance(embedder, OllamaEmbeddings)
    assert isinstance(create_reranker(Settings()), NoOpReranker)


def test_provider_bundle_keeps_original_order_and_configuration():
    settings = Settings(
        embedding_provider="openai", openai_api_key="test-key", rerank_provider="cohere"
    )
    embedder, generator, reranker = create_providers(settings)
    assert isinstance(embedder, OpenAIEmbeddings)
    assert isinstance(generator, OllamaGenerator)
    assert isinstance(reranker, CohereReranker)
    assert embedder.model == settings.openai_embedding_model
    assert generator.model == settings.generation_model
    assert reranker.model == settings.rerank_model
    assert isinstance(
        create_generator(replace(settings, generation_provider="openai")), OpenAIGenerator
    )


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_factories_route_roles_to_independent_endpoints_models_and_credentials(provider):
    settings = Settings(
        generation_provider=provider, embedding_provider=provider,
        generation_base_url="http://chat.test:1234/v1",
        embedding_base_url="http://embed.test:8080/v1",
        generation_api_key="chat-key", embedding_api_key="embed-key",
        generation_model="ollama-chat", embedding_model="ollama-embed",
        openai_generation_model="api-chat", openai_embedding_model="api-embed",
    )
    generator = create_generator(settings)
    embedder = create_embedder(settings)
    assert generator.base_url == "http://chat.test:1234/v1"
    assert embedder.base_url == "http://embed.test:8080/v1"
    assert generator.api_key == "chat-key"
    assert embedder.api_key == "embed-key"
    assert generator.model == ("api-chat" if provider == "openai" else "ollama-chat")
    assert embedder.model == ("api-embed" if provider == "openai" else "ollama-embed")
    assert embedder.fingerprint == settings.embedding_fingerprint


@pytest.mark.parametrize("provider", ["ollama", "openai"])
@pytest.mark.parametrize("api_key", ["", "role-key"])
def test_role_http_requests_send_authorization_only_when_configured(monkeypatch, provider, api_key):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/api/embed"):
            payload = {"embeddings": [[0.5, 1.0]]}
        elif url.endswith("/embeddings"):
            payload = {"data": [{"index": 0, "embedding": [0.5, 1.0]}]}
        elif url.endswith("/api/chat"):
            payload = {"message": {"content": "answer"}}
        else:
            payload = {"choices": [{"message": {"content": "answer"}}]}
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    settings = Settings(
        generation_provider=provider, embedding_provider=provider,
        generation_api_key=api_key, embedding_api_key=api_key,
    )
    settings.validate_providers()
    assert create_generator(settings).generate("question", "context") == "answer"
    assert create_embedder(settings).embed(["context"]) == [[0.5, 1.0]]
    for _, options in calls:
        assert options["headers"] == ({"Authorization": f"Bearer {api_key}"} if api_key else {})


@pytest.mark.parametrize("failure,category", [
    ("timeout", "timeout"),
    ("connection", "connection"),
    (401, "authentication"),
    (403, "authentication"),
    (429, "rate_limit"),
    (503, "upstream"),
    (400, "upstream"),
])
def test_http_failures_receive_fixed_categories_and_preserve_cause(monkeypatch, failure, category):
    request = httpx.Request("POST", "https://provider.test")
    if isinstance(failure, int):
        install_response(monkeypatch, {"private": "sensitive upstream body"}, failure)
    else:
        cause = (
            httpx.ReadTimeout("private timeout context", request=request)
            if failure == "timeout"
            else httpx.ConnectError("private network context", request=request)
        )

        def fail(*args, **kwargs):
            raise cause

        monkeypatch.setattr("rag_learning.providers.httpx.post", fail)

    with pytest.raises(ProviderError) as captured:
        call_adapter("openai-chat")

    assert captured.value.category == category
    assert isinstance(captured.value.__cause__, httpx.HTTPError)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_every_http_adapter_wraps_connection_errors_without_logging(monkeypatch, caplog, adapter):
    cause = httpx.ConnectError("https://private-provider.test?api_key=private-key")

    def fail(*args, **kwargs):
        raise cause

    monkeypatch.setattr("rag_learning.providers.httpx.post", fail)
    with pytest.raises(ProviderError) as captured:
        call_adapter(adapter)

    assert captured.value.category == "connection"
    assert captured.value.__cause__ is cause
    assert "private-key" not in caplog.text


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_every_http_adapter_wraps_invalid_json_shape(monkeypatch, adapter):
    install_response(monkeypatch, None)

    with pytest.raises(ProviderError) as captured:
        call_adapter(adapter)

    assert captured.value.category == "invalid_response"
    assert isinstance(captured.value.__cause__, TypeError)


@pytest.mark.parametrize("adapter", ["ollama-embedding", "openai-embedding"])
@pytest.mark.parametrize("vectors", [
    [], None, [[1.0], []], [[1.0], ["invalid"]], [[1.0], [float("nan")]],
    [[1.0], [1.0, 2.0]],
])
def test_embedding_response_validation_is_a_provider_failure(monkeypatch, adapter, vectors):
    if adapter == "ollama-embedding":
        payload = {"embeddings": vectors}
    else:
        payload = {
            "data": [
                {"index": index, "embedding": vector} for index, vector in enumerate(vectors)
            ] if vectors is not None else None,
        }
    install_response(monkeypatch, payload)

    with pytest.raises(ProviderError) as captured:
        call_adapter(adapter)

    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("adapter", ["ollama-chat", "openai-chat"])
@pytest.mark.parametrize("content", [None, 123, "   "])
def test_generation_response_requires_nonempty_text(monkeypatch, adapter, content):
    payload = (
        {"message": {"content": content}} if adapter == "ollama-chat"
        else {"choices": [{"message": {"content": content}}]}
    )
    install_response(monkeypatch, payload)

    with pytest.raises(ProviderError) as captured:
        call_adapter(adapter)

    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("results", [
    None,
    [{"index": -1, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
    [{"index": 0, "relevance_score": 0.1}, {"index": 0, "relevance_score": 0.2}],
    [{"index": 0, "relevance_score": None}, {"index": 1, "relevance_score": 0.2}],
])
def test_rerank_response_rejects_invalid_scores_and_indices(monkeypatch, results):
    install_response(monkeypatch, {"results": results})

    with pytest.raises(ProviderError) as captured:
        call_adapter("cohere")

    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("adapter,payload,expected", [
    ("ollama-embedding", {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}, [[1.0, 0.0], [0.0, 1.0]]),
    ("openai-embedding", {"data": [
        {"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]},
    ]}, [[1.0, 0.0], [0.0, 1.0]]),
    ("ollama-chat", {"message": {"content": " answer "}}, "answer"),
    ("openai-chat", {"choices": [{"message": {"content": " answer "}}]}, "answer"),
    ("cohere", {"results": [
        {"index": 1, "relevance_score": 0.2}, {"index": 0, "relevance_score": 0.8},
    ]}, [0.8, 0.2]),
])
def test_successful_http_adapters_keep_outputs_and_request_options(
    monkeypatch, adapter, payload, expected,
):
    response = install_response(monkeypatch, payload)
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    assert call_adapter(adapter) == expected
    assert len(calls) == 1
    url, options = calls[0]
    assert options["json"]["model"] == "test-model"
    assert options["timeout"] == (180 if "chat" in adapter else 120)
    if "embedding" in adapter:
        assert options["json"]["input"] == ["first", "second"]
        assert url.endswith("/api/embed" if adapter.startswith("ollama") else "/embeddings")
    elif adapter == "cohere":
        assert options["json"] == {
            "model": "test-model", "query": "question",
            "documents": ["first", "second"], "top_n": 2,
        }
    elif adapter == "ollama-chat":
        assert options["json"]["stream"] is False
    else:
        assert options["json"]["temperature"] == 0.1
    if adapter.startswith("openai") or adapter == "cohere":
        assert options["headers"]["Authorization"] == "Bearer test-key"
