"""Connection tests explain safe failure reasons without exposing upstream content."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import PROVIDER_ERROR_DETAIL, create_app
from rag_learning.providers import ProviderError


def connection_payload(target):
    return {
        "generation": {
            "provider": "openai", "base_url": "https://private-provider.test/v1",
            "model": "private-model", "api_key": "private-api-key",
        },
        "embedding": {
            "provider": "openai", "base_url": "https://private-provider.test/v1",
            "model": "private-model", "api_key": "private-api-key",
        },
        "rerank": {
            "provider": "cohere", "base_url": "https://private-provider.test/v2",
            "model": "private-model", "api_key": "private-api-key",
        },
        "target": target,
    }


@pytest.mark.parametrize("target,label", [
    ("generation", "回答生成"), ("embedding", "向量模型"), ("rerank", "候选重排"),
])
@pytest.mark.parametrize("status,code,expected", [
    (404, "model_not_found", "模型不可用"),
    (400, "model_not_found", "模型不可用"),
    (404, "private-error-code", "接口或地址不存在"),
    (405, None, "接口或地址不存在"),
    (401, "model_not_found", "鉴权失败"),
    (403, None, "鉴权失败"),
    (429, None, "请求受到限流"),
    (503, None, "上游服务暂时不可用"),
    (400, None, "上游拒绝了请求"),
])
def test_http_connection_failure_is_actionable_and_redacted(
    tmp_path, monkeypatch, target, label, status, code, expected,
):
    service, _, _ = make_service(tmp_path)

    def post(url, **kwargs):
        return httpx.Response(
            status,
            request=httpx.Request("POST", url),
            json={"error": {
                "code": code,
                "message": "private-upstream-message private-api-key private-provider.test",
            }},
        )

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    with TestClient(create_app(service)) as client:
        result = client.post("/api/v1/model-settings/test", json=connection_payload(target))

    assert result.status_code == 502
    body = result.json()
    assert body["code"] == "PROVIDER_UNAVAILABLE"
    assert body["request_id"] == result.headers["X-Request-ID"]
    assert label in body["detail"]
    assert expected in body["detail"]
    assert f"HTTP {status}" in body["detail"]
    for private in ("private-upstream-message", "private-api-key", "private-provider.test",
                    "private-error-code", "private-model"):
        assert private not in result.text
    assert not (tmp_path / "model-settings.json").exists()


@pytest.mark.parametrize("failure,expected", [
    (httpx.ConnectError, "无法连接"),
    (httpx.ReadTimeout, "请求超时"),
])
def test_network_connection_failure_has_safe_reason(tmp_path, monkeypatch, failure, expected):
    service, _, _ = make_service(tmp_path)

    def post(url, **kwargs):
        raise failure(
            "private-api-key at private-provider.test", request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    with TestClient(create_app(service)) as client:
        result = client.post(
            "/api/v1/model-settings/test", json=connection_payload("generation"),
        )
    assert result.status_code == 502
    assert expected in result.json()["detail"]
    assert "private-api-key" not in result.text
    assert "private-provider.test" not in result.text


@pytest.mark.parametrize("payload", [
    "upstream HTML private-api-key", [], {"error": []},
    {"error": {"code": ["model_not_found"]}},
])
def test_unstructured_upstream_error_stays_safe(tmp_path, monkeypatch, payload):
    service, _, _ = make_service(tmp_path)
    response = httpx.Response(
        404, request=httpx.Request("POST", "https://private-provider.test/v1"),
        json=payload,
    )
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)
    with TestClient(create_app(service)) as client:
        result = client.post(
            "/api/v1/model-settings/test", json=connection_payload("generation"),
        )
    assert result.status_code == 502
    assert "接口或地址不存在" in result.json()["detail"]
    assert "private-api-key" not in result.text
    assert "private-provider.test" not in result.text


def test_provider_error_metadata_is_allowlisted():
    error = ProviderError(
        "private exception", error_code="private-error-code", upstream_status="private-status",
    )
    assert error.error_code == "provider_error"
    assert error.upstream_status is None


@pytest.mark.parametrize("mixed_stream", [False, True])
def test_official_client_only_account_has_specific_safe_advice(
    tmp_path, monkeypatch, mixed_stream,
):
    service, _, _ = make_service(tmp_path)
    body = json.dumps({"error": {
        "type": "forbidden_error",
        "message": "This account only allows Codex official clients",
    }})
    if mixed_stream:
        body += 'event: error\ndata: {"private": "private-api-key"}\n\n'
    response = httpx.Response(
        403, request=httpx.Request("POST", "https://private-provider.test/v1"), text=body,
    )
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)
    with TestClient(create_app(service)) as client:
        result = client.post(
            "/api/v1/model-settings/test", json=connection_payload("generation"),
        )
    assert result.status_code == 502
    assert result.json()["code"] == "PROVIDER_UNAVAILABLE"
    assert "仅限 Codex 官方客户端" in result.json()["detail"]
    assert "通用 API" in result.json()["detail"]
    assert "HTTP 403" in result.json()["detail"]
    for private in ("private-api-key", "private-provider.test", "forbidden_error"):
        assert private not in result.text


def test_query_failures_keep_existing_generic_response(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.txt", b"RAG retrieves indexed evidence.")

    class BrokenGenerator:
        def generate(self, question, context):
            raise ProviderError(
                "private exception", error_code="model_not_found", upstream_status=404,
            )

    service.generator = BrokenGenerator()
    with TestClient(create_app(service)) as client:
        result = client.post("/api/v1/query", json={"question": "What does RAG retrieve?"})
    assert result.status_code == 502
    assert result.json()["detail"] == PROVIDER_ERROR_DETAIL
