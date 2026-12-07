"""Read-only model catalog HTTP contract and credential boundaries."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.model_settings import save_model_settings, settings_path
from rag_learning.providers import ProviderError

PRIVATE_URL = "https://private-relay.test/tenant/v1"
PRIVATE_KEY = "catalog-private-key"


@pytest.fixture
def catalog_service(tmp_path):
    service, repository, store = make_service(tmp_path)
    service.settings = replace(
        service.settings, generation_provider="openai", generation_base_url=PRIVATE_URL,
        generation_api_key=PRIVATE_KEY, embedding_provider="openai",
        embedding_base_url=PRIVATE_URL, embedding_api_key="embedding-private-key",
    )
    service.embedder.fingerprint = service.settings.embedding_fingerprint
    repository.set_index_fingerprint(service.embedder.fingerprint)
    service.ingest("lesson.txt", b"An indexed retrieval lesson.")
    save_model_settings(service.settings)
    return service, repository, store


def payload(target="generation", **changes):
    return {
        "target": target,
        "connection": {"provider": "openai", "base_url": PRIVATE_URL, **changes},
    }


@pytest.mark.parametrize("target", ["generation", "embedding"])
def test_model_catalog_accepts_independent_empty_model_and_preserves_all_state(
    catalog_service, monkeypatch, caplog, target,
):
    service, repository, store = catalog_service
    before_settings = service.settings
    before_providers = (service.embedder, service.generator, service.reranker)
    before_file = settings_path(service.settings).read_bytes()
    before_chunks = repository.all_chunks()
    before_index = (service.index_dirty, service.index_mismatch, store.count())
    seen = []

    def catalog(provider, base_url, api_key, selected_target):
        seen.append((provider, base_url, api_key, selected_target))
        # An unrelated worker must be able to acquire the service lock while
        # this upstream call runs; listing cannot block queries/configuration.
        def take_lock():
            acquired = service._lock.acquire(timeout=0.5)
            if acquired:
                service._lock.release()
            return acquired

        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(take_lock).result(timeout=1)
        return {"models": [{"id": "available-model"}], "truncated": False}

    monkeypatch.setattr("rag_learning.service.list_provider_models", catalog, raising=False)
    monkeypatch.setattr(
        "rag_learning.service.save_model_settings", lambda _: pytest.fail("Catalog wrote settings"),
    )
    caplog.set_level(logging.INFO, logger="rag_learning")
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/model-settings/models", json=payload(target))
    assert response.status_code == 200
    assert response.json() == {
        "target": target, "models": [{"id": "available-model"}], "truncated": False,
    }
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["X-Request-ID"]
    key = PRIVATE_KEY if target == "generation" else "embedding-private-key"
    assert seen == [("openai", PRIVATE_URL, key, target)]
    assert service.settings is before_settings
    assert (service.embedder, service.generator, service.reranker) == before_providers
    assert settings_path(service.settings).read_bytes() == before_file
    assert repository.all_chunks() == before_chunks
    assert (service.index_dirty, service.index_mismatch, store.count()) == before_index
    stages = [
        record for record in caplog.records if getattr(record, "stage", None) == "model_catalog"
    ]
    assert len(stages) == 1
    assert stages[0].event == "stage_completed"
    assert stages[0].request_id == response.headers["X-Request-ID"]
    assert PRIVATE_KEY not in str([record.__dict__ for record in caplog.records])
    assert PRIVATE_URL not in str([record.__dict__ for record in caplog.records])


@pytest.mark.parametrize("changes,expected_provider,expected_url,expected_key", [
    ({"model": "   "}, "openai", PRIVATE_URL, PRIVATE_KEY),
    ({"base_url": PRIVATE_URL + "/", "api_key": ""}, "openai", PRIVATE_URL, PRIVATE_KEY),
    ({"clear_api_key": True}, "openai", PRIVATE_URL, ""),
    ({"base_url": "https://new-relay.test/v1"}, "openai", "https://new-relay.test/v1", ""),
    ({"provider": "openai_responses"}, "openai_responses", PRIVATE_URL, ""),
    ({"base_url": "https://new-relay.test/v1", "api_key": "new-private-key"},
     "openai", "https://new-relay.test/v1", "new-private-key"),
    ({"provider": "anthropic", "base_url": "", "api_key": "native-key"},
     "anthropic", "https://api.anthropic.com/v1", "native-key"),
])
def test_model_catalog_reuses_existing_key_rules(
    catalog_service, monkeypatch, changes, expected_provider, expected_url, expected_key,
):
    service, _, _ = catalog_service
    seen = []

    def catalog(*args):
        seen.append(args)
        return {"models": [], "truncated": False}

    monkeypatch.setattr("rag_learning.service.list_provider_models", catalog, raising=False)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/model-settings/models", json=payload(**changes))
    assert response.status_code == 200
    assert seen == [(expected_provider, expected_url, expected_key, "generation")]
    assert service.settings.generation_key == PRIVATE_KEY


@pytest.mark.parametrize("request_payload", [
    payload("rerank"), payload("unknown"), payload(provider="unsupported"),
    payload("embedding", provider="anthropic"),
    payload(base_url="https://user:private-password@private.test/v1"),
    payload(api_key="new-key", clear_api_key=True),
])
def test_model_catalog_invalid_connection_is_redacted_before_upstream(
    catalog_service, monkeypatch, request_payload,
):
    service, _, _ = catalog_service
    monkeypatch.setattr(
        "rag_learning.service.list_provider_models",
        lambda *args: pytest.fail("Invalid connection reached upstream"), raising=False,
    )
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/model-settings/models", json=request_payload)
    assert response.status_code == 422
    assert response.json()["code"] == "MODEL_SETTINGS_INVALID"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "private-password" not in response.text
    assert PRIVATE_KEY not in response.text


@pytest.mark.parametrize("request_payload", [
    {"target": "generation"},
    {**payload(), "unexpected": PRIVATE_KEY},
    payload(unknown=PRIVATE_KEY),
    {"target": ["generation"], "connection": {"provider": "openai"}},
])
def test_model_catalog_structural_validation_keeps_existing_envelope(
    catalog_service, request_payload,
):
    service, _, _ = catalog_service
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/model-settings/models", json=request_payload)
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"
    assert response.headers["cache-control"] == "no-store"
    assert PRIVATE_KEY not in response.text


@pytest.mark.parametrize("error_code,category,http_status,advice", [
    ("authentication", "authentication", 401, "鉴权失败"),
    ("endpoint_not_supported", "upstream", 404, "接口或地址不存在"),
    ("rate_limit", "rate_limit", 429, "限流"),
    ("connection", "connection", None, "无法连接"),
    ("invalid_response", "invalid_response", None, "响应格式"),
])
def test_model_catalog_provider_failure_has_safe_advice_and_correlated_stage(
    catalog_service, monkeypatch, caplog, error_code, category, http_status, advice,
):
    service, _, _ = catalog_service
    before_file = settings_path(service.settings).read_bytes()

    def fail(*args):
        raise ProviderError(
            f"private failure at {PRIVATE_URL} with {PRIVATE_KEY}", category=category,
            error_code=error_code, upstream_status=http_status,
        )

    monkeypatch.setattr("rag_learning.service.list_provider_models", fail, raising=False)
    caplog.set_level(logging.INFO, logger="rag_learning")
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/model-settings/models", json=payload())
    assert response.status_code == 502
    data = response.json()
    assert data["code"] == "PROVIDER_UNAVAILABLE"
    assert "获取模型列表失败" in data["detail"]
    assert advice in data["detail"]
    if http_status:
        assert f"HTTP {http_status}" in data["detail"]
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert response.headers["cache-control"] == "no-store"
    assert PRIVATE_KEY not in response.text
    assert PRIVATE_URL not in response.text
    records = [
        record for record in caplog.records if getattr(record, "stage", None) == "model_catalog"
    ]
    assert len(records) == 1
    assert records[0].event == "stage_failed"
    assert records[0].error_category == category
    assert records[0].request_id == data["request_id"]
    assert PRIVATE_KEY not in str([record.__dict__ for record in caplog.records])
    assert PRIVATE_URL not in str([record.__dict__ for record in caplog.records])
    assert settings_path(service.settings).read_bytes() == before_file
