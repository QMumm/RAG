"""Public model configuration and index lifecycle, without external models."""

import json
import traceback
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app
from rag_learning.model_settings import (
    ModelSettingsSaveError,
    load_model_settings,
    settings_path,
)
from rag_learning.providers import ProviderError


def editable_settings(client):
    data = client.get("/api/v1/model-settings").json()
    data.pop("index_requires_rebuild")
    for connection in data.values():
        connection.pop("api_key_configured")
    return data


@pytest.fixture
def model_service(tmp_path, monkeypatch):
    service, repository, store = make_service(tmp_path)
    service.embedder.fingerprint = service.settings.embedding_fingerprint
    repository.set_index_fingerprint(service.embedder.fingerprint)

    def embedder(settings):
        result = FakeEmbedder()
        result.fingerprint = settings.embedding_fingerprint
        return result

    monkeypatch.setattr("rag_learning.service.create_embedder", embedder)
    monkeypatch.setattr("rag_learning.service.create_generator", lambda settings: FakeGenerator())
    monkeypatch.setattr("rag_learning.service.create_reranker", lambda settings: FakeReranker())
    return service, repository, store


def test_save_independent_connections_redacts_keys_and_survives_restart(model_service):
    service, _, _ = model_service
    original = service.settings
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"].update(
            provider="openai", base_url="http://localhost:1234/v1/", model="custom-chat",
            api_key="test-generation-secret",
        )
        payload["embedding"].update(
            provider="openai", base_url="http://localhost:9001/v1", model="custom-embed",
            api_key="test-embedding-secret",
        )
        response = client.put("/api/v1/model-settings", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["generation"]["base_url"] == "http://localhost:1234/v1"
        assert data["embedding"]["model"] == "custom-embed"
        assert data["generation"]["api_key_configured"] is True
        assert data["embedding"]["api_key_configured"] is True
        assert data["index_requires_rebuild"] is True
        assert "test-generation-secret" not in response.text
        assert "test-embedding-secret" not in client.get("/api/v1/model-settings").text
        assert "test-generation-secret" not in client.get("/health").text
        assert response.headers["cache-control"] == "no-store"

    restored = load_model_settings(original)
    assert restored.generation_endpoint == "http://localhost:1234/v1"
    assert restored.generation_key == "test-generation-secret"
    assert restored.embedding_endpoint == "http://localhost:9001/v1"
    assert restored.embedding_key == "test-embedding-secret"
    assert restored.embedding_fingerprint == service.settings.embedding_fingerprint


def test_generation_only_change_preserves_index_and_existing_adapters(model_service):
    service, _, _ = model_service
    service.ingest("lesson.txt", b"RAG retrieves relevant documents.")
    embedder = service.embedder
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"]["model"] = "another-chat"
        response = client.put("/api/v1/model-settings", json=payload)
        assert response.status_code == 200
        assert response.json()["index_requires_rebuild"] is False
        assert service.embedder is embedder
        assert client.post("/api/v1/query", json={"question": "RAG?"}).status_code == 200


def test_embedding_change_blocks_query_and_upload_until_rebuild(model_service):
    service, repository, _ = model_service
    service.ingest("lesson.txt", b"RAG retrieves relevant documents.")
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["embedding"]["model"] = "new-embedding"
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        assert client.get("/health").json()["status"] == "needs_rebuild"
        assert client.post("/api/v1/query", json={"question": "RAG?"}).status_code == 409
        upload = client.post("/api/v1/documents", files={"file": ("new.txt", b"new text")})
        assert upload.status_code == 409
        assert client.post("/api/v1/index/rebuild").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        assert repository.get_index_fingerprint() == service.settings.embedding_fingerprint
        assert client.post("/api/v1/query", json={"question": "RAG?"}).status_code == 200


def test_existing_dirty_state_survives_connection_update(model_service):
    service, repository, _ = model_service
    service._set_index_dirty(True)
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"]["model"] = "new-chat"
        response = client.put("/api/v1/model-settings", json=payload)
        assert response.json()["index_requires_rebuild"] is True
    assert repository.is_index_dirty() is True


def test_blank_key_preserves_and_explicit_clear_survives_environment_fallback(model_service):
    service, _, _ = model_service
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"].update(provider="openai", model="custom", api_key="test-secret")
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        payload["generation"]["api_key"] = ""
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        assert service.settings.generation_key == "test-secret"
        payload["generation"]["clear_api_key"] = True
        response = client.put("/api/v1/model-settings", json=payload)
        assert response.status_code == 200
        assert response.json()["generation"]["api_key_configured"] is False
    defaults = replace(service.settings, generation_api_key=None, openai_api_key="test-env-key")
    assert load_model_settings(defaults).generation_key == ""


def test_changing_provider_endpoint_drops_old_key_unless_a_new_key_is_supplied(model_service):
    service, _, _ = model_service
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"].update(
            provider="openai", base_url="http://localhost:1234/v1", model="chat",
            api_key="old-private-key",
        )
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        payload["generation"].update(base_url="http://localhost:4321/v1", api_key=None)
        response = client.put("/api/v1/model-settings", json=payload)
        assert response.status_code == 200
        assert response.json()["generation"]["api_key_configured"] is False
        assert service.settings.generation_key == ""
        payload["generation"]["api_key"] = "new-private-key"
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        assert service.settings.generation_key == "new-private-key"


def test_rerank_test_rejects_disabled_target(model_service):
    service, _, _ = model_service
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        response = client.post(
            "/api/v1/model-settings/test", json={**payload, "target": "rerank"},
        )
    assert response.status_code == 422
    assert response.json()["code"] == "MODEL_SETTINGS_INVALID"


def test_connection_probe_uses_only_target_without_saving_or_mutating(model_service, monkeypatch):
    service, _, _ = model_service
    original = service.settings
    seen = []

    def generator(settings):
        seen.append((settings.generation_endpoint, settings.generation_key))
        return FakeGenerator()

    monkeypatch.setattr("rag_learning.service.create_generator", generator)
    monkeypatch.setattr(
        "rag_learning.service.create_embedder", lambda _: pytest.fail("Wrong provider probed"),
    )
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"].update(
            provider="openai", base_url="http://localhost:1234/v1", model="chat",
            api_key="test-probe-key",
        )
        # Changes to an unselected route must not interfere with this test.
        payload["embedding"]["provider"] = "unsupported"
        result = client.post(
            "/api/v1/model-settings/test", json={**payload, "target": "generation"},
        )
        assert result.status_code == 200
        assert result.json()["target"] == "generation"
        assert result.json()["duration_ms"] >= 0
    assert seen == [("http://localhost:1234/v1", "test-probe-key")]
    assert service.settings is original
    assert not settings_path(original).exists()


def test_provider_error_in_test_is_redacted_and_preserves_settings(model_service, monkeypatch):
    service, _, _ = model_service

    class BrokenGenerator:
        def generate(self, question, context):
            raise ProviderError("secret test-secret at https://private.test/tenant")

    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: BrokenGenerator())
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        result = client.post(
            "/api/v1/model-settings/test", json={**payload, "target": "generation"},
        )
        assert result.status_code == 502
        assert result.json()["code"] == "PROVIDER_UNAVAILABLE"
        assert result.json()["request_id"]
        assert "test-secret" not in result.text
        assert "private.test" not in result.text
    assert not settings_path(service.settings).exists()


@pytest.mark.parametrize("change", [
    {"base_url": "file:///private"}, {"base_url": "http://test-secret@localhost:1234"},
    {"base_url": "http://localhost:1234/v1?key=test-secret"}, {"model": " "},
    {"provider": "unsupported"}, {"api_key": "test-secret", "clear_api_key": True},
])
def test_invalid_connections_leave_active_settings_unchanged(model_service, change):
    service, _, _ = model_service
    original = service.settings
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        payload["generation"].update(change)
        result = client.put("/api/v1/model-settings", json=payload)
        assert result.status_code == 422
        assert result.json()["code"] == "MODEL_SETTINGS_INVALID"
        assert "test-secret" not in result.text
    assert service.settings is original
    assert not settings_path(original).exists()


def test_failed_save_keeps_saved_snapshot_and_active_providers(model_service, monkeypatch):
    service, _, _ = model_service
    with TestClient(create_app(service)) as client:
        payload = editable_settings(client)
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        original, embedder, generator = service.settings, service.embedder, service.generator
        snapshot = settings_path(original).read_bytes()

        def fail_replace(*args):
            raise OSError("private-storage test-secret")

        monkeypatch.setattr("rag_learning.model_settings.os.replace", fail_replace)
        payload["generation"]["model"] = "new-chat"
        result = client.put("/api/v1/model-settings", json=payload)
        assert result.status_code == 503
        assert result.json()["code"] == "MODEL_SETTINGS_SAVE_FAILED"
        assert "private-storage" not in result.text
    assert service.settings is original
    assert service.embedder is embedder
    assert service.generator is generator
    assert settings_path(original).read_bytes() == snapshot
    assert not list(original.data_dir.glob(".model-settings-*.tmp"))


def test_invalid_saved_credentials_are_not_exposed(model_service):
    service, _, _ = model_service
    settings_path(service.settings).write_text(
        json.dumps({"secret": "test-secret"}), encoding="utf-8",
    )
    with pytest.raises(ModelSettingsSaveError) as result:
        load_model_settings(service.settings)
    assert "test-secret" not in str(result.value)
    assert "test-secret" not in "".join(traceback.format_exception(result.value))


def test_invalid_saved_key_does_not_leak_through_startup_traceback(model_service):
    service, _, _ = model_service
    data = service.model_settings()
    data.pop("index_requires_rebuild")
    for connection in data.values():
        connection.pop("api_key_configured")
    data["generation"]["api_key"] = 12345678901234567
    settings_path(service.settings).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelSettingsSaveError) as result:
        load_model_settings(service.settings)
    assert "12345678901234567" not in "".join(traceback.format_exception(result.value))


def test_put_settings_cors_preflight_is_allowed(model_service):
    service, _, _ = model_service
    with TestClient(create_app(service)) as client:
        response = client.options("/api/v1/model-settings", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "content-type",
        })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
