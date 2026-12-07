from dataclasses import replace
from pathlib import Path

import pytest

from rag_learning.config import Settings


@pytest.mark.parametrize("rrf_k", [-1, -60])
def test_settings_reject_negative_rrf_smoothing(rrf_k):
    with pytest.raises(ValueError, match="RRF_K must be nonnegative"):
        Settings(rrf_k=rrf_k).validate()


@pytest.mark.parametrize("rrf_k", [0, 60])
def test_settings_accept_nonnegative_rrf_smoothing(rrf_k):
    Settings(rrf_k=rrf_k).validate()


def test_provider_only_configuration_ignores_unrelated_invalid_environment(monkeypatch):
    for name in (
        "MAX_UPLOAD_BYTES", "CHUNK_SIZE", "CHUNK_OVERLAP", "RETRIEVAL_CANDIDATES",
        "DEFAULT_TOP_K", "RRF_K",
    ):
        monkeypatch.setenv(name, "not-an-integer")
    monkeypatch.setenv("DATA_DIR", "~/unused-service-data")
    monkeypatch.setenv("GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "evaluation-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://provider.test/v1/")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "evaluation-embedding")
    monkeypatch.setenv("RERANK_PROVIDER", "cohere")
    monkeypatch.setenv("COHERE_API_KEY", "evaluation-rerank-key")
    monkeypatch.setenv("RERANK_MODEL", "evaluation-reranker")

    settings = Settings.from_env(providers_only=True)

    assert settings.data_dir == Path("data")
    for field in (
        "max_upload_bytes", "chunk_size", "chunk_overlap", "retrieval_candidates",
        "default_top_k", "rrf_k",
    ):
        assert getattr(settings, field) == getattr(Settings(), field)
    assert settings.embedding_provider == "openai"
    assert settings.openai_api_key == "evaluation-test-key"
    assert settings.openai_base_url == "https://provider.test/v1"
    assert settings.openai_embedding_model == "evaluation-embedding"
    assert settings.rerank_provider == "cohere"
    assert settings.cohere_api_key == "evaluation-rerank-key"
    assert settings.rerank_model == "evaluation-reranker"
    settings.validate_providers()


def test_provider_only_configuration_still_requires_cohere_credentials(monkeypatch):
    monkeypatch.setenv("GENERATION_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("RERANK_PROVIDER", "cohere")
    monkeypatch.setenv("COHERE_API_KEY", "")

    settings = Settings.from_env(providers_only=True)
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        settings.validate_providers()


def test_default_configuration_still_parses_and_validates_service_settings(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "not-an-integer")
    with pytest.raises(ValueError, match="CHUNK_SIZE must be an integer"):
        Settings.from_env()

    monkeypatch.setenv("CHUNK_SIZE", "99")
    settings = Settings.from_env()
    assert settings.chunk_size == 99
    with pytest.raises(ValueError, match="CHUNK_SIZE must be at least"):
        settings.validate()


def test_provider_validation_is_independent_and_full_validation_still_checks_both():
    local_invalid = Settings(chunk_size=1)
    local_invalid.validate_providers()
    with pytest.raises(ValueError, match="CHUNK_SIZE"):
        local_invalid.validate()

    provider_invalid = replace(Settings(), embedding_provider="unknown")
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        provider_invalid.validate_providers()
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        provider_invalid.validate()


def test_independent_role_endpoints_and_keys_override_legacy_defaults():
    settings = Settings(
        generation_provider="openai", embedding_provider="openai",
        openai_api_key="legacy-key",
        generation_base_url="http://127.0.0.1:1234/v1/",
        embedding_base_url="http://127.0.0.1:8001/v1/",
        generation_api_key="chat-key", embedding_api_key="embed-key",
        openai_generation_model="local-chat", openai_embedding_model="local-embed",
    )
    settings.validate()
    assert settings.generation_endpoint == "http://127.0.0.1:1234/v1"
    assert settings.embedding_endpoint == "http://127.0.0.1:8001/v1"
    assert settings.generation_key == "chat-key"
    assert settings.embedding_key == "embed-key"
    assert settings.effective_generation_model == "local-chat"
    assert settings.effective_embedding_model == "local-embed"
    assert settings.embedding_fingerprint == "openai:http://127.0.0.1:8001/v1:local-embed"
    assert "embed-key" not in settings.embedding_fingerprint


def test_legacy_keys_fallback_only_for_openai_and_empty_override_disables_auth():
    local = Settings(openai_api_key="legacy-key")
    assert local.generation_key == local.embedding_key == ""
    cloud = replace(local, generation_provider="openai", embedding_provider="openai")
    assert cloud.generation_key == cloud.embedding_key == "legacy-key"
    no_auth = replace(cloud, generation_api_key="", embedding_api_key="")
    no_auth.validate()
    assert no_auth.generation_key == no_auth.embedding_key == ""


def test_default_fingerprints_remain_compatible_with_existing_indexes():
    settings = Settings()
    assert settings.embedding_fingerprint == "ollama:http://localhost:11434:bge-m3"
    assert replace(settings, embedding_provider="openai").embedding_fingerprint == (
        "openai:https://api.openai.com/v1:text-embedding-3-small"
    )


def test_settings_representation_does_not_expose_credentials():
    settings = Settings(
        openai_api_key="old-private-key", cohere_api_key="rerank-private-key",
        generation_api_key="chat-private-key", embedding_api_key="embed-private-key",
    )
    assert "private-key" not in repr(settings)


def test_role_overrides_are_loaded_from_environment(monkeypatch):
    monkeypatch.setenv("GENERATION_BASE_URL", "http://chat.test:1234/v1/")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://embed.test:8080/v1/")
    monkeypatch.setenv("GENERATION_API_KEY", "chat-role-key")
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    settings = Settings.from_env(providers_only=True)
    assert settings.generation_base_url == "http://chat.test:1234/v1"
    assert settings.embedding_base_url == "http://embed.test:8080/v1"
    assert settings.generation_api_key == "chat-role-key"
    assert settings.embedding_api_key == ""


@pytest.mark.parametrize("endpoint", [
    "file:///private-key", "http://user:private-key@provider.test/v1",
    "http://provider.test/v1?key=private-key", "http://provider.test/#private-key",
    "http://provider.test:invalid", "http://provider.test:65536", "http://bad host.test",
])
@pytest.mark.parametrize("role", ["generation", "embedding"])
def test_invalid_role_endpoint_is_rejected_without_echoing_private_input(endpoint, role):
    settings = replace(Settings(), **{f"{role}_base_url": endpoint})
    with pytest.raises(ValueError) as captured:
        settings.validate_providers()
    assert "private-key" not in str(captured.value)
    assert endpoint not in str(captured.value)


@pytest.mark.parametrize("role", ["generation", "embedding"])
def test_empty_active_model_is_rejected(role):
    with pytest.raises(ValueError, match=f"{role.upper()}_MODEL"):
        replace(Settings(), **{f"{role}_model": "  "}).validate_providers()
