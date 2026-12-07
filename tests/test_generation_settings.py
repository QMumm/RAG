"""Generation protocol settings, credential boundaries and index compatibility."""

from dataclasses import replace

import pytest
from test_service import FakeGenerator, make_service

from rag_learning.config import Settings
from rag_learning.model_settings import (
    ModelSettingsRequest,
    apply_model_settings,
    connection_values,
    load_model_settings,
    public_model_settings,
    save_model_settings,
)

GENERATION_DEFAULTS = [
    ("openai_responses", "https://api.openai.com/v1", "gpt-4o-mini"),
    ("anthropic", "https://api.anthropic.com/v1", "claude-sonnet-4-5"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash"),
]


def request_for(settings, **generation_changes):
    payload = {role: connection_values(settings, role) for role in (
        "generation", "embedding", "rerank",
    )}
    payload["generation"].update(generation_changes)
    return ModelSettingsRequest.model_validate(payload)


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_generation_environment_defaults_are_valid(provider, url, model, monkeypatch):
    monkeypatch.setenv("GENERATION_PROVIDER", provider)
    for name in (
        "GENERATION_MODEL", "OPENAI_GENERATION_MODEL", "GENERATION_BASE_URL",
        "GENERATION_API_KEY", "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env(providers_only=True)
    settings.validate_providers()
    assert settings.generation_endpoint == url
    assert settings.effective_generation_model == model


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_generation_environment_role_overrides_win(provider, url, model, monkeypatch):
    monkeypatch.setenv("GENERATION_PROVIDER", provider)
    monkeypatch.setenv("GENERATION_BASE_URL", "https://relay.test/custom/v9/")
    monkeypatch.setenv("GENERATION_API_KEY", "role-key")
    monkeypatch.setenv("GENERATION_MODEL", "native-model")
    monkeypatch.setenv("OPENAI_GENERATION_MODEL", "openai-model")
    settings = Settings.from_env(providers_only=True)
    settings.validate_providers()
    assert settings.generation_endpoint == "https://relay.test/custom/v9"
    assert settings.generation_key == "role-key"
    assert settings.effective_generation_model == (
        "openai-model" if provider == "openai_responses" else "native-model"
    )


@pytest.mark.parametrize("provider", ["openai", "openai_responses"])
def test_openai_generation_protocols_keep_legacy_defaults(provider):
    settings = Settings(
        generation_provider=provider, openai_api_key="legacy-key",
        openai_base_url="https://openai-relay.test/v2/",
        openai_generation_model="legacy-model", generation_model="unused-native-model",
    )
    settings.validate_providers()
    assert settings.generation_key == "legacy-key"
    assert settings.generation_endpoint == "https://openai-relay.test/v2"
    assert settings.effective_generation_model == "legacy-model"
    assert replace(settings, generation_api_key="").generation_key == ""


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_native_generation_protocols_never_inherit_openai_credentials(provider):
    settings = Settings(generation_provider=provider, openai_api_key="other-protocol-key")
    settings.validate_providers()
    assert settings.generation_key == ""
    assert replace(settings, generation_api_key="native-key").generation_key == "native-key"
    assert replace(settings, generation_api_key="").generation_key == ""


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_new_protocols_are_rejected_for_embedding_and_rerank(provider, url, model):
    original = Settings()
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        replace(original, embedding_provider=provider).validate_providers()
    payload = {role: connection_values(original, role) for role in (
        "generation", "embedding", "rerank",
    )}
    for role in ("embedding", "rerank"):
        invalid = {**payload, role: {**payload[role], "provider": provider}}
        with pytest.raises(ValueError, match="Unsupported model provider"):
            apply_model_settings(original, ModelSettingsRequest.model_validate(invalid))


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_generation_save_restore_and_empty_url_use_the_same_fallback(
    provider, url, model, tmp_path,
):
    original = Settings(data_dir=tmp_path)
    updated = apply_model_settings(original, request_for(
        original, provider=provider, base_url="", model=model, api_key="protocol-key",
    ))
    assert updated.generation_endpoint == url
    assert updated.generation_key == "protocol-key"
    # Re-submitting an empty address for this protocol still means the same
    # effective endpoint and must retain that endpoint's key.
    preserved = apply_model_settings(updated, request_for(
        updated, base_url="", api_key=None,
    ))
    assert preserved.generation_key == "protocol-key"
    save_model_settings(preserved)
    restored = load_model_settings(original)
    assert connection_values(restored, "generation") == connection_values(updated, "generation")
    assert restored.embedding_fingerprint == original.embedding_fingerprint
    public = public_model_settings(restored, needs_rebuild=False)["generation"]
    assert public == {
        "provider": provider, "base_url": url, "model": model, "api_key_configured": True,
    }
    assert "protocol-key" not in str(public)


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_protocol_switch_clears_old_key_even_at_same_relay_and_survives_restart(
    provider, url, model, tmp_path,
):
    original = Settings(
        data_dir=tmp_path, generation_provider="openai", generation_api_key="old-secret",
        generation_base_url="https://relay.test/v1", openai_api_key="legacy-secret",
    )
    updated = apply_model_settings(original, request_for(
        original, provider=provider, model=model, api_key=None,
    ))
    assert updated.generation_key == ""
    save_model_settings(updated)
    restored = load_model_settings(original)
    assert restored.generation_provider == provider
    assert restored.generation_key == ""
    replaced = apply_model_settings(updated, request_for(updated, api_key="new-secret"))
    assert replaced.generation_key == "new-secret"


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_new_generation_protocol_endpoint_change_clears_key(provider, url, model):
    original = Settings(
        generation_provider=provider, generation_api_key="old-secret",
        generation_base_url="https://relay.test/v1", generation_model=model,
        openai_generation_model=model,
    )
    updated = apply_model_settings(original, request_for(
        original, base_url="https://different-relay.test/v1", api_key=None,
    ))
    assert updated.generation_key == ""


@pytest.mark.parametrize("provider,url,model", GENERATION_DEFAULTS)
def test_generation_protocol_change_preserves_existing_index(
    provider, url, model, tmp_path, monkeypatch,
):
    service, repository, store = make_service(tmp_path)
    service.embedder.fingerprint = service.settings.embedding_fingerprint
    repository.set_index_fingerprint(service.embedder.fingerprint)
    service.ingest("lesson.txt", b"RAG retrieves relevant documents.")
    embedder = service.embedder
    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: FakeGenerator())
    monkeypatch.setattr(
        "rag_learning.service.create_embedder", lambda _: pytest.fail("Embedding changed"),
    )
    result = service.update_model_settings(request_for(
        service.settings, provider=provider, base_url=url, model=model, api_key="new-key",
    ))
    assert result["index_requires_rebuild"] is False
    assert service.embedder is embedder
    assert repository.get_index_fingerprint() == embedder.fingerprint
    assert service.query("RAG?")["answer"]
