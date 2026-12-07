"""CPU embedding configuration and lazy loading, with no model downloads in CI."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rag_learning.config import Settings
from rag_learning.model_settings import (
    ModelConnection,
    ModelSettingsRequest,
    apply_model_settings,
    load_model_settings,
    public_model_settings,
    save_model_settings,
)
from rag_learning.providers import ProviderError

MODEL = "BAAI/bge-small-zh-v1.5"


def test_local_embedding_config_has_no_endpoint_or_credentials(tmp_path):
    settings = Settings(
        data_dir=tmp_path, embedding_provider="fastembed", embedding_model=MODEL,
        embedding_base_url="https://old.test/v1", embedding_api_key="old-secret",
    )
    settings.validate()
    assert settings.embedding_endpoint == ""
    assert settings.embedding_key == ""
    assert settings.embedding_fingerprint == f"fastembed::{MODEL}"
    public = public_model_settings(settings, needs_rebuild=False)["embedding"]
    assert public == {
        "provider": "fastembed", "base_url": "", "model": MODEL,
        "api_key_configured": False,
    }


def test_switching_to_local_embeddings_clears_old_remote_credentials_and_survives_restart(tmp_path):
    original = Settings(
        data_dir=tmp_path, embedding_provider="openai", embedding_api_key="old-secret",
        embedding_base_url="https://old.test/v1",
    )
    request = ModelSettingsRequest(
        generation=ModelConnection(provider="ollama", model="qwen2.5:3b"),
        embedding=ModelConnection(provider="fastembed", model=MODEL),
    )
    updated = apply_model_settings(original, request)
    assert updated.embedding_base_url == ""
    assert updated.embedding_api_key == ""
    assert updated.embedding_key == ""
    save_model_settings(updated)
    restored = load_model_settings(original)
    assert restored.embedding_fingerprint == updated.embedding_fingerprint
    assert restored.embedding_key == ""
    assert "old-secret" not in (tmp_path / "model-settings.json").read_text()


def test_local_model_is_only_valid_for_embedding():
    with pytest.raises(ValueError, match="GENERATION_PROVIDER"):
        replace(Settings(), generation_provider="fastembed").validate()


def test_local_embedding_environment_uses_the_small_chinese_default(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    settings = Settings.from_env(providers_only=True)
    assert settings.effective_embedding_model == MODEL
    settings.validate_providers()


def test_local_embedder_loads_once_on_first_nonempty_batch(monkeypatch, tmp_path):
    from rag_learning.local_embeddings import FastEmbedEmbeddings

    constructed = []

    class Vector(list):
        def tolist(self):
            return list(self)

    class FakeModel:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

        def embed(self, texts, **kwargs):
            return (Vector([float(index), 1.0]) for index, _ in enumerate(texts))

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FakeModel))
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "model-cache"))
    embedder = FastEmbedEmbeddings(MODEL)
    assert embedder.fingerprint == f"fastembed::{MODEL}"
    assert embedder.embed([]) == []
    assert constructed == []
    assert embedder.embed(["中文资料", "another document"]) == [[0.0, 1.0], [1.0, 1.0]]
    assert embedder.embed(["检索问题"]) == [[0.0, 1.0]]
    assert len(constructed) == 1
    assert constructed[0]["model_name"] == MODEL
    assert constructed[0]["cache_dir"] == str(tmp_path / "model-cache")
    assert constructed[0]["providers"] == ["CPUExecutionProvider"]
    assert 1 <= constructed[0]["threads"] <= 4


def test_local_embedder_redacts_download_failures(monkeypatch):
    from rag_learning.local_embeddings import FastEmbedEmbeddings

    def fail(**kwargs):
        raise RuntimeError("private download URL and credentials")

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=fail))
    with pytest.raises(ProviderError) as captured:
        FastEmbedEmbeddings(MODEL).embed(["test"])
    assert "private download" not in str(captured.value)
    assert captured.value.__cause__ is None


def test_local_embedder_reports_missing_optional_dependency(monkeypatch):
    from rag_learning.local_embeddings import FastEmbedEmbeddings

    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(ProviderError, match="local-embeddings"):
        FastEmbedEmbeddings(MODEL).embed(["test"])
