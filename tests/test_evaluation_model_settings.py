"""Model evaluation follows the workbench snapshot; offline evaluation stays independent."""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from rag_learning import providers
from rag_learning.config import DEFAULT_LOCAL_EMBEDDING_MODEL, Settings
from rag_learning.model_settings import save_model_settings, settings_path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def evaluation_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dotenv.load_dotenv", lambda **_: None)
    defaults = {
        "DATA_DIR": str(tmp_path / "runtime-data"),
        "GENERATION_PROVIDER": "unused-invalid-generation-provider",
        "GENERATION_MODEL": "unused-generation-model",
        "GENERATION_BASE_URL": "",
        "GENERATION_API_KEY": "",
        "EMBEDDING_PROVIDER": "ollama",
        "EMBEDDING_MODEL": "environment-embedding",
        "EMBEDDING_BASE_URL": "http://environment-embedding.test:11434",
        "EMBEDDING_API_KEY": "",
        "OPENAI_API_KEY": "",
        "RERANK_PROVIDER": "none",
        "RERANK_MODEL": "environment-reranker",
    }
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        providers, "create_generator", lambda _: pytest.fail("Evaluation initialized a generator"),
    )
    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    return cli, Settings(data_dir=tmp_path / "runtime-data")


class FakeEmbedder:
    def __init__(self, model):
        self.model = model

    def embed(self, texts):
        return [[1.0, float(len(text) % 13), 2.0] for text in texts]


class FakeReranker:
    def score(self, query, documents):
        return [float(len(document)) for document in documents]


@pytest.mark.parametrize("embedding_provider", ["openai", "fastembed"])
def test_model_evaluation_uses_saved_embedding_and_rerank_snapshot(
    evaluation_cli, tmp_path, monkeypatch, embedding_provider,
):
    cli, initial = evaluation_cli
    saved = replace(
        initial,
        generation_provider="anthropic", generation_model="saved-unused-generation",
        generation_base_url="http://saved-generation.test/v1",
        generation_api_key="private-generation-key",
        embedding_provider=embedding_provider,
        embedding_base_url="http://saved-embedding.test/v1",
        embedding_api_key="private-embedding-key",
        embedding_model=DEFAULT_LOCAL_EMBEDDING_MODEL,
        openai_embedding_model="saved-openai-embedding",
        rerank_provider="cohere", rerank_model="saved-reranker",
        cohere_base_url="http://saved-reranker.test/v2", cohere_api_key="private-rerank-key",
    )
    save_model_settings(saved)
    snapshot_before = settings_path(saved).read_bytes()
    seen = {}

    def create_embedder(settings):
        seen["embedding"] = settings
        return FakeEmbedder(settings.effective_embedding_model)

    def create_reranker(settings):
        seen["rerank"] = settings
        return FakeReranker()

    monkeypatch.setattr(providers, "create_embedder", create_embedder)
    monkeypatch.setattr(providers, "create_reranker", create_reranker)
    output = tmp_path / "evaluation.json"
    assert cli(["--output", str(output)]) == 0

    used = seen["embedding"]
    assert used.data_dir == saved.data_dir
    assert used.embedding_provider == embedding_provider
    assert used.effective_embedding_model == saved.effective_embedding_model
    assert used.embedding_endpoint == saved.embedding_endpoint
    assert used.embedding_key == saved.embedding_key
    assert used.generation_provider == "anthropic"
    assert seen["rerank"] is used
    assert used.rerank_provider == "cohere"
    assert used.rerank_model == saved.rerank_model
    assert used.cohere_base_url == saved.cohere_base_url
    assert used.cohere_api_key == saved.cohere_api_key
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["metrics"]) == {"bm25", "vector", "rrf", "rerank"}
    assert report["config"]["embedding_model"] == saved.effective_embedding_model
    assert report["config"]["rerank_provider"] == "cohere"
    assert report["config"]["rerank_model"] == "saved-reranker"
    assert "private-" not in output.read_text(encoding="utf-8")
    assert settings_path(saved).read_bytes() == snapshot_before


def test_without_snapshot_evaluation_keeps_environment_retrieval_configuration(
    evaluation_cli, tmp_path, monkeypatch,
):
    cli, initial = evaluation_cli
    assert not settings_path(initial).exists()
    seen = []

    def create_embedder(settings):
        seen.append(settings)
        return FakeEmbedder(settings.effective_embedding_model)

    monkeypatch.setattr(providers, "create_embedder", create_embedder)
    monkeypatch.setattr(
        providers, "create_reranker", lambda _: pytest.fail("Initialized disabled reranker"),
    )
    output = tmp_path / "evaluation.json"
    assert cli(["--output", str(output)]) == 0
    assert seen[0].embedding_provider == "ollama"
    assert seen[0].effective_embedding_model == "environment-embedding"
    assert seen[0].embedding_endpoint == "http://environment-embedding.test:11434"
    assert seen[0].data_dir == initial.data_dir
    assert json.loads(output.read_text(encoding="utf-8"))["skipped"] == {"rerank": "not_enabled"}


def test_lexical_only_does_not_read_a_broken_saved_snapshot_or_initialize_providers(
    evaluation_cli, tmp_path, monkeypatch,
):
    cli, initial = evaluation_cli
    path = settings_path(initial)
    path.parent.mkdir(parents=True)
    path.write_text('{"api_key":"private-invalid-key"', encoding="utf-8")
    original_read = Path.read_text

    def read_other_files(path, *args, **kwargs):
        if path == settings_path(initial):
            pytest.fail("Offline evaluation read model settings")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_other_files)
    monkeypatch.setattr(
        providers, "create_embedder", lambda _: pytest.fail("Offline embedding initialized"),
    )
    monkeypatch.setattr(
        providers, "create_reranker", lambda _: pytest.fail("Offline reranker initialized"),
    )
    output = tmp_path / "offline.json"
    assert cli(["--lexical-only", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["metrics"]) == {"bm25"}


@pytest.mark.parametrize("saved_content", [
    '{"api_key":"private-corrupt-key"',
    json.dumps({"generation": {"provider": "invalid", "api_key": "private-corrupt-key"}}),
])
def test_broken_saved_snapshot_reports_fixed_diagnostic_without_keys_or_output_changes(
    evaluation_cli, tmp_path, monkeypatch, capsys, saved_content,
):
    cli, initial = evaluation_cli
    path = settings_path(initial)
    path.parent.mkdir(parents=True)
    path.write_text(saved_content, encoding="utf-8")
    monkeypatch.setattr(
        providers, "create_embedder", lambda _: pytest.fail("Corrupt configuration used a model"),
    )
    monkeypatch.setattr(
        providers, "create_reranker", lambda _: pytest.fail("Corrupt configuration reranked"),
    )
    output = tmp_path / "evaluation.json"
    output.write_text("previous report", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        cli(["--output", str(output)])

    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "Saved model settings could not be loaded" in diagnostic
    assert "private-corrupt-key" not in diagnostic
    assert "Traceback" not in diagnostic
    assert output.read_text(encoding="utf-8") == "previous report"
    assert path.read_text(encoding="utf-8") == saved_content
