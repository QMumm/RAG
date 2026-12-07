"""Exercise replacement commits through HTTP and service startup with real Chroma."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from chromadb.errors import NotFoundError
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.storage import ChromaVectorStore, SQLiteRepository


@pytest.mark.parametrize("mismatch", [False, True])
def test_rebuild_storage_failure_is_retryable_without_disclosing_details(
    tmp_path, monkeypatch, mismatch,
):
    service, repository, vectors = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A lesson about retrieval.")
    fingerprint = repository.get_index_fingerprint()
    original_replace = vectors.replace
    service.index_mismatch = mismatch

    def fail_replace(*args):
        raise OSError("private-storage-path: disk full")

    monkeypatch.setattr(vectors, "replace", fail_replace)
    with TestClient(create_app(service)) as client:
        failed = client.post("/api/v1/index/rebuild")
        assert failed.status_code == 503
        assert "previous index was preserved" in failed.json()["detail"]
        assert "private-storage-path" not in failed.text
        assert repository.get_index_fingerprint() == fingerprint
        assert vectors.count() == document.chunk_count
        assert service.index_mismatch is mismatch
        query = client.post("/api/v1/query", json={"question": "retrieval"})
        assert query.status_code == (409 if mismatch else 200)

        monkeypatch.setattr(vectors, "replace", original_replace)
        retried = client.post("/api/v1/index/rebuild")
        assert retried.status_code == 200
        assert retried.json()["chunks_reembedded"] == document.chunk_count
        assert client.get("/health").json()["status"] == "ok"


class ChangedEmbedder:
    fingerprint = "fake:new-dimension"

    def embed(self, texts):
        return [[float(len(text)), 2.0, 3.0, 4.0] for text in texts]


def test_rebuilt_collection_survives_restart_and_dimension_change(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path)
    embedder = FakeEmbedder()
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda config: (embedder, FakeGenerator(), FakeReranker()),
    )
    service = create_service(settings)
    document = service.ingest("lesson.txt", b"A persistent lesson about retrieval.")

    embedder = ChangedEmbedder()
    changed = create_service(settings)
    assert changed.index_mismatch
    assert changed.health()["indexed_vectors"] == document.chunk_count
    assert changed.rebuild_index() == document.chunk_count
    collection_name = changed.repository.get_index_collection_name()
    assert collection_name is not None

    restarted = create_service(settings)
    assert not restarted.index_mismatch
    assert restarted.repository.get_index_collection_name() == collection_name
    assert restarted.query("retrieval")["sources"][0]["document_id"] == document.document_id
    extra = restarted.ingest("extra.txt", b"Another lesson about retrieval.")
    assert restarted.delete_document(extra.document_id)
    assert restarted.delete_document(document.document_id)
    assert restarted.health()["indexed_vectors"] == 0


def test_failed_model_change_reopens_legacy_collection_on_original_config(
    tmp_path, monkeypatch,
):
    settings = Settings(data_dir=tmp_path)
    embedder = FakeEmbedder()
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda config: (embedder, FakeGenerator(), FakeReranker()),
    )
    service = create_service(settings)
    document = service.ingest("lesson.txt", b"Keep this original retrieval lesson.")
    assert service.repository.get_index_collection_name() is None

    class FailingEmbedder(ChangedEmbedder):
        def embed(self, texts):
            raise ValueError("simulated embedding failure")

    embedder = FailingEmbedder()
    changed = create_service(replace(settings, embedding_model="changed-model"))
    assert changed.index_mismatch
    assert changed.health()["indexed_vectors"] == document.chunk_count
    with pytest.raises(ValueError, match="simulated embedding failure"):
        changed.rebuild_index()

    embedder = FakeEmbedder()
    restored = create_service(settings)
    assert restored.repository.get_index_fingerprint() == embedder.fingerprint
    assert not restored.index_mismatch
    assert restored.query("retrieval")["sources"][0]["document_id"] == document.document_id


def test_startup_rejects_missing_explicit_collection(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path)
    embedder = FakeEmbedder()
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda config: (embedder, FakeGenerator(), FakeReranker()),
    )
    repository = SQLiteRepository(settings.sqlite_path)
    repository.set_index_state(embedder.fingerprint, "missing_collection")

    with pytest.raises(NotFoundError, match="missing_collection"):
        create_service(settings)


def test_rebuilt_index_is_readable_from_a_new_python_process(tmp_path):
    script = """
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
sys.path.insert(0, str(Path.cwd() / "tests"))
from rag_learning import api
from rag_learning.config import Settings
from test_service import FakeEmbedder, FakeGenerator, FakeReranker

api.create_providers = lambda _: (FakeEmbedder(), FakeGenerator(), FakeReranker())
service = api.create_service(Settings(data_dir=Path(sys.argv[1])))
document = service.ingest("lesson.txt", b"A persistent retrieval lesson.")
service.rebuild_index()
print(json.dumps({"document_id": document.document_id}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
    )
    document_id = json.loads(completed.stdout)["document_id"]
    # This process has never opened this data directory; no Chroma client is cached for it.
    repository = SQLiteRepository(Settings(data_dir=tmp_path).sqlite_path)
    store = ChromaVectorStore(
        Settings(data_dir=tmp_path).chroma_dir,
        FakeEmbedder.fingerprint,
        collection_name=repository.get_index_collection_name(),
    )
    chunks = repository.all_chunks()
    assert repository.get_index_fingerprint() == FakeEmbedder.fingerprint
    assert len(chunks) == store.count() == 1
    assert chunks[0].document_id == document_id
    assert store.query(FakeEmbedder().embed(["retrieval"])[0], 1)[0][0] == chunks[0].chunk_id
