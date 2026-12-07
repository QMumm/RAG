"""Detect lost vectors at startup and keep read requests off full-text scans."""

import pytest
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.models import Chunk
from rag_learning.service import RAGService


def test_lost_legacy_collection_requires_rebuild_and_recovers(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path)
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda _: (FakeEmbedder(), FakeGenerator(), FakeReranker()),
    )
    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: FakeGenerator())
    service = create_service(settings)
    document = service.ingest("lesson.txt", b"A persistent retrieval lesson.")
    assert service.repository.get_index_collection_name() is None
    service.vector_store._client.delete_collection(name=service.vector_store._collection.name)

    restarted = create_service(settings)
    assert restarted.health()["status"] == "needs_rebuild"
    assert restarted.health()["indexed_vectors"] == 0
    assert restarted.repository.is_index_dirty()
    assert restarted.model_settings()["index_requires_rebuild"] is True
    with TestClient(create_app(restarted)) as client:
        payload = client.get("/api/v1/model-settings").json()
        payload.pop("index_requires_rebuild")
        for connection in payload.values():
            connection.pop("api_key_configured")
        payload["generation"]["model"] = "another-chat"
        embedder = restarted.embedder
        saved = client.put("/api/v1/model-settings", json=payload)
        assert saved.status_code == 200
        assert saved.json()["index_requires_rebuild"] is True
        assert restarted.embedder is embedder
        assert not restarted.index_mismatch
        assert restarted.repository.is_index_dirty()
        assert client.get("/health").json()["status"] == "needs_rebuild"
        with monkeypatch.context() as blocked:
            blocked.setattr(
                restarted.embedder, "embed", lambda _: pytest.fail("Called a blocked provider"),
            )
            responses = [
                client.post("/api/v1/query", json={"question": "retrieval"}),
                client.post("/api/v1/documents", files={"file": ("blocked.txt", b"retrieval")}),
            ]
        assert all(response.status_code == 409 for response in responses)
        assert all(response.json()["code"] == "INDEX_REBUILD_REQUIRED" for response in responses)
        assert len(restarted.list_documents()) == 1

        rebuilt = client.post("/api/v1/index/rebuild")
        assert rebuilt.status_code == 200
        assert rebuilt.json()["chunks_reembedded"] == document.chunk_count
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["chunks"] == health["indexed_vectors"] == document.chunk_count
        answer = client.post("/api/v1/query", json={"question": "retrieval"})
        assert answer.status_code == 200
        assert answer.json()["sources"][0]["document_id"] == document.document_id
        assert client.post(
            "/api/v1/documents", files={"file": ("extra.txt", b"Another retrieval lesson.")},
        ).status_code == 201
    assert create_service(settings).health()["status"] == "ok"


@pytest.mark.parametrize("corruption", ["missing", "extra", "orphan-only"])
def test_startup_count_mismatch_remains_dirty_until_rebuild(tmp_path, corruption):
    service, repository, vectors = make_service(tmp_path)
    if corruption != "orphan-only":
        service.ingest("lesson.txt", b"A searchable retrieval lesson.")
    if corruption == "missing":
        vectors.items.clear()
    else:
        orphan = Chunk("orphan", "missing-document", "deleted.txt", "old vector")
        vectors.upsert([orphan], [[1.0, 2.0, 3.0]])

    def restart():
        return RAGService(
            service.settings, repository, vectors,
            FakeEmbedder(), FakeGenerator(), FakeReranker(),
        )

    restarted = restart()
    assert restarted.health()["status"] == "needs_rebuild"
    assert repository.is_index_dirty()
    assert restart().health()["status"] == "needs_rebuild"
    expected_count = len(repository.all_chunks())
    assert restarted.rebuild_index() == expected_count
    assert vectors.count() == expected_count
    assert not repository.is_index_dirty()
    assert restart().health()["status"] == "ok"


def test_query_and_health_reuse_maintained_chunks_without_reading_all_text(tmp_path, monkeypatch):
    service, repository, _ = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A searchable retrieval lesson.")

    def no_full_text_scan():
        pytest.fail("A read request fetched every persisted chunk")

    with monkeypatch.context() as reads:
        reads.setattr(repository, "all_chunks", no_full_text_scan)
        assert service.query("retrieval")["sources"][0]["document_id"] == document.document_id
        assert service.query("retrieval", document_ids=[document.document_id])["sources"]
        assert service.health()["chunks"] == document.chunk_count
    assert service.delete_document(document.document_id)
    with monkeypatch.context() as reads:
        reads.setattr(repository, "all_chunks", no_full_text_scan)
        assert service.query("retrieval")["sources"] == []
        assert service.health()["chunks"] == 0


def test_startup_reads_persisted_chunks_once(tmp_path, monkeypatch):
    service, repository, vectors = make_service(tmp_path)
    reads = []
    original = repository.all_chunks

    def counted_read():
        reads.append(None)
        return original()

    monkeypatch.setattr(repository, "all_chunks", counted_read)
    restarted = RAGService(
        service.settings, repository, vectors,
        FakeEmbedder(), FakeGenerator(), FakeReranker(),
    )
    assert restarted.health()["chunks"] == 0
    assert len(reads) == 1
