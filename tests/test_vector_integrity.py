"""Vector IDs must match persisted chunks; missing candidate metadata is corruption."""

import pytest
from chromadb.api.models.Collection import Collection
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.models import Chunk
from rag_learning.storage import ChromaVectorStore


@pytest.fixture
def persistent_service(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda _: (FakeEmbedder(), FakeGenerator(), FakeReranker()),
    )
    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: FakeGenerator())
    return create_service(Settings(data_dir=tmp_path))


@pytest.mark.parametrize("explicit_pointer", [False, True])
def test_same_count_wrong_vector_ids_require_rebuild_after_restart(
    persistent_service, monkeypatch, explicit_pointer,
):
    service = persistent_service
    document = service.ingest("lesson.txt", b"Retrieval evidence about indexing.")
    if explicit_pointer:
        service.rebuild_index()
    original = service.repository.all_chunks()[0]
    vectors = service.vector_store
    vectors.delete([original.chunk_id])
    vectors.upsert([
        Chunk("orphan-vector", original.document_id, "lesson.txt", "stale evidence"),
    ], [[1.0, 2.0, 3.0]])
    assert vectors.count() == document.chunk_count == 1

    restarted = create_service(service.settings)
    assert restarted.health()["status"] == "needs_rebuild"
    assert restarted.repository.is_index_dirty()
    assert restarted.model_settings()["index_requires_rebuild"] is True
    with TestClient(create_app(restarted)) as client:
        with monkeypatch.context() as blocked:
            blocked.setattr(
                restarted.embedder, "embed", lambda _: pytest.fail("Embedded corrupt index"),
            )
            responses = [
                client.post("/api/v1/query", json={"question": "unseen"}),
                client.post("/api/v1/documents", files={"file": ("new.txt", b"new evidence")}),
            ]
        assert all(response.status_code == 409 for response in responses)
        assert all(response.json()["code"] == "INDEX_REBUILD_REQUIRED" for response in responses)
        assert client.post("/api/v1/index/rebuild").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        result = client.post("/api/v1/query", json={"question": "unseen"})
        assert result.status_code == 200
        assert result.json()["sources"][0]["document_id"] == document.document_id
    assert create_service(service.settings).health()["status"] == "ok"


@pytest.mark.parametrize("corruption", ["orphan_vector", "missing_metadata"])
@pytest.mark.parametrize("scoped", [False, True])
def test_runtime_missing_candidate_metadata_blocks_generation_and_survives_restart(
    persistent_service, monkeypatch, corruption, scoped,
):
    service = persistent_service
    broken = service.ingest("broken.txt", b"retrieval evidence that will be damaged")
    kept = service.ingest("kept.txt", b"retrieval evidence that remains available")
    original = service.repository.chunks_for_document(broken.document_id)[0]
    vectors = service.vector_store
    if corruption == "orphan_vector":
        vectors.delete([original.chunk_id])
        vectors.upsert([
            Chunk("private-orphan-id", original.document_id, "broken.txt", "stale evidence"),
        ], [[1.0, 2.0, 3.0]])
    else:
        with service.repository._connect() as connection:
            connection.execute("DELETE FROM chunks WHERE chunk_id = ?", (original.chunk_id,))
    generated = []
    monkeypatch.setattr(
        service.generator, "generate", lambda *args: generated.append(args) or "unexpected",
    )
    monkeypatch.setattr(
        service.reranker, "score", lambda *_: pytest.fail("Reranked a corrupt index"),
    )
    payload = {"question": "retrieval", "include_debug": True}
    if scoped:
        payload["document_ids"] = [broken.document_id, kept.document_id]
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json=payload)
        assert response.status_code == 409
        assert response.json()["code"] == "INDEX_REBUILD_REQUIRED"
        assert response.headers["X-Request-ID"] == response.json()["request_id"]
        assert "private-orphan-id" not in response.text
        assert not generated
        assert service.repository.is_index_dirty()
        assert client.get("/health").json()["status"] == "needs_rebuild"

        # Saving an unrelated generation setting cannot acknowledge or hide corruption.
        configuration = client.get("/api/v1/model-settings").json()
        configuration.pop("index_requires_rebuild")
        for connection in configuration.values():
            connection.pop("api_key_configured")
        configuration["generation"]["model"] = "changed-chat-model"
        saved = client.put("/api/v1/model-settings", json=configuration)
        assert saved.status_code == 200
        assert saved.json()["index_requires_rebuild"] is True

    restarted = create_service(service.settings)
    assert restarted.repository.is_index_dirty()
    with TestClient(create_app(restarted)) as client:
        assert client.post("/api/v1/query", json=payload).status_code == 409
        assert client.post("/api/v1/index/rebuild").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        result = client.post("/api/v1/query", json=payload)
        assert result.status_code == 200
        assert kept.document_id in {source["document_id"] for source in result.json()["sources"]}
    assert create_service(service.settings).health()["status"] == "ok"


def test_vector_id_verification_pages_only_ids_and_compares_complete_sets(tmp_path, monkeypatch):
    store = ChromaVectorStore(tmp_path / "vectors", "test")
    chunks = [Chunk(f"id-{index}", "doc", "lesson.txt", "evidence") for index in range(7)]
    store.upsert(chunks, [[1.0, float(index)] for index in range(7)])
    monkeypatch.setattr(ChromaVectorStore, "_ID_PAGE_SIZE", 2)
    original_get = Collection.get
    calls = []

    def read_ids(collection, **kwargs):
        assert kwargs["include"] == []
        assert kwargs["limit"] <= 2
        calls.append(kwargs["offset"])
        return original_get(collection, **kwargs)

    monkeypatch.setattr(Collection, "get", read_ids)
    expected = [chunk.chunk_id for chunk in chunks][::-1]
    assert store.matches_chunk_ids(expected) is True
    assert calls == [0, 2, 4, 6]
    assert store.matches_chunk_ids(expected[:-1]) is False
    assert store.matches_chunk_ids(expected[:-1] + ["wrong-id"]) is False
    assert store.matches_chunk_ids(expected[:-1] + [expected[0]]) is False


def test_unknown_runtime_candidate_stays_dirty_after_the_adapter_is_restored(
    persistent_service, monkeypatch,
):
    service = persistent_service
    document = service.ingest("lesson.txt", b"retrieval evidence")
    with TestClient(create_app(service)) as client:
        with monkeypatch.context() as broken_adapter:
            broken_adapter.setattr(
                service.vector_store, "query", lambda *_args, **_kwargs: [("orphan", 0.0)],
            )
            response = client.post("/api/v1/query", json={"question": "unseen"})
        assert response.status_code == 409
        assert service.vector_store.matches_chunk_ids([
            chunk.chunk_id for chunk in service.repository.all_chunks()
        ]) is True
    restarted = create_service(service.settings)
    assert restarted.health()["status"] == "needs_rebuild"
    with TestClient(create_app(restarted)) as client:
        assert client.post("/api/v1/query", json={"question": "retrieval"}).status_code == 409
        assert client.post("/api/v1/index/rebuild").status_code == 200
        result = client.post("/api/v1/query", json={"question": "retrieval"})
        assert result.status_code == 200
        assert result.json()["sources"][0]["document_id"] == document.document_id


@pytest.mark.parametrize("corruption", ["repeated_page", "short_page", "unknown_id"])
def test_vector_id_verification_rejects_incomplete_or_invalid_pages(
    tmp_path, monkeypatch, corruption,
):
    store = ChromaVectorStore(tmp_path / "vectors", "test")
    chunks = [Chunk(f"id-{index}", "doc", "lesson.txt", "evidence") for index in range(5)]
    store.upsert(chunks, [[1.0, float(index)] for index in range(5)])
    monkeypatch.setattr(ChromaVectorStore, "_ID_PAGE_SIZE", 2)
    original_get = Collection.get

    def corrupt_page(collection, **kwargs):
        result = original_get(collection, **kwargs)
        if kwargs["offset"] == 2:
            if corruption == "repeated_page":
                result = original_get(collection, **{**kwargs, "offset": 0})
            elif corruption == "short_page":
                result["ids"] = result["ids"][:1]
            else:
                result["ids"][0] = "unknown-id"
        return result

    monkeypatch.setattr(Collection, "get", corrupt_page)
    assert store.matches_chunk_ids([chunk.chunk_id for chunk in chunks]) is False


def test_empty_vector_integrity_and_health_do_not_scan_ids_repeatedly(
    persistent_service, monkeypatch,
):
    service = persistent_service
    assert service.vector_store.matches_chunk_ids([]) is True
    service.ingest("lesson.txt", b"retrieval evidence")
    with monkeypatch.context() as reads:
        reads.setattr(
            service.vector_store, "matches_chunk_ids",
            lambda _: pytest.fail("Read request scanned every vector ID"),
        )
        assert service.health()["status"] == "ok"
        assert service.query("retrieval")["sources"]
