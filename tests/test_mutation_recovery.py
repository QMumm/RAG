"""Incomplete document changes must remain visible and recoverable after restart."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from chromadb.api.models.Collection import Collection
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app
from rag_learning.service import IndexMismatchError, IndexRebuildError, RAGService
from rag_learning.storage import ChromaVectorStore, SQLiteRepository


def restart(service):
    repository = SQLiteRepository(service.settings.sqlite_path)
    embedder = FakeEmbedder()
    vectors = ChromaVectorStore(
        service.settings.chroma_dir, embedder.fingerprint,
        collection_name=repository.get_index_collection_name(),
    )
    return RAGService(
        service.settings, repository, vectors, embedder, FakeGenerator(), FakeReranker(),
    )


@pytest.fixture
def persistent_service(tmp_path):
    service, _, _ = make_service(tmp_path)
    return restart(service)


def assert_needs_rebuild(service):
    assert service.repository.is_index_dirty()
    assert service.health()["status"] == "needs_rebuild"
    with pytest.raises(IndexMismatchError, match="Rebuild the index"):
        service.query("retrieval")
    with pytest.raises(IndexMismatchError, match="Rebuild the index"):
        service.ingest("blocked.txt", b"Do not save this upload.")


def test_mutation_marker_precedes_metadata_and_vector_changes(persistent_service, monkeypatch):
    service = persistent_service
    repository = service.repository
    vectors = service.vector_store
    original_add = repository.add_document
    original_upsert = vectors.upsert
    original_delete = vectors.delete
    original_metadata_delete = repository.delete_document

    def guarded_add(*args):
        assert repository.is_index_dirty()
        return original_add(*args)

    def guarded_upsert(*args):
        assert repository.is_index_dirty()
        return original_upsert(*args)

    def guarded_delete(*args):
        assert repository.is_index_dirty()
        return original_delete(*args)

    def guarded_metadata_delete(*args):
        assert repository.is_index_dirty()
        return original_metadata_delete(*args)

    monkeypatch.setattr(repository, "add_document", guarded_add)
    monkeypatch.setattr(repository, "delete_document", guarded_metadata_delete)
    monkeypatch.setattr(vectors, "upsert", guarded_upsert)
    monkeypatch.setattr(vectors, "delete", guarded_delete)
    document = service.ingest("lesson.txt", b"A retrieval lesson.")
    assert not repository.is_index_dirty()
    assert service.delete_document(document.document_id)
    assert not repository.is_index_dirty()


def test_later_vector_delete_failure_survives_restart_and_rebuild(
    persistent_service, monkeypatch,
):
    service = persistent_service
    document = service.ingest("lesson.txt", b"retrieval evidence " * 100)
    before = service.vector_store.count()
    assert before > 2
    original_delete = Collection.delete
    calls = 0

    def fail_second(collection, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second delete batch failed")
        return original_delete(collection, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(service.vector_store._client, "get_max_batch_size", lambda: 2)
        patch.setattr(Collection, "delete", fail_second)
        with pytest.raises(RuntimeError, match="second delete batch failed"):
            service.delete_document(document.document_id)

    assert service.vector_store.count() == before - 2
    assert service.repository.get_document(document.document_id) == document
    assert_needs_rebuild(service)
    reopened = restart(service)
    assert_needs_rebuild(reopened)
    assert reopened.rebuild_index() == before
    assert not reopened.repository.is_index_dirty()
    restored = restart(reopened)
    assert restored.health()["status"] == "ok"
    assert restored.query("retrieval")["sources"]


def test_sqlite_delete_failure_keeps_dirty_until_verified_rebuild(persistent_service):
    service = persistent_service
    document = service.ingest("lesson.txt", b"A searchable retrieval lesson.")
    with service.repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER fail_delete BEFORE DELETE ON documents "
            "BEGIN SELECT RAISE(ABORT, 'metadata delete failed'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="metadata delete failed"):
        service.delete_document(document.document_id)

    assert service.repository.get_document(document.document_id) == document
    assert service.vector_store.count() == 0
    assert service.bm25.chunks == service.repository.all_chunks()
    assert_needs_rebuild(restart(service))
    with service.repository._connect() as connection:
        connection.execute("DROP TRIGGER fail_delete")
    service.rebuild_index()
    assert service.health()["status"] == "ok"
    assert service.query("retrieval")["sources"]


def test_locked_upload_can_be_deleted_again_without_losing_its_record(
    persistent_service, monkeypatch,
):
    service = persistent_service
    document = service.ingest("locked.txt", b"Important retrieval evidence.")
    kept = service.ingest("kept.txt", b"Another retrieval lesson.")
    upload = Path(document.stored_path)
    original_unlink = Path.unlink

    def locked_unlink(target, *args, **kwargs):
        if target == upload:
            raise PermissionError("upload is locked")
        return original_unlink(target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked_unlink)
        with pytest.raises(PermissionError, match="upload is locked"):
            service.delete_document(document.document_id)

    assert upload.exists()
    assert service.repository.get_document(document.document_id) == document
    assert service.bm25.chunks == service.repository.all_chunks()
    assert_needs_rebuild(service)
    reopened = restart(service)
    assert reopened.delete_document(document.document_id)
    assert not upload.exists()
    assert reopened.repository.get_document(document.document_id) is None
    assert reopened.bm25.chunks == reopened.repository.all_chunks()
    # A retry cannot prove that other documents were not affected by an earlier failure.
    assert_needs_rebuild(reopened)
    reopened.rebuild_index()
    assert reopened.health()["status"] == "ok"
    assert reopened.query("retrieval")["sources"][0]["document_id"] == kept.document_id


def test_complete_upload_rollback_restores_clean_state(persistent_service, monkeypatch):
    service = persistent_service
    existing = service.ingest("existing.txt", b"Existing retrieval evidence.")
    original_upsert = service.vector_store.upsert

    def partial_write(chunks, embeddings):
        original_upsert(chunks, embeddings)
        raise RuntimeError("upload vector failure")

    monkeypatch.setattr(service.vector_store, "upsert", partial_write)
    with pytest.raises(RuntimeError, match="upload vector failure"):
        service.ingest("failed.txt", b"New evidence that must be rolled back.")

    assert service.repository.list_documents() == [existing]
    assert service.vector_store.count() == existing.chunk_count
    assert service.bm25.chunks == service.repository.all_chunks()
    assert not service.repository.is_index_dirty()
    assert restart(service).health()["status"] == "ok"


@pytest.mark.parametrize("rollback", ["vector", "metadata"])
def test_failed_upload_rollback_stays_dirty_and_rebuild_recovers(
    persistent_service, monkeypatch, rollback,
):
    service = persistent_service
    existing = service.ingest("existing.txt", b"Existing retrieval evidence.")
    original_upsert = service.vector_store.upsert

    def partial_write(chunks, embeddings):
        original_upsert(chunks, embeddings)
        raise RuntimeError("upload vector failure")

    def fail_cleanup(*args):
        raise RuntimeError("vector rollback failed")

    if rollback == "metadata":
        with service.repository._connect() as connection:
            connection.execute(
                "CREATE TRIGGER fail_cleanup BEFORE DELETE ON documents "
                "BEGIN SELECT RAISE(ABORT, 'metadata rollback failed'); END"
            )
    with monkeypatch.context() as patch:
        patch.setattr(service.vector_store, "upsert", partial_write)
        if rollback == "vector":
            patch.setattr(service.vector_store, "delete", fail_cleanup)
        with pytest.raises(RuntimeError, match="upload vector failure"):
            service.ingest("failed.txt", b"New retrieval evidence.")

    assert Path(existing.stored_path).exists()
    assert service.bm25.chunks == service.repository.all_chunks()
    assert_needs_rebuild(service)
    reopened = restart(service)
    assert_needs_rebuild(reopened)
    reopened.rebuild_index()
    assert not reopened.repository.is_index_dirty()
    assert reopened.vector_store.count() == len(reopened.repository.all_chunks())
    assert reopened.query("retrieval")["sources"]


def test_interrupted_upload_remains_dirty_after_restart(persistent_service, monkeypatch):
    service = persistent_service

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(service.vector_store, "upsert", interrupted)
    with pytest.raises(KeyboardInterrupt):
        service.ingest("interrupted.txt", b"Retrieval evidence.")

    reopened = restart(service)
    assert_needs_rebuild(reopened)
    reopened.rebuild_index()
    assert reopened.health()["status"] == "ok"


@pytest.mark.parametrize("stage", ["embedding", "commit"])
def test_failed_rebuild_cannot_clear_dirty_recovery_requirement(
    persistent_service, monkeypatch, stage,
):
    service = persistent_service
    service.ingest("lesson.txt", b"Retrieval evidence.")
    service.repository.set_index_dirty(True)
    reopened = restart(service)

    def fail(*args):
        raise RuntimeError("rebuild failed")

    target, method = (
        (reopened.embedder, "embed") if stage == "embedding"
        else (reopened.repository, "set_index_state")
    )
    with monkeypatch.context() as patch:
        patch.setattr(target, method, fail)
        expected = RuntimeError if stage == "embedding" else IndexRebuildError
        with pytest.raises(expected):
            reopened.rebuild_index()

    assert_needs_rebuild(reopened)
    assert_needs_rebuild(restart(reopened))
    reopened.rebuild_index()
    assert reopened.health()["status"] == "ok"


def test_dirty_marker_write_failure_prevents_document_changes(persistent_service):
    service = persistent_service
    with service.repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER fail_mark BEFORE INSERT ON settings "
            "WHEN NEW.key='index_dirty' "
            "BEGIN SELECT RAISE(ABORT, 'cannot mark dirty'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="cannot mark dirty"):
        service.ingest("blocked.txt", b"Retrieval evidence.")

    assert service.repository.list_documents() == []
    assert service.vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_dirty_index_reuses_existing_api_rebuild_contract(persistent_service):
    service = persistent_service
    service.repository.set_index_dirty(True)
    reopened = restart(service)
    with TestClient(create_app(reopened)) as client:
        assert client.get("/health").json()["status"] == "needs_rebuild"
        response = client.post("/api/v1/query", json={"question": "retrieval"})
        assert response.status_code == 409
        assert response.json()["code"] == "INDEX_REBUILD_REQUIRED"
        response = client.post(
            "/api/v1/documents", files={"file": ("blocked.txt", b"Retrieval evidence.")},
        )
        assert response.status_code == 409
        assert response.json()["code"] == "INDEX_REBUILD_REQUIRED"
        assert client.post("/api/v1/index/rebuild").status_code == 200
        assert client.get("/health").json()["status"] == "ok"


def test_index_commit_clears_dirty_in_same_transaction_as_pointer(tmp_path):
    repository = SQLiteRepository(tmp_path / "metadata.sqlite3")
    repository.set_index_state("old-model", "old-collection")
    repository.set_index_dirty(True)
    with repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER fail_clear BEFORE UPDATE ON settings "
            "WHEN NEW.key='index_dirty' AND NEW.value='0' "
            "BEGIN SELECT RAISE(ABORT, 'cannot clear dirty'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="cannot clear dirty"):
        repository.set_index_state("new-model", "new-collection")

    reopened = SQLiteRepository(repository.path)
    assert reopened.get_index_fingerprint() == "old-model"
    assert reopened.get_index_collection_name() == "old-collection"
    assert reopened.is_index_dirty()
    with repository._connect() as connection:
        connection.execute("DROP TRIGGER fail_clear")
    repository.set_index_state("new-model", "new-collection")
    assert not SQLiteRepository(repository.path).is_index_dirty()


@pytest.mark.parametrize("failure", [False, True])
def test_sqlite_connections_close_after_commit_or_rollback(tmp_path, failure):
    with TemporaryDirectory(dir=tmp_path) as directory:
        repository = SQLiteRepository(Path(directory) / "metadata.sqlite3")
        try:
            with repository._connect() as connection:
                connection.execute("INSERT INTO settings VALUES('index_dirty', '1')")
                if failure:
                    raise RuntimeError("roll back")
        except RuntimeError:
            pass

        assert repository.is_index_dirty() is not failure
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
        # Keep both objects referenced while deleting the directory: no GC-dependent release.
