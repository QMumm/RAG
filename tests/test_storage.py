from __future__ import annotations

import sqlite3

import pytest
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError

from rag_learning.models import Chunk
from rag_learning.storage import ChromaVectorStore, SQLiteRepository


def chunk(chunk_id: str) -> Chunk:
    return Chunk(chunk_id, "document", "lesson.txt", f"Text for {chunk_id}")


@pytest.fixture
def indexed_store(tmp_path):
    repository = SQLiteRepository(tmp_path / "metadata.sqlite3")
    store = ChromaVectorStore(tmp_path / "chroma", "old-model")
    store.upsert([chunk("old")], [[1.0, 0.0]])
    repository.set_index_state("old-model", store._collection.name)
    return store, repository, tmp_path / "chroma"


def test_index_state_update_rolls_back_both_settings(tmp_path):
    repository = SQLiteRepository(tmp_path / "metadata.sqlite3")
    repository.set_index_state("old-model", "old-collection")
    with repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER reject_pointer BEFORE INSERT ON settings "
            "WHEN NEW.key='index_collection_name' "
            "BEGIN SELECT RAISE(ABORT, 'simulated pointer failure'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="pointer failure"):
        repository.set_index_state("new-model", "new-collection")

    reopened = SQLiteRepository(repository.path)
    assert reopened.get_index_fingerprint() == "old-model"
    assert reopened.get_index_collection_name() == "old-collection"


def test_upload_and_delete_respect_vector_store_batch_limit(indexed_store, monkeypatch):
    store, _, _ = indexed_store
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 2)
    original_upsert = Collection.upsert
    original_delete = Collection.delete

    def limited_upsert(collection, **kwargs):
        if len(kwargs["ids"]) > 2:
            raise ValueError("vector write batch limit exceeded")
        return original_upsert(collection, **kwargs)

    def limited_delete(collection, **kwargs):
        if len(kwargs["ids"]) > 2:
            raise ValueError("vector delete batch limit exceeded")
        return original_delete(collection, **kwargs)

    monkeypatch.setattr(Collection, "upsert", limited_upsert)
    monkeypatch.setattr(Collection, "delete", limited_delete)
    chunks = [chunk(f"new-{index}") for index in range(5)]
    vectors = [[float(index + 1), 1.0] for index in range(5)]
    store.upsert(chunks, vectors)

    assert store.count() == 6
    for item, vector in zip(chunks, vectors, strict=True):
        assert store.query(vector, 1)[0][0] == item.chunk_id
    store.delete([item.chunk_id for item in chunks])
    assert store._collection.get(include=[])["ids"] == ["old"]


def test_failed_later_vector_upload_batch_rolls_back_only_new_document(tmp_path, monkeypatch):
    from test_service import make_service

    service, repository, _ = make_service(tmp_path)
    store = ChromaVectorStore(tmp_path / "chroma", service.embedder.fingerprint)
    service.vector_store = store
    existing = service.ingest("existing.txt", b"Previously indexed retrieval lesson.")
    existing_chunks = repository.chunks_for_document(existing.document_id)
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 2)
    original_upsert = Collection.upsert
    calls = 0

    def fail_second_batch(collection, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second vector batch failed")
        return original_upsert(collection, **kwargs)

    monkeypatch.setattr(Collection, "upsert", fail_second_batch)
    with pytest.raises(RuntimeError, match="second vector batch failed"):
        service.ingest("long.txt", b"new retrieval text " * 100)

    assert repository.list_documents() == [existing]
    assert repository.all_chunks() == existing_chunks
    assert set(store._collection.get(include=[])["ids"]) == {
        item.chunk_id for item in existing_chunks
    }
    assert [item.name for item in service.settings.upload_dir.iterdir()] == [
        existing.document_id + ".txt"
    ]
    assert service.query("retrieval")["sources"][0]["document_id"] == existing.document_id


def test_replace_batches_and_persists_collection_for_restart(indexed_store, monkeypatch):
    store, repository, persist_dir = indexed_store
    old_name = store._collection.name
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 1)

    store.replace(
        [chunk("new-a"), chunk("new-b")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        lambda name: repository.set_index_state("new-model", name),
    )

    assert repository.get_index_fingerprint() == "new-model"
    assert repository.get_index_collection_name() == store._collection.name != old_name
    assert set(store._collection.get(include=[])["ids"]) == {"new-a", "new-b"}
    with pytest.raises(NotFoundError):
        store._client.get_collection(old_name)

    reopened = ChromaVectorStore(
        persist_dir, "new-model", collection_name=repository.get_index_collection_name()
    )
    assert reopened.count() == 2
    assert reopened.query([0.0, 1.0, 0.0], 1)[0][0] == "new-b"
    reopened.upsert([chunk("new-c")], [[0.0, 0.0, 1.0]])
    reopened.delete(["new-a"])
    assert set(reopened._collection.get(include=[])["ids"]) == {"new-b", "new-c"}


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_partial_staging_write_preserves_active_vectors(
    indexed_store, monkeypatch, cleanup_fails
):
    store, repository, persist_dir = indexed_store
    old_name = store._collection.name
    original_upsert = Collection.upsert

    def partial_write(collection, **kwargs):
        original_upsert(
            collection, **{key: value[:1] for key, value in kwargs.items()}
        )
        raise RuntimeError("simulated partial write")

    monkeypatch.setattr(Collection, "upsert", partial_write)
    if cleanup_fails:
        def broken_cleanup(name):
            raise RuntimeError("simulated cleanup failure")

        monkeypatch.setattr(store._client, "delete_collection", broken_cleanup)

    with pytest.raises(RuntimeError, match="partial write"):
        store.replace(
            [chunk("new-a"), chunk("new-b")],
            [[0.0, 1.0], [1.0, 1.0]],
            lambda name: repository.set_index_state("new-model", name),
        )

    assert repository.get_index_fingerprint() == "old-model"
    assert repository.get_index_collection_name() == old_name
    assert store._collection.name == old_name
    assert store.query([1.0, 0.0], 1) == [("old", 0.0)]
    reopened = ChromaVectorStore(persist_dir, "old-model", collection_name=old_name)
    assert reopened.query([1.0, 0.0], 1) == [("old", 0.0)]
    if not cleanup_fails:
        assert [collection.name for collection in store._client.list_collections()] == [old_name]


def test_metadata_commit_failure_keeps_old_index_after_restart(indexed_store):
    store, repository, persist_dir = indexed_store
    old_name = store._collection.name
    with repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER reject_pointer BEFORE INSERT ON settings "
            "WHEN NEW.key='index_collection_name' "
            "BEGIN SELECT RAISE(ABORT, 'simulated pointer failure'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="pointer failure"):
        store.replace(
            [chunk("new")], [[0.0, 1.0]],
            lambda name: repository.set_index_state("new-model", name),
        )

    reopened_repository = SQLiteRepository(repository.path)
    assert reopened_repository.get_index_fingerprint() == "old-model"
    assert reopened_repository.get_index_collection_name() == old_name
    reopened = ChromaVectorStore(persist_dir, "old-model", collection_name=old_name)
    assert reopened.query([1.0, 0.0], 1) == [("old", 0.0)]
    assert store._collection.name == old_name
    assert [collection.name for collection in store._client.list_collections()] == [old_name]


@pytest.mark.parametrize("corruption", ["missing", "extra", "wrong-id"])
def test_replacement_verifies_full_id_set_before_commit(
    indexed_store, monkeypatch, corruption
):
    store, repository, _ = indexed_store
    old_name = store._collection.name
    original_upsert = Collection.upsert

    def corrupt_write(collection, **kwargs):
        if corruption == "missing":
            kwargs = {key: value[:1] for key, value in kwargs.items()}
        elif corruption == "extra":
            kwargs = {key: value + [value[0]] for key, value in kwargs.items()}
            kwargs["ids"][-1] = "unexpected"
        else:
            kwargs["ids"][0] = "unexpected"
        original_upsert(collection, **kwargs)

    monkeypatch.setattr(Collection, "upsert", corrupt_write)
    with pytest.raises(ValueError, match="does not match stored chunk IDs"):
        store.replace(
            [chunk("new-a"), chunk("new-b")],
            [[0.0, 1.0], [1.0, 1.0]],
            lambda name: repository.set_index_state("new-model", name),
        )

    assert repository.get_index_collection_name() == old_name
    assert repository.get_index_fingerprint() == "old-model"
    assert store.query([1.0, 0.0], 1) == [("old", 0.0)]
    assert [collection.name for collection in store._client.list_collections()] == [old_name]


def test_replacement_verifies_query_reader_before_commit(indexed_store, monkeypatch):
    store, repository, _ = indexed_store
    old_name = store._collection.name
    original_query = Collection.query

    def broken_staging_query(collection, **kwargs):
        if collection.name != old_name:
            raise RuntimeError("simulated HNSW reader failure")
        return original_query(collection, **kwargs)

    monkeypatch.setattr(Collection, "query", broken_staging_query)
    with pytest.raises(RuntimeError, match="HNSW reader failure"):
        store.replace(
            [chunk("new")], [[0.0, 1.0]],
            lambda name: repository.set_index_state("new-model", name),
        )

    assert repository.get_index_collection_name() == old_name
    assert store.query([1.0, 0.0], 1) == [("old", 0.0)]


def test_empty_replacement_removes_stale_vectors_and_survives_restart(indexed_store):
    store, repository, persist_dir = indexed_store
    store.replace([], [], lambda name: repository.set_index_state("new-model", name))

    reopened = ChromaVectorStore(
        persist_dir, "new-model", collection_name=repository.get_index_collection_name()
    )
    assert store.count() == reopened.count() == 0
    assert repository.get_index_fingerprint() == "new-model"


def test_interrupt_after_commit_leaves_selected_collection_available_on_restart(indexed_store):
    store, repository, persist_dir = indexed_store

    def commit_then_interrupt(name):
        repository.set_index_state("new-model", name)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.replace([chunk("new")], [[0.0, 1.0]], commit_then_interrupt)

    reopened = ChromaVectorStore(
        persist_dir, "new-model", collection_name=repository.get_index_collection_name()
    )
    assert reopened.query([0.0, 1.0], 1) == [("new", 0.0)]


def test_old_collection_cleanup_failure_does_not_undo_committed_replacement(
    indexed_store, monkeypatch
):
    store, repository, persist_dir = indexed_store
    old_name = store._collection.name

    def broken_cleanup(name):
        raise RuntimeError("simulated cleanup failure")

    monkeypatch.setattr(store._client, "delete_collection", broken_cleanup)
    store.replace(
        [chunk("new")], [[0.0, 1.0]],
        lambda name: repository.set_index_state("new-model", name),
    )

    assert repository.get_index_collection_name() == store._collection.name != old_name
    assert repository.get_index_fingerprint() == "new-model"
    reopened = ChromaVectorStore(
        persist_dir, "new-model", collection_name=repository.get_index_collection_name()
    )
    assert reopened.query([0.0, 1.0], 1) == [("new", 0.0)]


def test_legacy_collection_can_be_reopened_by_fingerprint(tmp_path):
    store = ChromaVectorStore(tmp_path, "legacy-model")
    store.upsert([chunk("legacy")], [[1.0, 0.0]])

    reopened = ChromaVectorStore(tmp_path, "legacy-model")
    assert reopened.query([1.0, 0.0], 1) == [("legacy", 0.0)]


def test_missing_persisted_collection_is_not_silently_recreated(tmp_path):
    with pytest.raises(NotFoundError):
        ChromaVectorStore(tmp_path, "model", collection_name="missing-collection")
