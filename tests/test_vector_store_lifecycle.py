"""Owned vector clients must release resources on shutdown and failed startup."""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
import pytest
from chromadb.api.models.Collection import Collection
from chromadb.errors import InternalError

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.models import Chunk
from rag_learning.storage import ChromaVectorStore, VectorIndexError


def test_vector_query_reports_a_controlled_index_error(tmp_path, monkeypatch):
    cause = InternalError("private-directory/secret-index: Nothing found on disk")

    def broken_query(*args, **kwargs):
        raise cause

    monkeypatch.setattr(Collection, "query", broken_query)
    with closing(ChromaVectorStore(tmp_path / "vectors", "test")) as store:
        with pytest.raises(VectorIndexError) as error:
            store.query([1.0, 0.0], 1)
    assert error.value.__cause__ is cause
    assert "private-directory" not in str(error.value)


def test_vector_client_close_is_idempotent(tmp_path, monkeypatch):
    store = ChromaVectorStore(tmp_path / "vectors", "test")
    close = Mock(wraps=getattr(store._client, "close", None))
    monkeypatch.setattr(store._client, "close", close)
    store.close()
    store.close()
    close.assert_called_once_with()


def test_equivalent_storage_paths_share_one_chroma_system(tmp_path):
    directory = tmp_path / "vectors"
    directory.mkdir()
    alias = directory / ".." / "vectors"
    first = ChromaVectorStore(directory, "test")
    second = ChromaVectorStore(alias, "test")
    try:
        assert first._client._identifier == second._client._identifier
        first.upsert([Chunk("chunk", "document", "lesson.txt", "evidence")], [[1.0, 0.0]])
        first.close()
        assert second.query([1.0, 0.0], 1) == [("chunk", 0.0)]
    finally:
        first.close()
        second.close()


def test_failed_collection_open_releases_client(tmp_path, monkeypatch):
    import chromadb

    client = SimpleNamespace(
        get_collection=Mock(side_effect=RuntimeError("missing persisted collection")),
        close=Mock(),
    )
    monkeypatch.setattr(chromadb, "PersistentClient", Mock(return_value=client))
    with pytest.raises(RuntimeError, match="missing persisted collection"):
        ChromaVectorStore(tmp_path / "vectors", "test", collection_name="missing")
    client.close.assert_called_once_with()


def test_failed_service_startup_releases_vector_store(tmp_path, monkeypatch):
    store = SimpleNamespace(close=Mock())
    monkeypatch.setattr("rag_learning.api.ChromaVectorStore", Mock(return_value=store))
    monkeypatch.setattr(
        "rag_learning.api.RAGService", Mock(side_effect=RuntimeError("startup validation failed")),
    )
    # create_service needs a fingerprint before constructing the service itself.
    monkeypatch.setattr("rag_learning.api.create_providers", lambda _: (
        SimpleNamespace(fingerprint="test"), None, None,
    ))
    with pytest.raises(RuntimeError, match="startup validation failed"):
        create_service(Settings(data_dir=tmp_path))
    store.close.assert_called_once_with()


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("shutdown", ["normal", "exception", "cancel"])
def test_application_only_closes_the_service_it_owns(
    monkeypatch, injected, shutdown,
):
    service = SimpleNamespace(close=Mock())
    monkeypatch.setattr("rag_learning.api.create_service", lambda: service)
    app = create_app(service if injected else None)

    async def exercise_lifespan():
        try:
            with anyio.CancelScope() as scope:
                async with app.router.lifespan_context(app):
                    assert app.state.service is service
                    if shutdown == "exception":
                        raise RuntimeError("application interrupted")
                    if shutdown == "cancel":
                        scope.cancel()
        except RuntimeError:
            assert shutdown == "exception"

    anyio.run(exercise_lifespan)
    assert service.close.call_count == (0 if injected else 1)
