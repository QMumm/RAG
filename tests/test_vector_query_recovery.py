"""A broken vector reader must lead to persistent, explicit index recovery."""

import json
from contextlib import closing

import pytest
from chromadb.api.models.Collection import Collection
from chromadb.errors import InternalError
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.providers import ProviderError
from rag_learning.service import IndexMismatchError
from rag_learning.storage import VectorIndexError


@pytest.fixture
def persistent_service(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda _: (FakeEmbedder(), FakeGenerator(), FakeReranker()),
    )
    with closing(create_service(Settings(data_dir=tmp_path))) as service:
        yield service


def error_payload(response, streaming):
    if not streaming:
        assert response.status_code == 409
        return response.json()
    assert response.status_code == 200
    events = [
        json.loads(line[5:].strip()) for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert events[-1]["type"] == "error"
    assert events[-1]["status"] == 409
    assert not any(event["type"] in {"evidence", "delta", "done"} for event in events)
    return events[-1]


@pytest.mark.parametrize(("endpoint", "headers", "streaming"), [
    ("/api/v1/query", {}, False),
    ("/api/v1/query/stream", {}, True),
    ("/api/v1/query", {"Accept": "text/event-stream"}, True),
])
@pytest.mark.parametrize("scoped", [False, True])
def test_broken_reader_requires_persistent_rebuild_and_recovers(
    persistent_service, monkeypatch, endpoint, headers, streaming, scoped,
):
    service = persistent_service
    document = service.ingest("lesson.txt", b"Searchable retrieval evidence.")
    payload = {"question": "retrieval"}
    if scoped:
        payload["document_ids"] = [document.document_id]
    calls = []

    def broken_reader(collection, **kwargs):
        calls.append(collection.name)
        raise InternalError("private/path/corpus: Nothing found on disk")

    monkeypatch.setattr(
        service.generator, "generate", lambda *_: pytest.fail("Generated from a broken index"),
    )
    with TestClient(create_app(service)) as client:
        with monkeypatch.context() as broken:
            broken.setattr(Collection, "query", broken_reader)
            response = client.post(endpoint, json=payload, headers=headers)
            error = error_payload(response, streaming)
            assert error["code"] == "INDEX_REBUILD_REQUIRED"
            assert error["request_id"] == response.headers["x-request-id"]
            assert "private/path" not in response.text
            assert client.get("/health").json()["status"] == "needs_rebuild"
            assert service.repository.is_index_dirty()
            assert client.get("/api/v1/model-settings").json()["index_requires_rebuild"]

            repeated = client.post(endpoint, json=payload, headers=headers)
            assert error_payload(repeated, streaming)["code"] == "INDEX_REBUILD_REQUIRED"
            assert len(calls) == 1

    # Returning valid IDs again cannot acknowledge a reader failure, even after restart.
    service.close()
    with closing(create_service(service.settings)) as restarted:
        assert restarted.repository.is_index_dirty()
        assert restarted.health()["status"] == "needs_rebuild"
        with pytest.raises(IndexMismatchError):
            restarted.query("retrieval")
        with TestClient(create_app(restarted)) as client:
            assert client.post("/api/v1/index/rebuild").status_code == 200
            assert client.get("/health").json()["status"] == "ok"
            assert not restarted.repository.is_index_dirty()
            result = client.post("/api/v1/query", json=payload)
            assert result.status_code == 200
            assert result.json()["sources"][0]["document_id"] == document.document_id
    with closing(create_service(service.settings)) as verified:
        assert verified.health()["status"] == "ok"


@pytest.mark.parametrize("stage", ["embedding", "generation"])
def test_model_failure_does_not_mark_vector_index_dirty(tmp_path, monkeypatch, stage):
    service, repository, _ = make_service(tmp_path)
    service.ingest("lesson.txt", b"Searchable retrieval evidence.")

    def unavailable(*args, **kwargs):
        raise ProviderError("private model endpoint unavailable")

    provider, method = (
        (service.embedder, "embed") if stage == "embedding" else (service.generator, "generate")
    )
    with TestClient(create_app(service)) as client:
        with monkeypatch.context() as failed:
            failed.setattr(provider, method, unavailable)
            response = client.post("/api/v1/query", json={"question": "retrieval"})
        assert response.status_code == 502
        assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
        assert not repository.is_index_dirty()
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/api/v1/query", json={"question": "retrieval"}).status_code == 200


def test_failed_rebuild_cannot_clear_reader_failure_marker(tmp_path, monkeypatch):
    service, repository, vectors = make_service(tmp_path)
    service.ingest("lesson.txt", b"Searchable retrieval evidence.")
    original_error = VectorIndexError("simulated reader failure")

    def broken_reader(*args, **kwargs):
        raise original_error

    with monkeypatch.context() as broken:
        broken.setattr(vectors, "query", broken_reader)
        with pytest.raises(IndexMismatchError) as error:
            service.query("retrieval")
        assert error.value.__cause__ is original_error

    def unavailable(*args, **kwargs):
        raise ProviderError("rebuild embedding unavailable")

    with monkeypatch.context() as failed:
        failed.setattr(service.embedder, "embed", unavailable)
        with pytest.raises(ProviderError):
            service.rebuild_index()
    assert repository.is_index_dirty()
    assert service.health()["status"] == "needs_rebuild"
    service.rebuild_index()
    assert not repository.is_index_dirty()
    assert service.health()["status"] == "ok"
    assert service.query("retrieval")["sources"]
