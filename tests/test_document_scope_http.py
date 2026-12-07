"""Verify document-scoped retrieval through the public query endpoint."""

import logging

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.service import DocumentScopeError

PRIVATE = "private-scope-token"


@pytest.fixture
def scoped_app(tmp_path):
    service, repository, store = make_service(tmp_path)
    first = service.ingest("lesson.txt", b"retrieval selected evidence alpha")
    second = service.ingest("lesson.txt", b"retrieval excluded evidence beta")
    return service, repository, store, first, second


def query(client, **values):
    return client.post("/api/v1/query", json={
        "question": "retrieval evidence?", "include_debug": True, **values,
    })


def test_http_scope_selects_by_id_and_preserves_the_unscoped_query_contract(scoped_app):
    service, _, _, first, second = scoped_app
    contexts = []

    class Generator:
        def generate(self, question, context):
            contexts.append(context)
            return "Answer based on the supplied scope."

    service.generator = Generator()
    with TestClient(create_app(service)) as client:
        selected = query(client, document_ids=[first.document_id])
        assert selected.status_code == 200
        assert {row["document_id"] for row in selected.json()["sources"]} == {first.document_id}
        assert "selected evidence" in contexts[-1]
        assert "excluded evidence" not in contexts[-1]
        assert "excluded evidence" not in selected.text
        assert selected.headers["X-Request-ID"]

        # Multiple files with the same name remain separate sources by document ID.
        multiple = query(client, document_ids=[first.document_id, second.document_id])
        assert multiple.status_code == 200
        assert {row["document_id"] for row in multiple.json()["sources"]} == {
            first.document_id, second.document_id,
        }

        all_documents = query(client)
        null_scope = query(client, document_ids=None)
        assert all_documents.status_code == null_scope.status_code == 200
        assert {row["document_id"] for row in all_documents.json()["sources"]} == {
            first.document_id, second.document_id,
        }
        assert {row["document_id"] for row in null_scope.json()["sources"]} == {
            first.document_id, second.document_id,
        }


def test_http_normalizes_whitespace_and_deduplicates_scope_ids(scoped_app):
    service, _, _, first, _ = scoped_app
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=[f" {first.document_id} ", first.document_id])
    assert response.status_code == 200
    ids = [source["chunk_id"] for source in response.json()["sources"]]
    assert len(ids) == len(set(ids))
    assert {row["document_id"] for row in response.json()["sources"]} == {first.document_id}


@pytest.mark.parametrize("invalid_scope", [
    [], "document-id", {}, [None], [True], [123], [1.5], [""], [" \t\n "],
    ["x" * 129], [[PRIVATE]], [{"key": PRIVATE}], [PRIVATE] * 101,
])
def test_http_rejects_invalid_scopes_before_retrieval_without_echoing_input(
    scoped_app, invalid_scope, monkeypatch, caplog,
):
    service, _, _, _, _ = scoped_app
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Invalid scope reached a model"),
    )
    caplog.set_level(logging.INFO, logger="rag_learning.observability")
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=invalid_scope)
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert PRIVATE not in response.text
    records = [
        record.__dict__ for record in caplog.records if record.name.startswith("rag_learning")
    ]
    assert PRIVATE not in str(records)


@pytest.mark.parametrize("deleted", [False, True])
def test_http_missing_scope_returns_404_without_querying_remaining_files(
    scoped_app, monkeypatch, caplog, deleted,
):
    service, _, _, first, second = scoped_app
    unavailable_id = second.document_id if deleted else PRIVATE
    if deleted:
        service.delete_document(second.document_id)
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Missing scope reached a model"),
    )
    caplog.set_level(logging.INFO, logger="rag_learning.observability")
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=[first.document_id, unavailable_id])
    assert response.status_code == 404
    assert response.json()["code"] == "DOCUMENT_NOT_FOUND"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert unavailable_id not in response.text
    records = [
        record.__dict__ for record in caplog.records if record.name.startswith("rag_learning")
    ]
    assert unavailable_id not in str(records)


def test_http_scope_validation_handles_service_errors_without_exposing_values(
    scoped_app, monkeypatch,
):
    service, _, _, first, _ = scoped_app

    def reject(*args, **kwargs):
        raise DocumentScopeError(PRIVATE)

    monkeypatch.setattr(service, "query", reject)
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=[first.document_id])
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"
    assert PRIVATE not in response.text


def test_empty_library_does_not_expand_an_explicit_scope(tmp_path):
    service, _, _ = make_service(tmp_path)
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=[PRIVATE])
    assert response.status_code == 404
    assert response.json()["code"] == "DOCUMENT_NOT_FOUND"


def test_http_accepts_the_scope_size_limit(scoped_app):
    service, _, _, first, _ = scoped_app
    with TestClient(create_app(service)) as client:
        response = query(client, document_ids=[first.document_id] * 100)
    assert response.status_code == 200
    assert {row["document_id"] for row in response.json()["sources"]} == {first.document_id}
