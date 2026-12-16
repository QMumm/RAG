"""Scope validation should read document identities without counting their chunks."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from test_service import make_service

from rag_learning.models import Chunk, Document
from rag_learning.service import DocumentScopeError, DocumentScopeNotFoundError, RAGService
from rag_learning.storage import SQLiteRepository


def add_document(repository, document_id, chunk_count=0):
    repository.add_document(
        Document(document_id, f"{document_id}.txt", "unused", 0, chunk_count, "2026-12-10"),
        [
            Chunk(f"{document_id}:{index}", document_id, f"{document_id}.txt", "evidence")
            for index in range(chunk_count)
        ],
    )


def trace_reads(repository, monkeypatch):
    original_connect = repository._connect
    statements = []
    connections = []

    @contextmanager
    def traced_connect():
        with original_connect() as connection:
            connections.append(connection)
            connection.set_trace_callback(statements.append)
            yield connection

    monkeypatch.setattr(repository, "_connect", traced_connect)
    return statements, connections


def test_scope_validation_uses_one_identity_lookup_without_reading_chunk_rows(
    tmp_path, monkeypatch,
):
    service, repository, _ = make_service(tmp_path)
    for document_id in ("first", "second", "empty"):
        add_document(repository, document_id, 200 if document_id != "empty" else 0)
    statements, connections = trace_reads(repository, monkeypatch)

    question, selected_ids, selected = service._query_scope(
        "  evidence  ", [" second ", "first", "second", "empty"],
    )

    assert (question, selected_ids, selected) == (
        "evidence", ["second", "first", "empty"], {"second", "first", "empty"},
    )
    selects = [
        statement for statement in statements if statement.lstrip().upper().startswith("SELECT")
    ]
    assert len(connections) == 1
    assert len(selects) == 1
    assert "chunks" not in selects[0].lower()
    assert "count(" not in selects[0].lower()


def test_identity_lookup_keeps_empty_documents_and_uses_primary_key_plan(tmp_path, monkeypatch):
    repository = SQLiteRepository(tmp_path / "scope.sqlite3")
    for document_id in ("one", "two", "empty"):
        add_document(repository, document_id, 2 if document_id != "empty" else 0)
    statements, _ = trace_reads(repository, monkeypatch)

    assert repository.existing_document_ids(["two", "empty", "missing", "two"]) == {"two", "empty"}

    select = next(statement for statement in statements if statement.startswith("SELECT"))
    with repository._connect() as connection:
        plan = [row[3] for row in connection.execute("EXPLAIN QUERY PLAN " + select)]
    assert any("SEARCH documents USING COVERING INDEX" in step for step in plan)
    assert all("chunks" not in step.lower() for step in plan)


def test_identity_lookup_batches_large_inputs_and_skips_empty_inputs(tmp_path, monkeypatch):
    repository = SQLiteRepository(tmp_path / "scope.sqlite3")
    add_document(repository, "known")
    statements, connections = trace_reads(repository, monkeypatch)

    assert repository.existing_document_ids([]) == set()
    assert connections == []
    ids = ["known", *[f"missing-{index}" for index in range(1_000)], "known"]
    assert repository.existing_document_ids(ids) == {"known"}
    assert len(connections) == 1
    assert len([statement for statement in statements if statement.startswith("SELECT")]) == 3


def bulk_only_service(existing):
    service = object.__new__(RAGService)
    service.index_dirty = False
    service.index_mismatch = False
    calls = []

    def existing_document_ids(ids):
        calls.append(list(ids))
        return set(ids) & existing

    service.repository = SimpleNamespace(existing_document_ids=existing_document_ids)
    return service, calls


def test_scope_uses_bulk_repository_contract_and_keeps_normalized_order():
    service, calls = bulk_only_service({"one", "two"})
    selection = [" two ", "one", "two"]

    assert service._query_scope("question", selection) == (
        "question", ["two", "one"], {"one", "two"},
    )
    assert selection == [" two ", "one", "two"]
    assert calls == [["two", "one"]]


def test_scope_reports_missing_ids_together_after_bulk_lookup():
    service, calls = bulk_only_service({"kept"})

    with pytest.raises(DocumentScopeNotFoundError):
        service._query_scope("question", ["kept", "missing"])

    assert calls == [["kept", "missing"]]


@pytest.mark.parametrize("selection", [
    [], "document", ("document",), [""], [" \t"], [None], [True], [3],
    ["x" * 129], ["repeated"] * 101,
])
def test_invalid_scope_does_not_read_repository(selection):
    service, calls = bulk_only_service({"known"})

    with pytest.raises(DocumentScopeError):
        service._query_scope("question", selection)

    assert calls == []


def test_unscoped_query_does_not_read_document_identities():
    service, calls = bulk_only_service({"known"})

    assert service._query_scope("question", None) == ("question", None, None)
    assert calls == []
