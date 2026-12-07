"""Verify that pipeline failures can be located without recording private content."""

import logging
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.observability import request_id_context
from rag_learning.providers import ProviderError
from rag_learning.service import IndexRebuildError

PRIVATE_TEXT = "confidential-document-text"
PRIVATE_QUESTION = "confidential-question"
PRIVATE_FILENAME = "private-customer-lesson.txt"
PRIVATE_ERROR = "https://private-provider.example/api?api_key=private-credential"


def stage_records(caplog, event):
    return [record for record in caplog.records if getattr(record, "event", None) == event]


def assert_private_values_absent(caplog):
    records = "\n".join(str(record.__dict__) for record in caplog.records)
    for value in (PRIVATE_TEXT, PRIVATE_QUESTION, PRIVATE_FILENAME, PRIVATE_ERROR):
        assert value not in records


@pytest.mark.parametrize("stage", ["embedding", "generation", "rerank"])
def test_query_provider_failure_logs_stage_and_request_without_private_data(
    tmp_path, monkeypatch, caplog, stage,
):
    service, _, _ = make_service(tmp_path)
    service.ingest(PRIVATE_FILENAME, PRIVATE_TEXT.encode())
    if stage == "rerank":
        service.settings = replace(service.settings, rerank_provider="cross_encoder")

    def fail(*args):
        raise ProviderError(PRIVATE_ERROR)

    target, method = {
        "embedding": (service.embedder, "embed"),
        "generation": (service.generator, "generate"),
        "rerank": (service.reranker, "score"),
    }[stage]
    monkeypatch.setattr(target, method, fail)
    caplog.clear()
    caplog.set_level(logging.INFO, logger="rag_learning")

    with request_id_context("request-provider-failure"):
        with pytest.raises(ProviderError, match="private-provider"):
            service.query(PRIVATE_QUESTION)

    failed = stage_records(caplog, "stage_failed")
    assert len(failed) == 1
    assert failed[0].stage == stage
    assert failed[0].request_id == "request-provider-failure"
    assert failed[0].error_type == "ProviderError"
    assert failed[0].duration_ms >= 0
    assert failed[0].exc_info is None
    assert_private_values_absent(caplog)


def test_ingest_logs_successful_stages_under_one_request_id(tmp_path, caplog):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger="rag_learning")

    with request_id_context("request-ingest"):
        document = service.ingest(PRIVATE_FILENAME, PRIVATE_TEXT.encode())

    assert document.chunk_count > 0
    completed = stage_records(caplog, "stage_completed")
    assert {record.stage for record in completed} >= {
        "parse", "chunking", "embedding", "upload_write", "metadata_write", "vector_write", "bm25",
    }
    assert all(record.request_id == "request-ingest" for record in completed)
    assert all(record.duration_ms >= 0 for record in completed)
    assert not stage_records(caplog, "stage_failed")
    assert_private_values_absent(caplog)


def test_parse_failure_is_attributed_without_logging_filename(tmp_path, caplog):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger="rag_learning")

    with request_id_context("request-parse"):
        with pytest.raises(ValueError, match="Unsupported file type"):
            service.ingest("private-customer-file.exe", PRIVATE_TEXT.encode())

    failed = stage_records(caplog, "stage_failed")
    assert len(failed) == 1
    assert failed[0].stage == "parse"
    assert failed[0].request_id == "request-parse"
    assert "private-customer-file.exe" not in caplog.text
    assert_private_values_absent(caplog)


def test_invalid_embedding_count_is_logged_as_embedding_failure(tmp_path, monkeypatch, caplog):
    service, _, _ = make_service(tmp_path)
    monkeypatch.setattr(service.embedder, "embed", lambda texts: [])
    caplog.set_level(logging.INFO, logger="rag_learning")

    with pytest.raises(ValueError, match="different number of vectors"):
        service.ingest(PRIVATE_FILENAME, PRIVATE_TEXT.encode())

    assert [record.stage for record in stage_records(caplog, "stage_failed")] == ["embedding"]
    failed = stage_records(caplog, "stage_failed")[0]
    assert failed.error_type == "EmbeddingValidationError"
    assert failed.error_category == "invalid_response"
    assert_private_values_absent(caplog)


def test_upload_embedding_count_error_is_reported_as_provider_failure(tmp_path, monkeypatch):
    service, _, _ = make_service(tmp_path)
    monkeypatch.setattr(service.embedder, "embed", lambda texts: [])

    with TestClient(create_app(service)) as client:
        response = client.post(
            "/api/v1/documents", files={"file": ("lesson.txt", b"A short retrieval lesson.")}
        )

    assert response.status_code == 502
    assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
    assert service.list_documents() == []


def test_rebuild_commit_failure_records_specific_commit_stage(tmp_path, monkeypatch, caplog):
    service, repository, _ = make_service(tmp_path)
    service.ingest(PRIVATE_FILENAME, PRIVATE_TEXT.encode())

    def fail_commit(*args):
        raise OSError(PRIVATE_ERROR)

    monkeypatch.setattr(repository, "set_index_state", fail_commit)
    caplog.clear()
    caplog.set_level(logging.INFO, logger="rag_learning")

    with request_id_context("request-rebuild"):
        with pytest.raises(IndexRebuildError, match="previous index was preserved"):
            service.rebuild_index()

    failed = stage_records(caplog, "stage_failed")
    assert [record.stage for record in failed] == ["index_commit", "vector_write"]
    assert all(record.request_id == "request-rebuild" for record in failed)
    assert all(record.error_type == "OSError" for record in failed)
    assert_private_values_absent(caplog)
