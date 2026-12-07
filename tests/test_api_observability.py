"""Verify stable errors and request correlation through the HTTP boundary."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.observability import get_request_id, record_stage
from rag_learning.providers import ProviderError

LOGGER = "rag_learning.observability"
PRIVATE_VALUE = "private-api-token-customer-lesson"
PRIVATE_ERROR = f"https://private-provider.example/api?token={PRIVATE_VALUE}"


def app_records(caplog, event=None):
    return [
        record for record in caplog.records
        if record.name == LOGGER and (event is None or getattr(record, "event", None) == event)
    ]


def assert_error(response, status, code):
    assert response.status_code == status
    payload = response.json()
    assert isinstance(payload["detail"], str)
    assert payload["code"] == code
    request_id = response.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert payload["request_id"] == request_id
    return request_id


def test_success_assigns_unique_server_request_ids(tmp_path, caplog):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        first = client.get("/health", headers={"X-Request-ID": "untrusted-client-id"})
        second = client.get("/health")

    first_id = first.headers["X-Request-ID"]
    second_id = second.headers["X-Request-ID"]
    assert first.status_code == second.status_code == 200
    assert re.fullmatch(r"[0-9a-f]{32}", first_id)
    assert re.fullmatch(r"[0-9a-f]{32}", second_id)
    assert first_id != second_id
    assert "untrusted-client-id" not in {first_id, second_id}
    completed = app_records(caplog, "request_completed")
    assert {record.request_id for record in completed} == {first_id, second_id}
    assert all(record.status_code == 200 and record.duration_ms >= 0 for record in completed)
    assert get_request_id() is None


@pytest.mark.parametrize("kind,status,code", [
    ("file-too-large", 413, "FILE_TOO_LARGE"),
    ("invalid-document", 400, "INVALID_DOCUMENT"),
    ("index-mismatch", 409, "INDEX_REBUILD_REQUIRED"),
    ("document-missing", 404, "DOCUMENT_NOT_FOUND"),
    ("route-missing", 404, "NOT_FOUND"),
    ("method", 405, "METHOD_NOT_ALLOWED"),
    ("service-not-ready", 503, "SERVICE_NOT_READY"),
])
def test_error_envelope_covers_expected_failures(tmp_path, caplog, kind, status, code):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger=LOGGER)
    app = create_app(service)
    with TestClient(app) as client:
        if kind == "file-too-large":
            service.settings = replace(service.settings, max_upload_bytes=2)
            response = client.post(
                "/api/v1/documents", files={"file": ("lesson.txt", b"123")}
            )
        elif kind == "invalid-document":
            response = client.post(
                "/api/v1/documents", files={"file": ("lesson.exe", b"data")}
            )
        elif kind == "index-mismatch":
            service.index_mismatch = True
            response = client.post("/api/v1/query", json={"question": "retrieval?"})
        elif kind == "document-missing":
            response = client.delete("/api/v1/documents/unknown-document")
        elif kind == "route-missing":
            response = client.get("/not-a-route")
        elif kind == "method":
            response = client.get("/api/v1/query")
        else:
            app.state.service = None
            response = client.get("/health")

    request_id = assert_error(response, status, code)
    completed = app_records(caplog, "request_completed")
    assert len(completed) == 1
    assert completed[0].request_id == request_id
    assert completed[0].status_code == status
    assert completed[0].code == code


@pytest.mark.parametrize("payload", [
    {"question": PRIVATE_VALUE, "top_k": 0},
    {"question": {"token": PRIVATE_VALUE}},
    {"unrecognized": PRIVATE_VALUE},
])
def test_validation_error_does_not_echo_request_content(tmp_path, caplog, payload):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json=payload)

    assert_error(response, 422, "VALIDATION_ERROR")
    assert PRIVATE_VALUE not in response.text
    assert PRIVATE_VALUE not in str([record.__dict__ for record in app_records(caplog)])


def test_provider_failure_correlates_stage_and_request_without_private_data(
    tmp_path, monkeypatch, caplog,
):
    service, _, _ = make_service(tmp_path)
    service.ingest("private-document.txt", PRIVATE_VALUE.encode())

    def fail(*args):
        raise ProviderError(PRIVATE_ERROR)

    monkeypatch.setattr(service.generator, "generate", fail)
    caplog.clear()
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": PRIVATE_VALUE})

    request_id = assert_error(response, 502, "PROVIDER_UNAVAILABLE")
    failed = app_records(caplog, "stage_failed")
    assert len(failed) == 1
    assert failed[0].stage == "generation"
    assert failed[0].error_type == "ProviderError"
    assert failed[0].request_id == request_id
    completed = app_records(caplog, "request_completed")
    assert len(completed) == 1
    assert completed[0].request_id == request_id
    assert completed[0].code == "PROVIDER_UNAVAILABLE"
    logged = str([record.__dict__ for record in app_records(caplog)])
    for private in (PRIVATE_VALUE, PRIVATE_ERROR, "private-document.txt"):
        assert private not in response.text
        assert private not in logged
    assert all(record.exc_info is None for record in app_records(caplog))


def test_unexpected_storage_failure_returns_safe_500_not_index_mismatch(
    tmp_path, monkeypatch, caplog,
):
    service, _, vectors = make_service(tmp_path)
    service.ingest("lesson.txt", b"A retrieval lesson.")

    def fail(*args):
        raise RuntimeError(PRIVATE_ERROR)

    monkeypatch.setattr(vectors, "query", fail)
    caplog.clear()
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": PRIVATE_VALUE})

    request_id = assert_error(response, 500, "INTERNAL_ERROR")
    assert PRIVATE_VALUE not in response.text
    assert "private-provider" not in response.text
    assert PRIVATE_VALUE not in str([record.__dict__ for record in app_records(caplog)])
    assert any(
        record.stage == "vector_search" and record.request_id == request_id
        for record in app_records(caplog, "stage_failed")
    )


def test_rebuild_commit_failure_has_retryable_stable_code(tmp_path, monkeypatch):
    service, repository, _ = make_service(tmp_path)
    service.ingest("lesson.txt", b"A retrieval lesson.")
    fingerprint = repository.get_index_fingerprint()

    def fail(*args):
        raise OSError(PRIVATE_ERROR)

    monkeypatch.setattr(repository, "set_index_state", fail)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/index/rebuild")

    assert_error(response, 503, "INDEX_REBUILD_FAILED")
    assert repository.get_index_fingerprint() == fingerprint
    assert "private-provider" not in response.text


def test_request_logs_use_route_templates_and_omit_raw_url_values(tmp_path, caplog):
    service, _, _ = make_service(tmp_path)
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        client.delete(f"/api/v1/documents/{PRIVATE_VALUE}?token={PRIVATE_VALUE}")
        client.get(f"/unknown/{PRIVATE_VALUE}?token={PRIVATE_VALUE}")

    completed = app_records(caplog, "request_completed")
    assert [record.route for record in completed] == [
        "/api/v1/documents/{document_id}", "unmatched",
    ]
    assert PRIVATE_VALUE not in str([record.__dict__ for record in app_records(caplog)])


def test_concurrent_requests_keep_context_in_their_worker_threads(
    tmp_path, monkeypatch, caplog,
):
    service, _, _ = make_service(tmp_path)
    rendezvous = Barrier(2)

    def simultaneous_health():
        with record_stage("health"):
            rendezvous.wait(timeout=10)
        return {"observed_request_id": get_request_id()}

    monkeypatch.setattr(service, "health", simultaneous_health)
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(service)) as client:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(client.get, "/health") for _ in range(2)]
            responses = [future.result(timeout=15) for future in futures]

    request_ids = {response.headers["X-Request-ID"] for response in responses}
    assert len(request_ids) == 2
    assert all(
        response.json()["observed_request_id"] == response.headers["X-Request-ID"]
        for response in responses
    )
    stages = app_records(caplog, "stage_completed")
    assert {record.request_id for record in stages} == request_ids
    assert {record.request_id for record in app_records(caplog, "request_completed")} == request_ids
    assert get_request_id() is None


@pytest.mark.parametrize("unexpected_failure", [False, True])
def test_cors_exposes_request_id_on_error_responses(tmp_path, monkeypatch, unexpected_failure):
    monkeypatch.setenv("CORS_ORIGINS", "http://127.0.0.1:5173")
    service, _, _ = make_service(tmp_path)
    if unexpected_failure:
        def fail():
            raise RuntimeError(PRIVATE_ERROR)

        monkeypatch.setattr(service, "health", fail)
    with TestClient(create_app(service)) as client:
        origin = {"Origin": "http://127.0.0.1:5173"}
        if unexpected_failure:
            response = client.get("/health", headers=origin)
        else:
            response = client.post("/api/v1/query", json={"question": ""}, headers=origin)

    assert_error(
        response, 500 if unexpected_failure else 422,
        "INTERNAL_ERROR" if unexpected_failure else "VALIDATION_ERROR",
    )
    assert response.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
    assert "x-request-id" in response.headers["Access-Control-Expose-Headers"].lower()
