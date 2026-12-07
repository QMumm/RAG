"""Verify the real-provider smoke workflow without a network or model dependency."""

import importlib.util
import re
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).parents[1] / "scripts" / "smoke.py"
_SPEC = importlib.util.spec_from_file_location("rag_smoke", _MODULE_PATH)
assert _SPEC and _SPEC.loader
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)


class FakeClient:
    def __init__(self, *, existing=False, fail_query=False, lose_upload_response=False):
        self.documents = [{"document_id": "original", "filename": "private.md"}] if existing else []
        self.fail_query = fail_query
        self.lose_upload_response = lose_upload_response
        self.calls = []
        self.rebuilt = False

    def request(self, method, route, *, data=None, content_type=None, expected=200):
        self.calls.append((method, route))
        if route == "/health":
            return {"status": "ok", "documents": len(self.documents),
                    "chunks": len(self.documents),
                    "indexed_vectors": len(self.documents)}
        if route == "/api/v1/documents" and method == "GET":
            return [dict(item) for item in self.documents]
        if route == "/api/v1/documents" and method == "POST":
            assert expected == 201
            assert content_type.startswith("multipart/form-data; boundary=")
            filename = re.search(rb'filename="([^"]+)"', data).group(1).decode()
            document = {"document_id": "smoke-document", "filename": filename}
            self.documents.append(document)
            if self.lose_upload_response:
                raise smoke.SmokeError("upload response timed out after commit")
            return document
        if route == "/api/v1/query":
            assert b'"include_debug": true' in data
            if self.fail_query:
                raise smoke.SmokeError("generation unavailable")
            return {"answer": "青竹七号", "sources": [{"document_id": "smoke-document"}],
                    "debug": {"stages": {"bm25": [], "vector": [], "rrf": [], "rerank": []},
                              "timings_ms": {"generation": 15}}}
        if route == "/api/v1/index/rebuild":
            self.rebuilt = True
            return {"status": "ok", "chunks_reembedded": len(self.documents)}
        if method == "DELETE":
            assert route == "/api/v1/documents/smoke-document"
            assert expected == 204
            self.documents = [item for item in self.documents
                              if item["document_id"] != "smoke-document"]
            return None
        raise AssertionError(f"Unexpected request {method} {route}")


def test_workflow_retrieves_before_and_after_rebuild_and_cleans_up():
    client = FakeClient()
    output = []
    smoke.run_smoke(client, emit=output.append)
    assert client.rebuilt
    assert client.calls.count(("POST", "/api/v1/query")) == 2
    assert client.documents == []
    assert "PASS smoke workflow completed" in output[-1]
    assert any("Provider timings" in line for line in output)


def test_query_failure_still_removes_temporary_document():
    client = FakeClient(fail_query=True)
    with pytest.raises(smoke.SmokeError, match="generation unavailable"):
        smoke.run_smoke(client, emit=lambda _: None)
    assert not client.rebuilt
    assert client.documents == []


def test_lost_upload_response_is_recovered_by_exact_unique_filename():
    client = FakeClient(existing=True, lose_upload_response=True)
    with pytest.raises(smoke.SmokeError, match="upload response timed out"):
        smoke.run_smoke(client, allow_existing=True, emit=lambda _: None)
    assert client.documents == [{"document_id": "original", "filename": "private.md"}]


def test_nonempty_default_refuses_mutations():
    client = FakeClient(existing=True)
    with pytest.raises(smoke.SmokeError, match="isolated DATA_DIR"):
        smoke.run_smoke(client, emit=lambda _: None)
    assert all(method == "GET" for method, _ in client.calls)


def test_explicit_existing_mode_preserves_original_documents():
    client = FakeClient(existing=True)
    smoke.run_smoke(client, allow_existing=True, emit=lambda _: None)
    assert client.rebuilt
    assert client.documents == [{"document_id": "original", "filename": "private.md"}]


def test_missing_source_is_failure_and_triggers_cleanup():
    client = FakeClient()
    original_request = client.request

    def no_source(method, route, **kwargs):
        result = original_request(method, route, **kwargs)
        if route == "/api/v1/query":
            result["sources"] = []
        return result

    client.request = no_source
    with pytest.raises(smoke.SmokeError, match="did not cite"):
        smoke.run_smoke(client, emit=lambda _: None)
    assert client.documents == []


def test_cleanup_failure_is_not_reported_as_workflow_success():
    client = FakeClient()
    original_request = client.request

    def failed_delete(method, route, **kwargs):
        if method == "DELETE":
            raise smoke.SmokeError("storage unavailable")
        return original_request(method, route, **kwargs)

    client.request = failed_delete
    with pytest.raises(smoke.SmokeError, match="Cleanup failed for rag-smoke-"):
        smoke.run_smoke(client, emit=lambda _: None)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_cli_rejects_invalid_timeout_without_starting_workflow(value):
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--timeout", value])
    assert exc.value.code == 2
